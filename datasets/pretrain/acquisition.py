"""
datasets/pretrain/acquisition.py
Hardened Non-Generative Sovereign Corpus Acquisition Adapters (Phase 3.1).

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Key Guarantees:
1. Non-generative only: never paraphrases, translates, summarizes, or calls external AI APIs.
2. Strict HTTPS-only host allowlist, explicit timeouts, bounded response sizes, redirect
   allowlist validation, and capped retry/backoff on HTTP 429/5xx.
3. Dynamic license verification: Wikimedia adapters MUST read and validate the actual
   `license` object returned by the MediaWiki REST API (page `bare` + pinned `revision`)
   and NEVER hardcode CC-BY-SA-4.0 without verified metadata.
4. GitHub adapters require full 40-char pinned commit SHAs, preserve the exact `LICENSE` file
   from that commit, check SPDX declarations when present, reject mismatched/vendored files,
   and disclaim that repository-level licenses do not certify third-party dependencies.
5. Every acquired item stores immutable raw evidence bytes (SHA-256 content-addressed)
   and ALWAYS enters staging (`PENDING_REVIEW`, `human_verified=False`).
6. Project Gutenberg automated acquisition is intentionally deferred pending jurisdiction
   and bulk-access policy review.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from datasets.pretrain.pipeline import PretrainCorpusPipeline
from datasets.pretrain.schema import PRETRAIN_APPROVED_LICENSES, PRETRAIN_PROHIBITED_LICENSES

USER_AGENT = "MoonAI-SovereignPretrainAcquisition/3.1 (https://github.com/Prem759-0/NanoGPT)"
COMMIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RESPONSE_BYTES = 2_000_000
DEFAULT_MAX_RETRIES = 3

ALLOWED_FETCH_HOSTS: FrozenSet[str] = frozenset({
    "en.wikipedia.org",
    "hi.wikipedia.org",
    "mr.wikipedia.org",
    "simple.wikipedia.org",
    "raw.githubusercontent.com",
    "api.github.com",
    "github.com",
})

ALLOWED_WIKIMEDIA_HOSTS: FrozenSet[str] = frozenset({
    "en.wikipedia.org",
    "hi.wikipedia.org",
    "mr.wikipedia.org",
    "simple.wikipedia.org",
})

RECOGNIZED_SPDX_LICENSES: FrozenSet[str] = frozenset({
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-4.0",
    "CC-BY-SA-3.0",
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "0BSD",
    "PSF-2.0",
    "ISC",
})

# Canonical URL-prefix -> (license_id, canonical_url, required_title_tokens)
_CC_LICENSE_MAP: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    (
        "https://creativecommons.org/licenses/by-sa/4.0",
        "CC-BY-SA-4.0",
        "https://creativecommons.org/licenses/by-sa/4.0/",
        ("share alike 4.0", "sharealike 4.0", "by-sa 4.0"),
    ),
    (
        "https://creativecommons.org/licenses/by-sa/3.0",
        "CC-BY-SA-3.0",
        "https://creativecommons.org/licenses/by-sa/3.0/",
        ("share alike 3.0", "sharealike 3.0", "by-sa 3.0"),
    ),
    (
        "https://creativecommons.org/licenses/by/4.0",
        "CC-BY-4.0",
        "https://creativecommons.org/licenses/by/4.0/",
        ("attribution 4.0", "by 4.0"),
    ),
    (
        "https://creativecommons.org/licenses/by/3.0",
        "CC-BY-3.0",
        "https://creativecommons.org/licenses/by/3.0/",
        ("attribution 3.0", "by 3.0"),
    ),
    (
        "https://creativecommons.org/publicdomain/zero/1.0",
        "CC0-1.0",
        "https://creativecommons.org/publicdomain/zero/1.0/",
        ("cc0", "public domain dedication", "zero 1.0"),
    ),
)

_VENDORED_MARKERS: Tuple[str, ...] = (
    "vendored",
    "third-party code copied",
    "third_party/",
    "copied from ",
    "all rights reserved",
)


class AcquisitionSecurityError(ValueError):
    """Raised when a URL, redirect, response size, or license metadata fails safety validation."""


class _AllowlistedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Ensures HTTP redirects cannot downgrade to HTTP or escape ALLOWED_FETCH_HOSTS."""

    def __init__(self, allowed_hosts: FrozenSet[str]):
        super().__init__()
        self.allowed_hosts = allowed_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_fetch_url(newurl, allowed_hosts=self.allowed_hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def validate_fetch_url(
    url: str,
    allowed_hosts: FrozenSet[str] = ALLOWED_FETCH_HOSTS,
) -> urllib.parse.ParseResult:
    """Enforces HTTPS-only fetching from explicitly allowlisted hosts with no userinfo."""
    if not isinstance(url, str) or not url.strip():
        raise AcquisitionSecurityError("Empty or invalid fetch URL.")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        raise AcquisitionSecurityError(f"Insecure URL scheme rejected (HTTPS required): {url!r}")
    if parsed.username or parsed.password:
        raise AcquisitionSecurityError(f"URL userinfo rejected: {url!r}")
    host = (parsed.hostname or "").lower()
    if host not in allowed_hosts:
        raise AcquisitionSecurityError(
            f"Host '{host}' is not in acquisition allowlist: {sorted(allowed_hosts)}"
        )
    if parsed.port not in (None, 443):
        raise AcquisitionSecurityError(f"Non-standard HTTPS port rejected: {parsed.port}")
    return parsed


def safe_https_fetch(
    url: str,
    *,
    allowed_hosts: FrozenSet[str] = ALLOWED_FETCH_HOSTS,
    accept: str = "application/json, text/plain;q=0.9",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_retries: int = DEFAULT_MAX_RETRIES,
    opener_fn: Optional[Callable[..., Any]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[bytes, Dict[str, str]]:
    """
    Safely fetches bytes from an HTTPS allowlisted URL with bounded size, explicit timeout,
    redirect host verification, and exponential backoff on HTTP 429/5xx.
    """
    validate_fetch_url(url, allowed_hosts=allowed_hosts)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": accept},
    )
    opener = opener_fn or urllib.request.build_opener(_AllowlistedRedirectHandler(allowed_hosts)).open

    last_err: Optional[Exception] = None
    for attempt in range(max(1, max_retries)):
        try:
            with opener(req, timeout=timeout_seconds) as resp:
                status = int(getattr(resp, "status", 200))
                if status in (429, 500, 502, 503, 504):
                    if attempt + 1 < max_retries:
                        retry_after = 0.0
                        hdrs = getattr(resp, "headers", None)
                        if hdrs and hdrs.get("Retry-After"):
                            try:
                                retry_after = min(10.0, max(0.0, float(hdrs.get("Retry-After"))))
                            except ValueError:
                                retry_after = 0.0
                        sleep_fn(max(retry_after, min(8.0, 0.5 * (2 ** attempt))))
                        continue
                    raise RuntimeError(f"HTTP {status} after {max_retries} attempts for {url}")
                if status != 200:
                    raise RuntimeError(f"Unexpected HTTP {status} for {url}")

                hdrs = getattr(resp, "headers", None)
                if hdrs and hdrs.get("Content-Length"):
                    try:
                        cl = int(hdrs.get("Content-Length"))
                        if cl > max_bytes:
                            raise AcquisitionSecurityError(
                                f"Response Content-Length ({cl} bytes) exceeds limit ({max_bytes}) for {url}"
                            )
                    except ValueError:
                        pass

                chunks: List[bytes] = []
                total = 0
                while True:
                    chunk = resp.read(min(65536, max_bytes - total + 1))
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise AcquisitionSecurityError(
                            f"Response body exceeded maximum allowed size ({max_bytes} bytes) for {url}"
                        )
                    chunks.append(chunk)

                raw_headers = {str(k).lower(): str(v) for k, v in (hdrs.items() if hdrs else [])}
                return b"".join(chunks), raw_headers
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                ra = 0.0
                if exc.headers and exc.headers.get("Retry-After"):
                    try:
                        ra = min(10.0, max(0.0, float(exc.headers.get("Retry-After"))))
                    except ValueError:
                        ra = 0.0
                sleep_fn(max(ra, min(8.0, 0.5 * (2 ** attempt))))
                continue
            raise
        except AcquisitionSecurityError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                sleep_fn(min(8.0, 0.5 * (2 ** attempt)))
                continue
            raise

    if last_err is not None:
        raise last_err
    raise RuntimeError(f"Failed to fetch {url}")


def map_wikimedia_license(license_obj: Any) -> Tuple[str, str, bool]:
    """
    Maps a MediaWiki REST API `license` object (`{"url": ..., "title": ...}`)
    to `(license_id, canonical_license_url, share_alike_required)`.
    Fails closed on missing, prohibited (NC/ND), unsupported, or mismatched metadata.
    """
    if not isinstance(license_obj, dict):
        raise AcquisitionSecurityError(
            "Wikimedia license metadata missing or invalid (expected JSON object with 'url' and 'title')."
        )
    raw_url = str(license_obj.get("url") or "").strip()
    raw_title = str(license_obj.get("title") or "").strip()
    if not raw_url or not raw_title:
        raise AcquisitionSecurityError(
            f"Wikimedia license metadata incomplete: url={raw_url!r}, title={raw_title!r}"
        )

    url_lower = raw_url.lower()
    title_lower = raw_title.lower()
    if any(tok in url_lower or tok in title_lower for tok in ("/by-nc", "noncommercial", "/by-nd", "noderivs")):
        raise AcquisitionSecurityError(
            f"Prohibited NC/ND Wikimedia license rejected: {raw_title!r} ({raw_url!r})"
        )

    for url_prefix, lic_id, canon_url, title_tokens in _CC_LICENSE_MAP:
        if url_lower.startswith(url_prefix):
            if not any(tok in title_lower for tok in title_tokens):
                raise AcquisitionSecurityError(
                    f"Wikimedia license URL/title mismatch: url={raw_url!r} vs title={raw_title!r}"
                )
            share_alike = bool(PRETRAIN_APPROVED_LICENSES[lic_id]["share_alike"])
            return lic_id, canon_url, share_alike

    raise AcquisitionSecurityError(
        f"Unsupported or unrecognized Wikimedia license: title={raw_title!r}, url={raw_url!r}"
    )


class _MediaWikiProseExtractor(HTMLParser):
    """Deterministic stdlib HTML-to-prose extractor skipping navboxes, refs, tables, scripts & media."""

    _SKIP_TAGS = frozenset({"script", "style", "table", "figure", "figcaption", "sup", "nav", "footer", "math", "noscript"})
    _SKIP_CLASS_TOKENS = (
        "reflist",
        "references",
        "navbox",
        "infobox",
        "sidebar",
        "metadata",
        "mw-editsection",
        "catlinks",
        "toc",
        "hatnote",
        "shortdescription",
    )

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_p = False
        self._buf: List[str] = []
        self.paragraphs: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "").lower()
        is_skip_class = any(tok in cls for tok in self._SKIP_CLASS_TOKENS)
        if self._skip_depth > 0 or t in self._SKIP_TAGS or is_skip_class:
            self._skip_depth += 1
            return
        if t == "p":
            self._in_p = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "p" and self._in_p:
            self._in_p = False
            text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if len(text) >= 40:
                self.paragraphs.append(text)
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._in_p:
            self._buf.append(data)


def extract_mediawiki_html_prose(html_text: str) -> str:
    """Deterministically extracts clean body `<p>` prose from MediaWiki revision HTML."""
    parser = _MediaWikiProseExtractor()
    parser.feed(html_text or "")
    parser.close()
    return "\n\n".join(parser.paragraphs).strip()


def extract_spdx_identifier(text_sample: str) -> Optional[str]:
    """Extracts an explicit `SPDX-License-Identifier:` declaration from source file headers if present."""
    for line in (text_sample or "").splitlines()[:40]:
        marker = "SPDX-License-Identifier:"
        if marker in line:
            tail = line.split(marker, 1)[1].strip().strip("*/# ").split()
            if tail:
                return tail[0]
    return None


def _has_existing_staged_or_approved_doc(
    pipeline: PretrainCorpusPipeline,
    doc_id: str,
    revision_or_version: str,
) -> Optional[str]:
    """Idempotency helper returning current location if doc_id + revision already exists."""
    import os

    candidates_file = pipeline.candidates_path
    if os.path.isfile(candidates_file):
        with open(candidates_file, "r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                if rec.get("doc_id") == doc_id:
                    if rec.get("revision_or_version") == revision_or_version:
                        return "ALREADY_STAGED_SAME_REVISION"
                    return "DOC_ID_EXISTS_DIFFERENT_REVISION"
    for sp in ("train", "val", "test"):
        mp = pipeline.manifest_path(sp)
        if os.path.isfile(mp):
            with open(mp, "r", encoding="utf-8") as f:
                for line in f:
                    raw = line.strip()
                    if not raw:
                        continue
                    rec = json.loads(raw)
                    if rec.get("doc_id") == doc_id:
                        return f"ALREADY_APPROVED_{sp.upper()}"
    return None


def import_wikimedia_rest_bundle(
    *,
    pipeline: PretrainCorpusPipeline,
    doc_id: str,
    wiki_host: str,
    metadata_bytes: bytes,
    revision_bytes: bytes,
    html_bytes: Optional[bytes] = None,
    extracted_text: Optional[str] = None,
    language: str = "en",
    domain: str = "general_knowledge",
    expected_license_id: Optional[str] = None,
    expected_revision_id: Optional[str] = None,
    document_group_id: Optional[str] = None,
    retrieved_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verifies and stages an official MediaWiki REST API (`page/bare` + pinned `revision`) bundle.
    Preserves the raw API JSON evidence envelope verbatim in immutable SHA-256 snapshot storage.
    Never hardcodes a license version and never auto-approves candidates.
    """
    host = wiki_host.lower().strip()
    if host not in ALLOWED_WIKIMEDIA_HOSTS:
        raise AcquisitionSecurityError(f"Unsupported Wikimedia host: {host!r}")

    meta = json.loads(metadata_bytes.decode("utf-8"))
    rev = json.loads(revision_bytes.decode("utf-8"))

    page_id = meta.get("id")
    page_key = str(meta.get("key") or "").strip()
    page_title = str(meta.get("title") or "").strip()
    latest = meta.get("latest") or {}
    meta_rev_id = str(latest.get("id") or "").strip()
    rev_id = str(rev.get("id") or "").strip()
    rev_page = rev.get("page") or {}
    rev_page_id = rev_page.get("id")
    rev_ts = str(rev.get("timestamp") or latest.get("timestamp") or "").strip()

    if not page_id or not page_key or not page_title:
        raise AcquisitionSecurityError("Wikimedia page metadata missing id/key/title.")
    if not rev_id or not meta_rev_id:
        raise AcquisitionSecurityError("Wikimedia payload missing pinned revision ID.")
    if expected_revision_id and rev_id != str(expected_revision_id):
        raise AcquisitionSecurityError(
            f"Revision mismatch: expected {expected_revision_id!r}, got {rev_id!r}."
        )
    if rev_page_id != page_id:
        raise AcquisitionSecurityError(
            f"Wikimedia page/revision mismatch: page.id={page_id!r} != revision.page.id={rev_page_id!r}."
        )

    # Validate BOTH page and revision license objects dynamically
    meta_lic_id, meta_lic_url, share_alike = map_wikimedia_license(meta.get("license"))
    rev_lic_id, rev_lic_url, rev_sa = map_wikimedia_license(rev.get("license"))
    if meta_lic_id != rev_lic_id or meta_lic_url != rev_lic_url or share_alike != rev_sa:
        raise AcquisitionSecurityError(
            f"Wikimedia page/revision license mismatch: page={meta_lic_id} vs revision={rev_lic_id}."
        )
    if expected_license_id and meta_lic_id != expected_license_id:
        raise AcquisitionSecurityError(
            f"Wikimedia license mismatch for '{doc_id}': expected {expected_license_id!r}, API returned {meta_lic_id!r}."
        )

    source_wikitext = str(rev.get("source") or "")
    if source_wikitext.lstrip().upper().startswith("#REDIRECT"):
        raise AcquisitionSecurityError(
            f"Refusing Wikimedia redirect stub for '{page_title}' (rev={rev_id}). Resolve redirect target first."
        )

    if extracted_text is not None:
        prose_text = extracted_text.strip()
        extract_step = "caller_supplied_extracted_text_non_generative"
    elif html_bytes is not None:
        prose_text = extract_mediawiki_html_prose(html_bytes.decode("utf-8", errors="strict"))
        extract_step = "mediawiki_revision_html_prose_extraction_non_generative"
    else:
        raise ValueError("Either html_bytes or extracted_text is required for MediaWiki revision extraction.")

    if not prose_text:
        raise ValueError(f"Empty extracted prose for Wikimedia page '{page_title}' (rev={rev_id}).")

    encoded_key = urllib.parse.quote(page_key, safe="")
    pinned_url = f"https://{host}/w/index.php?title={encoded_key}&oldid={rev_id}"
    rev_user = (rev.get("user") or {}).get("name") or "Wikimedia contributors"
    attribution_text = (
        f"Wikipedia contributors (latest editor: {rev_user}), '{page_title}' "
        f"(page_id={page_id}, oldid={rev_id}), {pinned_url}, {meta_lic_id}"
    )

    retrieved_ts = retrieved_at_utc or datetime.now(timezone.utc).isoformat()
    evidence_envelope = {
        "adapter": "wikimedia_mediawiki_rest_v1",
        "wiki_host": host,
        "page_id": page_id,
        "page_key": page_key,
        "page_title": page_title,
        "revision_id": rev_id,
        "revision_timestamp": rev_ts,
        "pinned_url": pinned_url,
        "retrieved_at_utc": retrieved_ts,
        "metadata_response_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "revision_response_sha256": hashlib.sha256(revision_bytes).hexdigest(),
        "html_response_sha256": hashlib.sha256(html_bytes).hexdigest() if html_bytes is not None else None,
        "metadata_response": meta,
        "revision_response": rev,
    }
    raw_envelope_bytes = json.dumps(evidence_envelope, ensure_ascii=False, sort_keys=True).encode("utf-8")

    license_evidence = {
        "verification_method": "official_api_metadata",
        "evidence_url": meta["license"]["url"],
        "evidence_excerpt": (
            f"MediaWiki REST API returned license title='{meta['license']['title']}' "
            f"url='{meta['license']['url']}' (page_id={page_id}, oldid={rev_id})"
        ),
        "retrieved_license_metadata": {
            "page_license": meta["license"],
            "revision_license": rev["license"],
        },
        "embedded_third_party_media_excluded": True,
        "share_alike_review_required": share_alike,
        "redistribution_permitted": True,
        "training_permitted": True,
        "human_verified": False,
    }

    return pipeline.submit_candidate(
        doc_id=doc_id,
        document_group_id=document_group_id or f"wikimedia_{language}_{page_id}",
        raw_text=prose_text,
        raw_bytes=raw_envelope_bytes,
        source_id=f"wikimedia_{language}_{page_id}",
        original_url=pinned_url,
        revision_or_version=f"oldid_{rev_id}",
        publisher_or_author="Wikipedia contributors / Wikimedia Foundation",
        license_id=meta_lic_id,
        license_url=meta_lic_url,
        attribution_required=True,
        attribution_text=attribution_text,
        share_alike_required=share_alike,
        language=language,
        domain=domain,
        retrieval_timestamp_utc=retrieved_ts,
        license_evidence=license_evidence,
        extra_processing_steps=[
            {
                "step": extract_step,
                "timestamp_utc": retrieved_ts,
                "note": (
                    f"Extracted verbatim prose from MediaWiki revision {rev_id} without AI/paraphrasing; "
                    "tables, figures, scripts, citations, and embedded third-party media excluded."
                ),
            }
        ],
    )


def import_verified_wikimedia_payload(
    *,
    pipeline: PretrainCorpusPipeline,
    doc_id: str,
    raw_json_bytes: bytes,
    page_url: str,
    revision_id: str,
    language: str = "en",
    domain: str = "general_knowledge",
    expected_license_id: Optional[str] = None,
    document_group_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validates a Wikimedia JSON extract payload containing EXPLICIT `license` metadata (`url` + `title`).
    Refuses payloads without verifiable license metadata (never hardcodes CC-BY-SA-4.0).
    """
    if not revision_id or not str(revision_id).strip():
        raise ValueError("Wikimedia snapshot import requires explicit pinned revision_id (oldid).")
    parsed = json.loads(raw_json_bytes.decode("utf-8"))
    lic_id, canon_url, share_alike = map_wikimedia_license(parsed.get("license"))
    if expected_license_id and lic_id != expected_license_id:
        raise AcquisitionSecurityError(
            f"Wikimedia payload license mismatch: expected {expected_license_id!r}, got {lic_id!r}."
        )
    extract_text = parsed.get("extract") or parsed.get("text") or ""
    if not extract_text.strip():
        raise ValueError("Wikimedia payload contains no non-generative extract text.")
    canonical_title = parsed.get("title") or doc_id

    license_evidence = {
        "verification_method": "official_api_metadata",
        "evidence_url": parsed["license"]["url"],
        "evidence_excerpt": (
            f"Wikimedia payload license title='{parsed['license']['title']}' "
            f"url='{parsed['license']['url']}' (revision={revision_id}, title={canonical_title})"
        ),
        "retrieved_license_metadata": {"payload_license": parsed["license"]},
        "embedded_third_party_media_excluded": True,
        "share_alike_review_required": share_alike,
        "redistribution_permitted": True,
        "training_permitted": True,
        "human_verified": False,
    }

    return pipeline.submit_candidate(
        doc_id=doc_id,
        document_group_id=document_group_id or f"wikimedia_{canonical_title.lower().replace(' ', '_')}",
        raw_text=extract_text,
        raw_bytes=raw_json_bytes,
        source_id=f"wikimedia_{language}_{canonical_title.lower().replace(' ', '_')}",
        original_url=page_url,
        revision_or_version=f"revision_{revision_id}",
        publisher_or_author="Wikipedia contributors / Wikimedia Foundation",
        license_id=lic_id,
        license_url=canon_url,
        attribution_required=True,
        attribution_text=f"Wikipedia contributors, '{canonical_title}' ({page_url}), {lic_id}",
        share_alike_required=share_alike,
        language=language,
        domain=domain,
        license_evidence=license_evidence,
        extra_processing_steps=[
            {
                "step": "wikimedia_extract_extraction_non_generative",
                "timestamp_utc": parsed.get("timestamp", "pinned_revision"),
                "note": f"Extracted verbatim Wikimedia text field without paraphrasing/generation (rev={revision_id}).",
            }
        ],
    )


def fetch_wikimedia_article_to_staging(
    *,
    pipeline: PretrainCorpusPipeline,
    title: str,
    doc_id: str,
    language: str = "en",
    domain: str = "general_knowledge",
    expected_license_id: Optional[str] = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    fetcher: Callable[..., Tuple[bytes, Dict[str, str]]] = safe_https_fetch,
) -> Dict[str, Any]:
    """
    Fetches official MediaWiki REST `page/{title}/bare`, follows up to 3 same-host redirects,
    fetches pinned `revision/{id}` + `revision/{id}/html`, verifies license consistency,
    and stages strictly as PENDING_REVIEW.
    """
    wiki_host = f"{language}.wikipedia.org"
    if wiki_host not in ALLOWED_WIKIMEDIA_HOSTS:
        raise AcquisitionSecurityError(f"Language wiki host not allowlisted: {wiki_host!r}")

    cur_title = title.replace(" ", "_")
    meta_bytes = b""
    meta: Dict[str, Any] = {}
    for _hop in range(4):
        encoded = urllib.parse.quote(cur_title, safe="")
        bare_url = f"https://{wiki_host}/w/rest.php/v1/page/{encoded}/bare"
        meta_bytes, _ = fetcher(bare_url, allowed_hosts=ALLOWED_WIKIMEDIA_HOSTS, accept="application/json", timeout_seconds=timeout_seconds, max_bytes=max_bytes)
        meta = json.loads(meta_bytes.decode("utf-8"))
        redir = meta.get("redirect_target")
        if redir:
            target_url = urllib.parse.urljoin(bare_url, str(redir))
            parsed_redir = validate_fetch_url(target_url, allowed_hosts=frozenset({wiki_host}))
            m = re.search(r"/w/rest\.php/v1/page/([^/]+)/bare", parsed_redir.path)
            if not m:
                raise AcquisitionSecurityError(f"Unexpected MediaWiki redirect target: {redir!r}")
            cur_title = urllib.parse.unquote(m.group(1))
            continue
        break
    else:
        raise AcquisitionSecurityError(f"Too many MediaWiki redirects resolving title {title!r}")

    rev_id = str((meta.get("latest") or {}).get("id") or "").strip()
    if not rev_id:
        raise AcquisitionSecurityError(f"Missing latest revision ID for '{title}' on {wiki_host}.")

    existing = _has_existing_staged_or_approved_doc(pipeline, doc_id, f"oldid_{rev_id}")
    if existing == "ALREADY_STAGED_SAME_REVISION":
        return {"doc_id": doc_id, "status": "SKIPPED_IDEMPOTENT", "revision_or_version": f"oldid_{rev_id}"}
    if existing:
        raise ValueError(f"Cannot stage '{doc_id}' (oldid_{rev_id}): {existing}")

    rev_url = f"https://{wiki_host}/w/rest.php/v1/revision/{rev_id}"
    rev_bytes, _ = fetcher(rev_url, allowed_hosts=ALLOWED_WIKIMEDIA_HOSTS, accept="application/json", timeout_seconds=timeout_seconds, max_bytes=max_bytes)

    html_url = f"https://{wiki_host}/w/rest.php/v1/revision/{rev_id}/html"
    html_bytes, _ = fetcher(html_url, allowed_hosts=ALLOWED_WIKIMEDIA_HOSTS, accept="text/html", timeout_seconds=timeout_seconds, max_bytes=max_bytes)

    return import_wikimedia_rest_bundle(
        pipeline=pipeline,
        doc_id=doc_id,
        wiki_host=wiki_host,
        metadata_bytes=meta_bytes,
        revision_bytes=rev_bytes,
        html_bytes=html_bytes,
        language=language,
        domain=domain,
        expected_license_id=expected_license_id,
        expected_revision_id=rev_id,
    )


def import_github_pinned_payload(
    *,
    pipeline: PretrainCorpusPipeline,
    doc_id: str,
    owner: str,
    repo: str,
    commit_sha: str,
    file_path: str,
    file_bytes: bytes,
    license_file_path: str,
    license_file_bytes: bytes,
    declared_license_id: str,
    license_url: str,
    publisher_or_author: str,
    language: str,
    domain: str,
    require_spdx_header: bool = False,
    reject_vendored_markers: bool = True,
    document_group_id: Optional[str] = None,
    retrieved_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Imports a single file from a GitHub repository pinned to a full 40-char commit SHA,
    preserving both the file's raw bytes and the repo's exact LICENSE file from that commit.
    Rejects non-pinned refs, SPDX mismatches, prohibited licenses, and vendored markers.
    """
    sha_clean = (commit_sha or "").strip().lower()
    if not COMMIT_SHA40_RE.match(sha_clean):
        raise AcquisitionSecurityError(
            f"GitHub acquisition requires full 40-char hex commit SHA, got {commit_sha!r}."
        )
    if declared_license_id in PRETRAIN_PROHIBITED_LICENSES or declared_license_id not in PRETRAIN_APPROVED_LICENSES:
        raise AcquisitionSecurityError(
            f"Rejected GitHub license '{declared_license_id}' for '{doc_id}'."
        )

    clean_path = file_path.lstrip("/")
    if ".." in clean_path.split("/"):
        raise AcquisitionSecurityError(f"Path traversal rejected in file_path: {file_path!r}")
    if any(tok in clean_path.lower() for tok in ("/vendor/", "vendor/", "/third_party/", "third_party/", "node_modules/")):
        raise AcquisitionSecurityError(f"Third-party/vendored path rejected: {clean_path!r}")

    file_text = file_bytes.decode("utf-8", errors="strict")
    lic_text = license_file_bytes.decode("utf-8", errors="replace").strip()
    if len(lic_text) < 40:
        raise AcquisitionSecurityError(f"LICENSE file at '{license_file_path}' is empty or suspiciously short.")

    if reject_vendored_markers:
        low_head = file_text[:4000].lower()
        for marker in _VENDORED_MARKERS:
            if marker in low_head:
                raise AcquisitionSecurityError(
                    f"Rejected '{clean_path}': contains third-party/vendored notice marker {marker!r}."
                )

    detected_spdx = extract_spdx_identifier(file_text)
    if detected_spdx is not None:
        if detected_spdx != declared_license_id:
            raise AcquisitionSecurityError(
                f"SPDX mismatch in '{clean_path}': file declares {detected_spdx!r}, expected {declared_license_id!r}."
            )
        verification_method = "spdx_header"
    elif require_spdx_header:
        raise AcquisitionSecurityError(
            f"Missing required SPDX-License-Identifier header in '{clean_path}'."
        )
    else:
        verification_method = "repo_license_file"

    blob_url = f"https://github.com/{owner}/{repo}/blob/{sha_clean}/{clean_path}"
    lic_blob_url = f"https://github.com/{owner}/{repo}/blob/{sha_clean}/{license_file_path.lstrip('/')}"
    lic_meta = PRETRAIN_APPROVED_LICENSES[declared_license_id]
    share_alike = bool(lic_meta["share_alike"])
    retrieved_ts = retrieved_at_utc or datetime.now(timezone.utc).isoformat()

    envelope = {
        "adapter": "github_pinned_commit_v1",
        "owner": owner,
        "repo": repo,
        "commit_sha": sha_clean,
        "file_path": clean_path,
        "file_url": blob_url,
        "file_sha256": hashlib.sha256(file_bytes).hexdigest(),
        "license_file_path": license_file_path.lstrip("/"),
        "license_file_url": lic_blob_url,
        "license_file_sha256": hashlib.sha256(license_file_bytes).hexdigest(),
        "detected_spdx": detected_spdx,
        "retrieved_at_utc": retrieved_ts,
        "license_file_text": lic_text,
        "file_text": file_text,
    }
    raw_envelope_bytes = json.dumps(envelope, ensure_ascii=False, sort_keys=True).encode("utf-8")

    license_evidence = {
        "verification_method": verification_method,
        "evidence_url": lic_blob_url,
        "evidence_excerpt": (
            f"Pinned commit {sha_clean[:12]} {license_file_path} "
            f"(sha256={envelope['license_file_sha256'][:12]}..., spdx={detected_spdx or 'none'}). "
            "Repo-level LICENSE does not certify external dependencies or unattributed third-party snippets."
        ),
        "retrieved_license_metadata": {
            "declared_license_id": declared_license_id,
            "detected_spdx": detected_spdx,
            "license_file_sha256": envelope["license_file_sha256"],
            "license_file_url": lic_blob_url,
        },
        "repo_license_disclaimer": "Repository-level license file verified at commit SHA; human must confirm individual file coverage.",
        "share_alike_review_required": share_alike,
        "redistribution_permitted": True,
        "training_permitted": True,
        "human_verified": False,
    }

    return pipeline.submit_candidate(
        doc_id=doc_id,
        document_group_id=document_group_id or f"gh_{owner}_{repo}",
        raw_text=file_text,
        raw_bytes=raw_envelope_bytes,
        source_id=f"github_{owner}_{repo}_{sha_clean[:10]}",
        original_url=blob_url,
        revision_or_version=f"commit_{sha_clean}",
        publisher_or_author=publisher_or_author,
        license_id=declared_license_id,
        license_url=license_url,
        attribution_required=bool(lic_meta["attribution_recommended"]),
        attribution_text=f"{publisher_or_author} ({blob_url}, {declared_license_id})"
        if lic_meta["attribution_recommended"]
        else "",
        share_alike_required=share_alike,
        language=language,
        domain=domain,
        retrieval_timestamp_utc=retrieved_ts,
        license_evidence=license_evidence,
        extra_processing_steps=[
            {
                "step": "github_pinned_commit_file_fetch_non_generative",
                "timestamp_utc": retrieved_ts,
                "note": f"Fetched exact file '{clean_path}' and '{license_file_path}' at commit {sha_clean}.",
            }
        ],
    )


def fetch_github_pinned_file_to_staging(
    *,
    pipeline: PretrainCorpusPipeline,
    doc_id: str,
    owner: str,
    repo: str,
    commit_sha: str,
    file_path: str,
    license_file_path: str,
    declared_license_id: str,
    license_url: str,
    publisher_or_author: str,
    language: str,
    domain: str,
    require_spdx_header: bool = False,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    fetcher: Callable[..., Tuple[bytes, Dict[str, str]]] = safe_https_fetch,
) -> Dict[str, Any]:
    """Fetches a pinned GitHub commit file + its LICENSE file and stages strictly as PENDING_REVIEW."""
    sha_clean = (commit_sha or "").strip().lower()
    if not COMMIT_SHA40_RE.match(sha_clean):
        raise AcquisitionSecurityError(
            f"GitHub fetch requires full 40-char hex commit SHA, got {commit_sha!r}."
        )
    existing = _has_existing_staged_or_approved_doc(pipeline, doc_id, f"commit_{sha_clean}")
    if existing == "ALREADY_STAGED_SAME_REVISION":
        return {"doc_id": doc_id, "status": "SKIPPED_IDEMPOTENT", "revision_or_version": f"commit_{sha_clean}"}
    if existing:
        raise ValueError(f"Cannot stage '{doc_id}' (commit_{sha_clean}): {existing}")

    raw_base = f"https://raw.githubusercontent.com/{owner}/{repo}/{sha_clean}"
    file_url = f"{raw_base}/{file_path.lstrip('/')}"
    lic_url = f"{raw_base}/{license_file_path.lstrip('/')}"
    lic_bytes, _ = fetcher(lic_url, allowed_hosts=frozenset({"raw.githubusercontent.com"}), accept="text/plain", timeout_seconds=timeout_seconds, max_bytes=max_bytes)
    file_bytes, _ = fetcher(file_url, allowed_hosts=frozenset({"raw.githubusercontent.com"}), accept="text/plain", timeout_seconds=timeout_seconds, max_bytes=max_bytes)

    return import_github_pinned_payload(
        pipeline=pipeline,
        doc_id=doc_id,
        owner=owner,
        repo=repo,
        commit_sha=sha_clean,
        file_path=file_path,
        file_bytes=file_bytes,
        license_file_path=license_file_path,
        license_file_bytes=lic_bytes,
        declared_license_id=declared_license_id,
        license_url=license_url,
        publisher_or_author=publisher_or_author,
        language=language,
        domain=domain,
        require_spdx_header=require_spdx_header,
    )


def import_permissive_source_blob(
    *,
    pipeline: PretrainCorpusPipeline,
    doc_id: str,
    raw_bytes: bytes,
    source_id: str,
    original_url: str,
    revision_or_version: str,
    publisher_or_author: str,
    license_id: str,
    license_url: str,
    evidence_url: str,
    evidence_excerpt: str,
    language: str,
    domain: str,
    document_group_id: Optional[str] = None,
    require_spdx_header: bool = False,
) -> Dict[str, Any]:
    """
    Imports an explicit open-licensed document/code raw byte blob cleanly into PENDING_REVIEW.
    Rejects unclear licenses or failed SPDX checks fail-closed.
    """
    if license_id not in PRETRAIN_APPROVED_LICENSES:
        raise ValueError(f"Rejected source '{doc_id}': license '{license_id}' is not approved.")

    raw_text = raw_bytes.decode("utf-8", errors="strict")
    verification_method = "repo_license_file"
    if require_spdx_header:
        detected = extract_spdx_identifier(raw_text)
        if not detected or detected != license_id:
            raise ValueError(
                f"SPDX header verification failed for '{doc_id}': found {detected!r}, expected {license_id!r}."
            )
        verification_method = "spdx_header"

    lic_meta = PRETRAIN_APPROVED_LICENSES[license_id]
    evidence = {
        "verification_method": verification_method,
        "evidence_url": evidence_url,
        "evidence_excerpt": evidence_excerpt,
        "share_alike_review_required": bool(lic_meta["share_alike"]),
        "redistribution_permitted": True,
        "training_permitted": True,
        "human_verified": False,
    }
    return pipeline.submit_candidate(
        doc_id=doc_id,
        document_group_id=document_group_id or source_id,
        raw_text=raw_text,
        raw_bytes=raw_bytes,
        source_id=source_id,
        original_url=original_url,
        revision_or_version=revision_or_version,
        publisher_or_author=publisher_or_author,
        license_id=license_id,
        license_url=license_url,
        attribution_required=bool(lic_meta["attribution_recommended"]),
        attribution_text=f"{publisher_or_author} ({original_url}, {license_id})"
        if lic_meta["attribution_recommended"]
        else "",
        share_alike_required=bool(lic_meta["share_alike"]),
        language=language,
        domain=domain,
        license_evidence=evidence,
    )
