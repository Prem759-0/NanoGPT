"""
datasets/pretrain/acquisition.py
Non-Generative Sovereign Corpus Acquisition Adapters for Stage A Raw-Text Pretraining.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Rules Enforced:
1. Non-generative only: never paraphrases, translates, summarizes, or calls external AI APIs.
2. Only accepts sources with explicit verifiable open-license metadata and immutable
   raw-source byte snapshots stored in content-addressed storage.
3. Newly fetched or imported documents ALWAYS enter staging (`PENDING_REVIEW`, `human_verified=False`),
   NEVER directly into approved training manifests.
4. Ambiguous, commercial-restricted, NC/ND, or missing-license sources fail closed or enter `REJECTED`.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from datasets.pretrain.pipeline import PretrainCorpusPipeline
from datasets.pretrain.schema import PRETRAIN_APPROVED_LICENSES

USER_AGENT = "MoonAI-SovereignPretrainAcquisition/3.0.1 (https://github.com/Prem759-0/NanoGPT)"
RECOGNIZED_SPDX_LICENSES = frozenset({
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "0BSD",
    "PSF-2.0",
    "ISC",
})


def extract_spdx_identifier(text_sample: str) -> Optional[str]:
    """Extracts an explicit `SPDX-License-Identifier:` declaration from source file headers if present."""
    for line in (text_sample or "").splitlines()[:40]:
        marker = "SPDX-License-Identifier:"
        if marker in line:
            ident = line.split(marker, 1)[1].strip().strip("*/# ").split()[0]
            return ident
    return None


def import_verified_wikimedia_payload(
    *,
    pipeline: PretrainCorpusPipeline,
    doc_id: str,
    raw_json_bytes: bytes,
    page_url: str,
    revision_id: str,
    language: str = "en",
    domain: str = "general_knowledge",
    document_group_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Non-generative importer for official Wikimedia JSON extracts pinned to a revision ID.
    Retains original raw JSON bytes in immutable snapshot storage and stages as PENDING_REVIEW.
    """
    if not revision_id or not str(revision_id).strip():
        raise ValueError("Wikimedia snapshot import requires explicit pinned revision_id (oldid).")
    parsed = json.loads(raw_json_bytes.decode("utf-8"))
    extract_text = parsed.get("extract") or parsed.get("text") or ""
    if not extract_text.strip():
        raise ValueError("Wikimedia payload contains no non-generative extract text.")
    canonical_title = parsed.get("title") or doc_id

    license_evidence = {
        "verification_method": "official_api_metadata",
        "evidence_url": "https://wikimediafoundation.org/wiki/Terms_of_Use",
        "evidence_excerpt": f"Wikimedia Content CC-BY-SA-4.0 (pinned revision={revision_id}, title={canonical_title})",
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
        license_id="CC-BY-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        attribution_required=True,
        attribution_text=f"Wikipedia contributors, '{canonical_title}' ({page_url}), CC-BY-SA-4.0",
        share_alike_required=True,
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


def fetch_wikimedia_summary_to_staging(
    *,
    pipeline: PretrainCorpusPipeline,
    title: str,
    doc_id: str,
    language: str = "en",
    domain: str = "general_knowledge",
    timeout_seconds: float = 15.0,
) -> Dict[str, Any]:
    """
    Network adapter for official Wikimedia REST summary API. Fails closed if revision ID
    is absent or response is not valid JSON. Never auto-approves downloaded materials.
    """
    encoded_title = urllib.parse.quote(title.replace(" ", "_"), safe="")
    url = f"https://{language}.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        if getattr(resp, "status", 200) != 200:
            raise RuntimeError(f"Wikimedia API returned HTTP {resp.status} for {url}")
        raw_bytes = resp.read()

    parsed = json.loads(raw_bytes.decode("utf-8"))
    revision = str(parsed.get("revision") or parsed.get("tid") or "").strip()
    if not revision:
        raise ValueError(f"Refusing Wikimedia download '{title}': response missing immutable revision identifier.")
    page_url = (
        parsed.get("content_urls", {}).get("desktop", {}).get("page")
        or f"https://{language}.wikipedia.org/w/index.php?title={encoded_title}&oldid={revision}"
    )
    return import_verified_wikimedia_payload(
        pipeline=pipeline,
        doc_id=doc_id,
        raw_json_bytes=raw_bytes,
        page_url=page_url,
        revision_id=revision,
        language=language,
        domain=domain,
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
        attribution_text=f"{publisher_or_author} ({original_url}, {license_id})" if lic_meta["attribution_recommended"] else "",
        share_alike_required=bool(lic_meta["share_alike"]),
        language=language,
        domain=domain,
        license_evidence=evidence,
    )
