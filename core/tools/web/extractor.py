"""
Moon AI — Sovereign Safe Website Content Reader & Extractor
Phase 2.9.1 Module 3 Vertical Slice: Website URL Reading.

Responsibilities:
  - Fetch public HTTP/HTTPS pages strictly through `SafeHTTPClient` (SSRF + DNS-pinned).
  - Never bypass authentication, paywalls, CAPTCHAs, DRM, or access controls.
  - Never execute arbitrary JavaScript.
  - Extract readable article text, title, canonical URL, publication date, and headings
    while stripping scripts, styles, navigation chrome, ads, forms, and boilerplate.
  - Enforce extraction character quotas (default 16,000 chars) and wrap content as untrusted data.
"""
from __future__ import annotations

import html as html_lib
import json
import re
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple

from .client import DEFAULT_ALLOWED_CONTENT_TYPES, FetchResult, FetchStatus, SafeHTTPClient
from .prompt_guard import wrap_untrusted_content
from .ssrf_guard import SSRFSecurityError, validate_url


MAX_EXTRACTED_CHARS = 16000
WEB_READER_ALLOWED_CONTENT_TYPES = DEFAULT_ALLOWED_CONTENT_TYPES | {"application/pdf"}

_SKIP_TAGS = {
    "script", "style", "noscript", "iframe", "object", "embed", "applet",
    "svg", "canvas", "template", "form", "button", "select", "option", "input", "textarea",
}
_VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}
_CHROME_TAGS = {"nav", "footer", "aside"}
_BOILERPLATE_HINTS = (
    "cookie", "consent", "navbar", "nav-bar", "site-header", "site-footer",
    "sidebar", "breadcrumb", "advert", "advertisement", "promo-banner", "social-share",
    "newsletter-signup",
)
_BLOCK_BREAK_TAGS = {
    "p", "div", "section", "article", "main", "li", "blockquote", "pre",
    "tr", "br", "hr", "dt", "dd", "figcaption",
}
_HEADING_LEVELS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

_PAYWALL_INDICATORS = (
    "subscribe to continue reading",
    "create a free account to continue",
    "already a subscriber? sign in",
    "you have reached your article limit",
    "enable javascript and cookies to continue",
    "checking if the site connection is secure",
    "verify you are human",
    "please enable js and disable any ad blocker",
)


class _ReadableHTMLParser(HTMLParser):
    """Pure-Python DOM reader stripping scripts/chrome while preserving article & heading structure."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_head = False
        self.title_chunks: List[str] = []
        self.in_title = False
        self.canonical_url: Optional[str] = None
        self.meta: Dict[str, str] = {}
        self.json_ld_blocks: List[str] = []
        self._in_ld_json = False
        self._ld_chunks: List[str] = []

        self.skip_stack: List[str] = []
        self.active_heading: Optional[str] = None
        self.heading_buf: List[str] = []

        self.article_stack: List[str] = []
        self.body_stack: List[str] = []

        self.article_tokens: List[str] = []
        self.body_tokens: List[str] = []
        self.headings: List[str] = []
        self.time_tags: List[str] = []

    @staticmethod
    def _pop_matching(stack: List[str], tag: str) -> None:
        """Pops back to the nearest matching open tag so optional unclosed HTML tags cannot leak."""
        for idx in range(len(stack) - 1, -1, -1):
            if stack[idx] == tag:
                del stack[idx:]
                return

    def _attr_map(self, attrs: List[Tuple[str, Optional[str]]]) -> Dict[str, str]:
        return {str(k).lower(): str(v or "") for k, v in attrs}

    def _looks_boilerplate(self, tag: str, amap: Dict[str, str]) -> bool:
        if tag in _CHROME_TAGS and not self.article_stack:
            return True
        if amap.get("role", "").lower() in {"navigation", "banner", "contentinfo", "search"}:
            return True
        if amap.get("aria-hidden", "").lower() == "true":
            return True
        ident = f"{amap.get('id', '')} {amap.get('class', '')}".lower()
        return any(hint in ident for hint in _BOILERPLATE_HINTS)

    def _append_token(self, text: str) -> None:
        if self.body_stack:
            self.body_tokens.append(text)
        if self.article_stack:
            self.article_tokens.append(text)

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        amap = self._attr_map(attrs)

        if t == "head":
            self.in_head = True
        elif t == "title" and not self.skip_stack and (self.in_head or not self.body_stack):
            self.in_title = True
        elif t == "link" and "canonical" in amap.get("rel", "").lower().split():
            href = amap.get("href", "").strip()
            if href:
                self.canonical_url = href
        elif t == "meta":
            key = (amap.get("property") or amap.get("name") or amap.get("itemprop") or "").strip().lower()
            val = amap.get("content", "").strip()
            if key and val and key not in self.meta:
                self.meta[key] = val
        elif t == "time":
            dt = amap.get("datetime", "").strip()
            if dt:
                self.time_tags.append(dt)
        elif t == "script" and amap.get("type", "").lower().strip() == "application/ld+json":
            self._in_ld_json = True
            self._ld_chunks = []

        # HTML5 void elements never emit closing tags; never push them onto open-tag stacks
        if t in _VOID_TAGS:
            if not self.skip_stack and t in _BLOCK_BREAK_TAGS:
                self._append_token("\n")
            return

        if self.skip_stack:
            self.skip_stack.append(t)
            return

        if t in _SKIP_TAGS or self._looks_boilerplate(t, amap):
            self.skip_stack.append(t)
            return

        if t == "body" or self.body_stack:
            self.body_stack.append(t)
        if t in ("article", "main") or amap.get("role", "").lower() == "main" or self.article_stack:
            self.article_stack.append(t)

        if t in _HEADING_LEVELS:
            self.active_heading = t
            self.heading_buf = []
        elif t == "li":
            self._append_token("\n- ")
        elif t in _BLOCK_BREAK_TAGS:
            self._append_token("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _VOID_TAGS:
            return
        if t == "head":
            self.in_head = False
        elif t == "title":
            self.in_title = False
        elif t == "script" and self._in_ld_json:
            self._in_ld_json = False
            raw_ld = "".join(self._ld_chunks).strip()
            if raw_ld:
                self.json_ld_blocks.append(raw_ld)
            self._ld_chunks = []

        if self.skip_stack:
            self._pop_matching(self.skip_stack, t)
            return

        if t in _HEADING_LEVELS and self.active_heading == t:
            heading_text = " ".join("".join(self.heading_buf).split())
            if heading_text:
                prefix = "#" * _HEADING_LEVELS[t]
                self.headings.append(heading_text)
                self._append_token(f"\n\n{prefix} {heading_text}\n\n")
            self.active_heading = None
            self.heading_buf = []
        elif t in _BLOCK_BREAK_TAGS:
            self._append_token("\n")

        self._pop_matching(self.article_stack, t)
        self._pop_matching(self.body_stack, t)

    def handle_data(self, data: str) -> None:
        if self._in_ld_json:
            self._ld_chunks.append(data)
            return
        if self.in_title:
            self.title_chunks.append(data)
            return
        if self.skip_stack or self.in_head:
            return
        if self.active_heading is not None:
            self.heading_buf.append(data)
            return
        # Ignore text outside body unless no <body> existed at all (fragment HTML)
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if not self.body_stack:
            self.body_tokens.append(f" {cleaned} ")
        else:
            self._append_token(f" {cleaned} ")


def _normalize_extracted_lines(tokens: List[str]) -> str:
    joined = "".join(tokens)
    lines = [" ".join(line.split()) for line in joined.splitlines()]
    out_lines: List[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1 and out_lines:
                out_lines.append("")
        else:
            blank_streak = 0
            out_lines.append(line)
    return "\n".join(out_lines).strip()


def _extract_publication_date(parser: _ReadableHTMLParser) -> Optional[str]:
    date_keys = (
        "article:published_time",
        "og:published_time",
        "datepublished",
        "publish_date",
        "pubdate",
        "date",
        "dc.date",
        "dc.date.issued",
        "parsely-pub-date",
    )
    for k in date_keys:
        if parser.meta.get(k):
            return parser.meta[k]

    for ld_raw in parser.json_ld_blocks:
        try:
            ld_data = json.loads(ld_raw)
        except Exception:
            continue
        items = ld_data if isinstance(ld_data, list) else [ld_data]
        for item in items:
            if isinstance(item, dict) and item.get("datePublished"):
                return str(item["datePublished"]).strip()

    for dt in parser.time_tags:
        if re.match(r"^\d{4}-\d{2}-\d{2}", dt):
            return dt
    return parser.time_tags[0] if parser.time_tags else None


def _extract_pdf_bytes_text(raw_bytes: bytes) -> str:
    """Extracts literal text tokens from uncompressed/standard PDF text operators safely in memory."""
    chunks: List[str] = []
    for match in re.findall(rb"\(([^()]{1,400})\)\s*Tj", raw_bytes):
        decoded = match.decode("latin1", errors="replace").replace("\\(", "(").replace("\\)", ")").strip()
        if decoded and any(c.isalnum() for c in decoded):
            chunks.append(decoded)
    return " ".join(chunks).strip()


@dataclass
class WebReadResult:
    """Structured result for Moon Web Website URL Reader."""
    source_url: str
    final_url: str
    canonical_url: Optional[str]
    domain: str
    source_type: str
    title: str
    publication_date: Optional[str]
    author: Optional[str]
    site_name: Optional[str]
    content_text: str
    headings: List[str]
    excerpt: str
    content_length_chars: int
    truncated: bool
    status: str
    retrieval_method: str
    http_status_code: Optional[int]
    accessed_at_utc: str
    warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    untrusted_content_wrapped: str = ""
    injection_warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_accessible(self) -> bool:
        return self.status == "ACCESSIBLE" and bool(self.content_text.strip())


class WebPageReader:
    """Retrieves and cleanly extracts readable text and metadata from public HTTP(S) URLs."""

    def __init__(
        self,
        client: Optional[SafeHTTPClient] = None,
        max_extracted_chars: int = MAX_EXTRACTED_CHARS,
    ) -> None:
        self.client = client or SafeHTTPClient(
            connect_timeout=5.0,
            read_timeout=10.0,
            max_response_size=2 * 1024 * 1024,
            max_redirects=3,
            allowed_content_types=WEB_READER_ALLOWED_CONTENT_TYPES,
        )
        if set(self.client.allowed_content_types) == set(DEFAULT_ALLOWED_CONTENT_TYPES):
            self.client.allowed_content_types = WEB_READER_ALLOWED_CONTENT_TYPES
        self.max_extracted_chars = int(max_extracted_chars)

    def read_url(self, url: str, max_chars: Optional[int] = None) -> WebReadResult:
        accessed_at = datetime.now(timezone.utc).isoformat()
        clean_url = str(url or "").strip()
        char_cap = min(int(max_chars or self.max_extracted_chars), self.max_extracted_chars)

        try:
            validated = validate_url(clean_url, socket_resolver=self.client.socket_resolver)
            domain = validated.hostname
        except SSRFSecurityError as exc:
            parsed = urllib.parse.urlparse(clean_url)
            return WebReadResult(
                source_url=clean_url,
                final_url=clean_url,
                canonical_url=None,
                domain=parsed.hostname or "",
                source_type="webpage",
                title="",
                publication_date=None,
                author=None,
                site_name=None,
                content_text="",
                headings=[],
                excerpt="",
                content_length_chars=0,
                truncated=False,
                status="BLOCKED_SSRF",
                retrieval_method="safe_http_ssrf_guard",
                http_status_code=None,
                accessed_at_utc=accessed_at,
                warnings=["Blocked by Moon Anti-SSRF guard."],
                error_message=str(exc),
            )

        fetch_res: FetchResult = self.client.get(clean_url)
        final_url = fetch_res.final_url or clean_url
        final_domain = urllib.parse.urlparse(final_url).hostname or domain

        if not fetch_res.is_success:
            return WebReadResult(
                source_url=clean_url,
                final_url=final_url,
                canonical_url=None,
                domain=final_domain,
                source_type="webpage",
                title="",
                publication_date=None,
                author=None,
                site_name=None,
                content_text="",
                headings=[],
                excerpt="",
                content_length_chars=0,
                truncated=False,
                status=fetch_res.status.value,
                retrieval_method="safe_http_get",
                http_status_code=fetch_res.status_code,
                accessed_at_utc=accessed_at,
                warnings=[fetch_res.error_message] if fetch_res.error_message else [],
                error_message=fetch_res.error_message or f"Retrieval failed with status {fetch_res.status.value}",
                metadata={"redirect_history": fetch_res.redirect_history, "content_type": fetch_res.content_type},
            )

        mime = (fetch_res.content_type or "text/html").lower()
        warnings: List[str] = []
        title = ""
        canonical_url: Optional[str] = final_url
        pub_date: Optional[str] = None
        author: Optional[str] = None
        site_name: Optional[str] = final_domain
        headings: List[str] = []
        extracted = ""
        source_type = "webpage"
        retrieval_method = "safe_http_html_extractor"

        if mime in ("text/html", "application/xhtml+xml"):
            parser = _ReadableHTMLParser()
            parser.feed(fetch_res.content_text)
            parser.close()

            raw_title = " ".join("".join(parser.title_chunks).split())
            title = html_lib.unescape(raw_title or parser.meta.get("og:title") or parser.meta.get("twitter:title") or "").strip()
            if parser.canonical_url:
                canonical_url = urllib.parse.urljoin(final_url, parser.canonical_url)
            pub_date = _extract_publication_date(parser)
            author = parser.meta.get("author") or parser.meta.get("article:author")
            site_name = parser.meta.get("og:site_name") or final_domain
            headings = parser.headings[:40]

            art_text = _normalize_extracted_lines(parser.article_tokens)
            body_text = _normalize_extracted_lines(parser.body_tokens)
            # Prefer <article>/<main> when substantive; keep <body> when page omits semantic wrappers
            if len(art_text) >= 200 or (len(art_text) > 0 and len(art_text) >= int(len(body_text) * 0.45)):
                extracted = art_text
            else:
                extracted = body_text

            low_sample = extracted.lower()[:3000]
            if len(extracted) < 800 and any(ind in low_sample for ind in _PAYWALL_INDICATORS):
                return WebReadResult(
                    source_url=clean_url,
                    final_url=final_url,
                    canonical_url=canonical_url,
                    domain=final_domain,
                    source_type="webpage",
                    title=title,
                    publication_date=pub_date,
                    author=author,
                    site_name=site_name,
                    content_text="",
                    headings=headings,
                    excerpt="",
                    content_length_chars=0,
                    truncated=False,
                    status="PAYWALL_OR_GATED",
                    retrieval_method=retrieval_method,
                    http_status_code=fetch_res.status_code,
                    accessed_at_utc=accessed_at,
                    warnings=["Page appears to require subscription, login, or anti-bot verification. Moon never bypasses paywalls or CAPTCHAs."],
                    error_message="Target page is gated behind a paywall, login wall, or browser challenge.",
                    metadata={"content_type": mime},
                )
        elif mime in ("text/plain", "text/markdown", "text/csv", "application/json", "text/xml", "application/xml", "application/rss+xml", "application/atom+xml"):
            source_type = "structured_data" if mime in ("application/json", "text/csv", "text/xml", "application/xml", "application/rss+xml", "application/atom+xml") else "plain_text"
            retrieval_method = "safe_http_text_reader"
            if mime == "application/json":
                try:
                    parsed_json = json.loads(fetch_res.content_text)
                    extracted = json.dumps(parsed_json, indent=2, ensure_ascii=False)
                except Exception:
                    extracted = fetch_res.content_text
            else:
                extracted = fetch_res.content_text.strip()
            title = title or urllib.parse.urlparse(final_url).path.rsplit("/", 1)[-1] or final_domain
        elif mime == "application/pdf":
            source_type = "pdf_document"
            retrieval_method = "safe_http_pdf_text_reader"
            extracted = _extract_pdf_bytes_text(fetch_res.raw_bytes)
            title = urllib.parse.urlparse(final_url).path.rsplit("/", 1)[-1] or final_domain
            if not extracted:
                warnings.append("PDF binary stream contained no extractable literal text (may use compressed object streams or scanned images).")
        else:
            return WebReadResult(
                source_url=clean_url,
                final_url=final_url,
                canonical_url=canonical_url,
                domain=final_domain,
                source_type="unsupported",
                title="",
                publication_date=pub_date,
                author=author,
                site_name=site_name,
                content_text="",
                headings=[],
                excerpt="",
                content_length_chars=0,
                truncated=False,
                status="UNSUPPORTED_CONTENT_TYPE",
                retrieval_method="safe_http_get",
                http_status_code=fetch_res.status_code,
                accessed_at_utc=accessed_at,
                warnings=[f"Unsupported format: {mime}"],
                error_message=f"Unsupported content type '{mime}'.",
            )

        if not extracted.strip():
            return WebReadResult(
                source_url=clean_url,
                final_url=final_url,
                canonical_url=canonical_url,
                domain=final_domain,
                source_type=source_type,
                title=title,
                publication_date=pub_date,
                author=author,
                site_name=site_name,
                content_text="",
                headings=headings,
                excerpt="",
                content_length_chars=0,
                truncated=False,
                status="EXTRACTION_EMPTY",
                retrieval_method=retrieval_method,
                http_status_code=fetch_res.status_code,
                accessed_at_utc=accessed_at,
                warnings=warnings + ["No readable article text extracted (page may be empty or client-rendered JavaScript only)."],
                error_message="Extracted text was empty; JavaScript-rendered SPA content is not executed for security.",
                metadata={"content_type": mime},
            )

        wrapped = wrap_untrusted_content(
            source_url=final_url,
            domain=final_domain,
            source_type=source_type,
            raw_text=extracted,
            accessed_at_utc=accessed_at,
        )
        sanitized = wrapped.sanitized_text
        truncated = False
        if len(sanitized) > char_cap:
            sanitized = sanitized[:char_cap].rsplit(" ", 1)[0].rstrip() + "\n\n[Truncated at extraction quota]"
            truncated = True
            warnings.append(f"Extracted text truncated to {char_cap:,} character resource limit.")

        excerpt = sanitized[:320].replace("\n", " ").strip()
        if len(sanitized) > 320:
            excerpt += "..."

        return WebReadResult(
            source_url=clean_url,
            final_url=final_url,
            canonical_url=canonical_url,
            domain=final_domain,
            source_type=source_type,
            title=title or final_domain,
            publication_date=pub_date,
            author=author,
            site_name=site_name,
            content_text=sanitized,
            headings=headings,
            excerpt=excerpt,
            content_length_chars=len(sanitized),
            truncated=truncated,
            status="ACCESSIBLE",
            retrieval_method=retrieval_method,
            http_status_code=fetch_res.status_code,
            accessed_at_utc=accessed_at,
            warnings=warnings + wrapped.injection_warnings,
            error_message=None,
            untrusted_content_wrapped=wrapped.wrapped_xml,
            injection_warnings=wrapped.injection_warnings,
            metadata={
                "content_type": mime,
                "redirect_history": fetch_res.redirect_history,
                "raw_bytes_fetched": len(fetch_res.raw_bytes),
                "duration_ms": round(fetch_res.duration_ms, 2),
                "description": parser.meta.get("description") or parser.meta.get("og:description") if mime in ("text/html", "application/xhtml+xml") else None,
            },
        )
