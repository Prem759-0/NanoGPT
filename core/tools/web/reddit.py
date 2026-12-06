"""
Moon AI — Sovereign Reddit Public Thread & Discussion Reader
Phase 2.9.2: Parses accessible public Reddit JSON threads cleanly without
executing JavaScript, respects 401/403/429 access limits without bypass,
sanitizes indirect prompt injections, and marks comments strictly as
`community_discussion` (not verified primary fact).
"""
from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .client import DEFAULT_ALLOWED_CONTENT_TYPES, FetchStatus, SafeHTTPClient
from .prompt_guard import sanitize_untrusted_text, wrap_untrusted_content
from .ssrf_guard import SSRFSecurityError, validate_url


ALLOWED_REDDIT_HOSTS = {
    "reddit.com",
    "www.reddit.com",
    "old.reddit.com",
    "new.reddit.com",
    "m.reddit.com",
}

_REDDIT_UA = "MoonAI-WebResearch/2.9.2 (https://github.com/Prem759-0/NanoGPT; public-thread-reader)"


@dataclass(frozen=True)
class RedditComment:
    """Single top-level or highlighted Reddit comment tagged as community discussion."""
    author: str
    score: int
    body: str
    created_utc: Optional[str] = None
    source_type: str = "community_discussion"


@dataclass
class RedditReadResult:
    """Structured result for public Reddit thread or subreddit listing retrieval."""
    source_url: str
    canonical_url: str
    subreddit: Optional[str]
    title: str
    op_author: Optional[str]
    score: Optional[int]
    selftext: str
    comments: List[RedditComment]
    created_utc: Optional[str]
    status: str
    retrieval_method: str
    accessed_at_utc: str
    source_type: str = "reddit_thread"
    warnings: List[str] = field(default_factory=list)
    injection_warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    untrusted_content_wrapped: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_accessible(self) -> bool:
        return self.status == "ACCESSIBLE" and (bool(self.title.strip()) or bool(self.selftext.strip()) or len(self.comments) > 0)


def normalize_reddit_json_url(raw_url: str) -> tuple[str, str, Optional[str]]:
    """Validates a Reddit URL and derives its `.json` endpoint URL."""
    raw = str(raw_url or "").strip()
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Reddit URL must use http or https.")
    if parsed.username or parsed.password:
        raise ValueError("Embedded URL credentials are prohibited.")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_REDDIT_HOSTS:
        raise ValueError(f"Host '{host}' is not an allowed Reddit domain.")

    path = re.sub(r"/+$", "", parsed.path or "")
    sub_match = re.match(r"^/r/([A-Za-z0-9_]+)", path)
    subreddit = sub_match.group(1) if sub_match else None

    canonical = f"https://www.reddit.com{path}" if path else "https://www.reddit.com/"
    json_path = path if path.endswith(".json") else (f"{path}.json" if path else "/.json")
    qs_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    qs_dict = dict(qs_pairs)
    qs_dict.setdefault("raw_json", "1")
    json_url = urllib.parse.urlunsplit(("https", "www.reddit.com", json_path, urllib.parse.urlencode(qs_dict), ""))
    return canonical, json_url, subreddit


class RedditReader:
    """SSRF-safe public Reddit `.json` parser labeling user posts strictly as community opinion."""

    def __init__(self, client: Optional[SafeHTTPClient] = None, max_comments: int = 8) -> None:
        self.client = client or SafeHTTPClient(
            connect_timeout=5.0,
            read_timeout=10.0,
            max_response_size=2 * 1024 * 1024,
            max_redirects=3,
            allowed_content_types=DEFAULT_ALLOWED_CONTENT_TYPES,
        )
        self.max_comments = int(max_comments)

    def read_url(self, url: str) -> RedditReadResult:
        accessed_at = datetime.now(timezone.utc).isoformat()
        clean_url = str(url or "").strip()

        try:
            canonical, json_url, subreddit = normalize_reddit_json_url(clean_url)
            validate_url(json_url, socket_resolver=self.client.socket_resolver)
        except (ValueError, SSRFSecurityError) as exc:
            return RedditReadResult(
                source_url=clean_url,
                canonical_url=clean_url,
                subreddit=None,
                title="",
                op_author=None,
                score=None,
                selftext="",
                comments=[],
                created_utc=None,
                status="BLOCKED_SSRF" if isinstance(exc, SSRFSecurityError) else "INVALID_REDDIT_URL",
                retrieval_method="reddit_url_validator",
                accessed_at_utc=accessed_at,
                error_message=str(exc),
                metadata={"community_opinion_only": True},
            )

        res = self.client.get(
            json_url,
            custom_headers={
                "User-Agent": _REDDIT_UA,
                "Accept": "application/json",
            },
        )
        if not res.is_success:
            return RedditReadResult(
                source_url=clean_url,
                canonical_url=canonical,
                subreddit=subreddit,
                title="",
                op_author=None,
                score=None,
                selftext="",
                comments=[],
                created_utc=None,
                status=res.status.value,
                retrieval_method="safe_http_reddit_json",
                accessed_at_utc=accessed_at,
                warnings=["Reddit endpoint restricted, rate-limited, or private; Moon never bypasses access controls."],
                error_message=res.error_message or f"Reddit returned {res.status.value}.",
                metadata={"http_status_code": res.status_code, "community_opinion_only": True},
            )

        try:
            payload = json.loads(res.content_text)
        except Exception as exc:
            return RedditReadResult(
                source_url=clean_url,
                canonical_url=canonical,
                subreddit=subreddit,
                title="",
                op_author=None,
                score=None,
                selftext="",
                comments=[],
                created_utc=None,
                status="PARSE_ERROR",
                retrieval_method="safe_http_reddit_json",
                accessed_at_utc=accessed_at,
                error_message=f"Reddit returned non-JSON payload: {exc}",
                metadata={"community_opinion_only": True},
            )

        # Case 1: Thread JSON list [post_listing, comments_listing]
        title = ""
        op_author: Optional[str] = None
        score: Optional[int] = None
        selftext = ""
        created_iso: Optional[str] = None
        comments: List[RedditComment] = []

        if isinstance(payload, list) and payload:
            post_children = (((payload[0] or {}).get("data") or {}).get("children") or [])
            if post_children:
                post_data = (post_children[0] or {}).get("data") or {}
                if post_data.get("over_18"):
                    return RedditReadResult(
                        source_url=clean_url,
                        canonical_url=canonical,
                        subreddit=post_data.get("subreddit") or subreddit,
                        title="",
                        op_author=None,
                        score=None,
                        selftext="",
                        comments=[],
                        created_utc=None,
                        status="ACCESS_DENIED",
                        retrieval_method="safe_http_reddit_json",
                        accessed_at_utc=accessed_at,
                        error_message="Age-restricted / gated Reddit content is not fetched without user bypass.",
                        metadata={"community_opinion_only": True},
                    )
                title = str(post_data.get("title") or "").strip()
                op_author = str(post_data.get("author") or "").strip() or None
                score = int(post_data.get("score") or 0)
                selftext = str(post_data.get("selftext") or "").strip()
                subreddit = post_data.get("subreddit") or subreddit
                raw_ts = post_data.get("created_utc")
                if isinstance(raw_ts, (int, float)):
                    created_iso = datetime.fromtimestamp(float(raw_ts), tz=timezone.utc).strftime("%Y-%m-%d")

            if len(payload) > 1 and isinstance(payload[1], dict):
                cmt_children = ((payload[1].get("data") or {}).get("children") or [])
                for child in cmt_children:
                    if len(comments) >= self.max_comments:
                        break
                    if not isinstance(child, dict) or child.get("kind") != "t1":
                        continue
                    cdata = child.get("data") or {}
                    raw_body = str(cdata.get("body") or "").strip()
                    if not raw_body or raw_body in ("[deleted]", "[removed]"):
                        continue
                    clean_body, _, _ = sanitize_untrusted_text(raw_body)
                    c_ts = cdata.get("created_utc")
                    c_iso = (
                        datetime.fromtimestamp(float(c_ts), tz=timezone.utc).strftime("%Y-%m-%d")
                        if isinstance(c_ts, (int, float))
                        else None
                    )
                    comments.append(RedditComment(
                        author=str(cdata.get("author") or "anonymous"),
                        score=int(cdata.get("score") or 0),
                        body=clean_body[:1000],
                        created_utc=c_iso,
                    ))
        elif isinstance(payload, dict) and isinstance(payload.get("data"), dict):
            # Subreddit / search listing
            children = payload["data"].get("children") or []
            listing_lines: List[str] = []
            for child in children[: self.max_comments]:
                pdata = (child or {}).get("data") or {}
                t_line = str(pdata.get("title") or "").strip()
                if not t_line:
                    continue
                listing_lines.append(f"- {t_line} (score={pdata.get('score', 0)}, comments={pdata.get('num_comments', 0)})")
            title = f"Reddit Listing — r/{subreddit}" if subreddit else "Reddit Public Listing"
            selftext = "\n".join(listing_lines)

        combined_raw = "\n\n".join(
            [p for p in [title, selftext, "\n".join(f"[{c.author} | score={c.score}]: {c.body}" for c in comments)] if p]
        )
        if not combined_raw.strip():
            return RedditReadResult(
                source_url=clean_url,
                canonical_url=canonical,
                subreddit=subreddit,
                title=title,
                op_author=op_author,
                score=score,
                selftext="",
                comments=[],
                created_utc=created_iso,
                status="EXTRACTION_EMPTY",
                retrieval_method="safe_http_reddit_json",
                accessed_at_utc=accessed_at,
                error_message="Reddit JSON contained no readable public thread text.",
                metadata={"community_opinion_only": True},
            )

        wrapped = wrap_untrusted_content(
            source_url=canonical,
            domain="www.reddit.com",
            source_type="community_discussion",
            raw_text=combined_raw,
            accessed_at_utc=accessed_at,
        )
        clean_title, _, _ = sanitize_untrusted_text(title)
        clean_selftext, _, _ = sanitize_untrusted_text(selftext)

        return RedditReadResult(
            source_url=clean_url,
            canonical_url=canonical,
            subreddit=subreddit,
            title=clean_title,
            op_author=op_author,
            score=score,
            selftext=clean_selftext[:8000],
            comments=comments,
            created_utc=created_iso,
            status="ACCESSIBLE",
            retrieval_method="safe_http_reddit_json",
            accessed_at_utc=accessed_at,
            warnings=["Community discussion (Reddit): user posts and comments reflect unverified opinions, not primary factual confirmation."] + wrapped.injection_warnings,
            injection_warnings=wrapped.injection_warnings,
            untrusted_content_wrapped=wrapped.wrapped_xml,
            metadata={"community_opinion_only": True, "comment_count": len(comments)},
        )


def answer_from_reddit_result(res: RedditReadResult, *, question: Optional[str] = None) -> str:
    """Formats a Reddit thread response explicitly marked as unverified community discussion."""
    if not res.is_accessible:
        return (
            f"### Reddit Thread Unavailable ({res.status})\n\n"
            f"- **Source URL**: {res.canonical_url or res.source_url}\n"
            f"- **Retrieval Status**: `{res.status}`\n"
            f"- **Reason**: {res.error_message or 'Public Reddit thread could not be retrieved.'}\n\n"
            "Moon AI respects Reddit access limits/blocks and never fabricates forum discussions."
        )

    lines = [
        f"### Community Discussion (Reddit) — {res.title}",
        "",
        f"- **Source URL**: [{res.title}]({res.canonical_url})",
        f"- **Source Label**: `community_discussion` (User opinions; NOT verified primary reporting)",
        f"- **Subreddit**: r/{res.subreddit or 'unknown'} | **Score**: {res.score if res.score is not None else 'N/A'}"
        + (f" | **Posted**: {res.created_utc}" if res.created_utc else ""),
    ]
    if res.injection_warnings:
        lines.append(f"- **Security Notices**: {'; '.join(res.injection_warnings)}")
    if res.selftext:
        lines.extend(["", "#### Post Summary (Untrusted User Post)", res.selftext[:1400]])
    if res.comments:
        q_words = set(re.findall(r"[a-zA-Z0-9]{3,}", (question or "").lower()))
        chosen = res.comments
        if q_words:
            ranked_cmts = sorted(
                res.comments,
                key=lambda c: (-sum(1 for w in q_words if w in c.body.lower()), -c.score),
            )
            chosen = ranked_cmts[:5]
        lines.extend(["", "#### Top Community Comments (Unverified Opinions)"])
        for c in chosen[:5]:
            lines.append(f"- **u/{c.author}** (score {c.score}): {c.body[:320]}")
    return "\n".join(lines)
