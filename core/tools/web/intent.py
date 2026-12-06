"""
Moon AI — Automatic Web Intent & Research Routing Policy
Phase 2.9.2: Context-Aware Deterministic Query Classifier.

Routes every ordinary chat message automatically without requiring a separate
"Moon Web" mode, URL modal, or /web command:
  - Direct URLs (Website / YouTube / Reddit) -> direct safe readers
  - Conversation research follow-ups -> contextual research follow-up
  - Current-event, freshness, version, comparison, or explicit search queries
    -> automatic web search / multi-source research
  - Greetings, identity, math, code, creative writing, games, established concepts
    -> normal local sovereign chat (never triggers unnecessary searches)
"""
from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .youtube import ALLOWED_YOUTUBE_HOSTS


@dataclass(frozen=True)
class WebRoutingDecision:
    """Structured decision returned by Moon's automatic chat router."""
    route: str  # 'url_read' | 'youtube_read' | 'reddit_read' | 'web_search' | 'web_research' | 'web_followup' | 'normal_chat'
    needs_live_web: bool
    mode: str = "none"  # 'news' | 'tech_version' | 'product_comparison' | 'research_deep' | 'general_search' | 'url' | 'youtube' | 'reddit' | 'none'
    freshness: Optional[str] = None  # 'day' | 'week' | 'month' | 'year' | None
    region_hint: Optional[str] = None  # e.g. 'IN' for India-focused queries
    target_url: Optional[str] = None
    question: Optional[str] = None
    confidence: float = 0.0
    reason: str = ""
    signals: List[str] = field(default_factory=list)


_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.I)

_GREETING_PATTERNS = (
    re.compile(r"^(?:hi|hello|hey|hola|sup|yo|hiya|greetings|namaste)(?:[\s!,.?]*)$", re.I),
    re.compile(r"^(?:good\s+(?:morning|afternoon|evening|night|day))(?:[\s!,.?]*)$", re.I),
    re.compile(r"^(?:how\s+are\s+you|how\'?s\s+it\s+going|what\'?s\s+up)(?:[\s!,.?]*)$", re.I),
    re.compile(r"^(?:thanks|thank\s+you|ok|okay|cool|nice|bye|goodbye)(?:[\s!,.?]*)$", re.I),
)

_CREATOR_PATTERNS = (
    re.compile(r"\bwho\s+(?:made|created|developed|built|programmed|invented|designed|trained)\s+(?:you|this|nanogpt|moon)\b", re.I),
    re.compile(r"\bwho(?:\s+is|\'s)\s+(?:your|the)\s+(?:creator|developer|maker|author|founder|owner)\b", re.I),
    re.compile(r"\b(?:tell\s+me\s+about|who\s+is)\s+prem\s+gaikwad\b", re.I),
)

_ARITHMETIC_RE = re.compile(r"^(?:calculate|compute|eval|what\s+is)?\s*[\d\s+\-*/().%^]+\??$", re.I)

_LOCAL_COMMAND_PREFIXES = (
    "/imagine", "/image", "/video", "/code", "/doc", "/pdf", "/docx", "/xlsx", "/pptx", "/slide", "/remember",
)

_EXPLICIT_SEARCH_PATTERNS = (
    re.compile(r"^(?:please\s+)?(?:search|browse|google|look\s+up|find\s+(?:on\s+the\s+web|online|sources\s+(?:for|on)|recent|latest))\b", re.I),
    re.compile(r"\b(?:search\s+the\s+web|check\s+online|verify\s+online|search\s+online|browse\s+for)\b", re.I),
    re.compile(r"^(?:please\s+)?research\b", re.I),
    re.compile(r"\bresearch\s+(?:this|that|.+?)\s+in\s+depth\b", re.I),
)

_DEEP_RESEARCH_PATTERNS = (
    re.compile(r"\bresearch\s+(?:.+?\s+)?in\s+depth\b", re.I),
    re.compile(r"^(?:please\s+)?research\b", re.I),
    re.compile(r"\bcompare\s+(?:the\s+)?(?:latest|recent|new|top|current)\b", re.I),
    re.compile(r"\bcompare\s+recent\s+announcements\b", re.I),
    re.compile(r"\bmulti-?source\b|\bcross-?check\b|\bcompare\s+coverage\b", re.I),
)

_NEWS_PATTERNS = (
    re.compile(r"\b(?:top|latest|breaking|recent|major|today\'?s)\s+(?:news|headlines|stories)\b", re.I),
    re.compile(r"\bnews\s+(?:stories|headlines|updates|in\s+india|around\s+the\s+world|today)\b", re.I),
    re.compile(r"\bwhat\s+happened\s+(?:in\s+.+?\s+)?today\b|\bcurrent\s+events\b|\bworld\s+news\b", re.I),
)

_VERSION_PATTERNS = (
    re.compile(r"\b(?:latest|current|newest|recent)\s+(?:[a-z0-9.+-]+\s+){0,3}(?:version|release|lts)\b", re.I),
    re.compile(r"\bwhat\s+(?:is\s+)?(?:the\s+)?(?:latest|current|newest)\b.+\b(?:version|release)\b", re.I),
    re.compile(r"\bwhat\s+(?:version|release)\s+of\b.+\b(?:is\s+latest|is\s+out|is\s+current)\b", re.I),
    re.compile(r"\b(?:latest|current)\s+(?:react|next\.?js|python|node\.?js|typescript|vite|fastapi|pytorch|django|tailwind|vue|angular|rust|go)\b", re.I),
)

_TEMPORAL_FRESHNESS_PATTERNS = (
    re.compile(r"\b(?:today|tonight|yesterday|this\s+week|this\s+month|right\s+now|currently)\b", re.I),
    re.compile(r"\b(?:latest|newest|most\s+recent|breaking|up-to-date|ongoing)\b", re.I),
    re.compile(r"\b(?:recent\s+(?:developments|news|announcements|updates|research|papers|studies|match|game|tournament|election|policy|scheme|schemes|releases?))\b", re.I),
    re.compile(r"\b(?:who\s+won|current\s+(?:price|president|prime\s+minister|chief\s+minister|repo\s+rate|rate|status|standings|leader|ceo|coach|government\s+schemes?))\b", re.I),
    re.compile(r"\b(?:new\s+technology\s+announcements?|technology\s+announcements?|product\s+comparisons?|announcements?\s+from)\b", re.I),
    re.compile(r"\b(?:2025|2026|2027)\b"),
)

_CREATIVE_OR_CODING_LOCAL_RE = re.compile(
    r"^(?:write|compose|draft|create|build|implement|refactor|debug)\s+"
    r"(?:a\s+|an\s+|me\s+a\s+)?"
    r"(?:poem|story|haiku|essay|song|lyrics|joke|script|function|class|algorithm|palindrome|snake\s+game|chess|game|html|css|python|sql\s+query)\b",
    re.I,
)

_STATIC_EXPLANATION_RE = re.compile(
    r"^(?:explain|what\s+(?:is|are)|define|how\s+does|describe|teach\s+me)\s+(?!.*\b(?:today|latest|current|recent|newest|2025|2026|news|version|release|price|won|update|scheme)\b)",
    re.I,
)

_INDIA_HINT_RE = re.compile(
    r"\b(?:india|indian|new\s+delhi|mumbai|bengaluru|bangalore|rbi|sebi|isro|lok\s+sabha|parliament|rupee|nifty|sensex|upi)\b",
    re.I,
)

_FOLLOWUP_PATTERNS = (
    re.compile(r"\b(?:compare\s+(?:the\s+|those\s+)?sources|cross-?check\s+sources)\b", re.I),
    re.compile(r"\b(?:explain|summarize|read|open|details\s+(?:on|about))\s+(?:the\s+)?(?:first|second|third|fourth|1st|2nd|3rd|4th|\d+(?:st|nd|rd|th))\s+(?:story|article|source|link|result|item|report|one)\b", re.I),
    re.compile(r"\bwhich\s+(?:company|source|outlet|organization|report)\s+(?:announced|reported|said|published|had)\b", re.I),
    re.compile(r"\bgive\s+me\s+the\s+original\s+(?:announcement|article|link|source|report|post|paper)\b", re.I),
    re.compile(r"\b(?:what|when)\s+was\s+(?:it|that)\s+published\b|\bpublication\s+date\b", re.I),
    re.compile(r"\b(?:the|this|that)\s+(?:video|transcript|article|page|website|url|link|thread|post|research|report|sources?)\b", re.I),
)


def _is_reddit_host(host: str) -> bool:
    h = (host or "").lower()
    return h in {"reddit.com", "www.reddit.com", "old.reddit.com", "new.reddit.com", "m.reddit.com"}


def _history_has_research_context(history: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Inspects recent assistant history cleanly to recover URL or research session metadata."""
    for prev in reversed(list(history)[-10:]):
        if prev.get("role") != "assistant":
            continue
        meta = prev.get("meta")
        if not isinstance(meta, dict):
            continue
        if meta.get("feature") == "web_research" and isinstance(meta.get("research_context"), dict):
            return {"kind": "research", "meta": meta}
        if meta.get("feature") == "web_retrieval" and meta.get("source_url"):
            return {"kind": "url", "meta": meta}
    return None


def classify_web_intent(
    message: str,
    history: Optional[Sequence[Dict[str, Any]]] = None,
) -> WebRoutingDecision:
    """
    Deterministically classifies whether a chat message needs:
      1. Direct URL/YouTube/Reddit inspection,
      2. Contextual follow-up over prior retrieved sources in this session,
      3. Live web search / multi-source research, or
      4. Normal sovereign chat (zero web calls).
    """
    raw = (message or "").strip()
    clean = re.sub(r"^\[Grok[^\]]*\]:\s*", "", raw, flags=re.I).strip()
    if not clean:
        return WebRoutingDecision(route="normal_chat", needs_live_web=False, reason="empty_message")

    low = clean.lower()

    # 1. Explicit local tools / generative studio commands never divert to web search
    for prefix in _LOCAL_COMMAND_PREFIXES:
        if low.startswith(prefix):
            return WebRoutingDecision(
                route="normal_chat",
                needs_live_web=False,
                reason=f"explicit_local_command:{prefix}",
            )

    # Legacy manual web commands still route seamlessly into the real engines
    legacy_cmd_match = re.match(r"^/(web|read|youtube)\s*(.*)$", clean, re.I | re.S)
    if legacy_cmd_match:
        cmd_name = legacy_cmd_match.group(1).lower()
        remainder = legacy_cmd_match.group(2).strip()
        url_m = _URL_RE.search(remainder)
        if url_m:
            raw_url = url_m.group(0).rstrip(".,;!?)")
            q_part = (remainder[:url_m.start()] + " " + remainder[url_m.end():]).strip() or None
            host = (urllib.parse.urlsplit(raw_url).hostname or "").lower()
            if cmd_name == "youtube" or host in ALLOWED_YOUTUBE_HOSTS:
                return WebRoutingDecision(
                    route="youtube_read", needs_live_web=True, mode="youtube",
                    target_url=raw_url, question=q_part, confidence=1.0,
                    reason="explicit_youtube_url_or_command", signals=["url", "youtube"],
                )
            if _is_reddit_host(host):
                return WebRoutingDecision(
                    route="reddit_read", needs_live_web=True, mode="reddit",
                    target_url=raw_url, question=q_part, confidence=1.0,
                    reason="explicit_reddit_url", signals=["url", "reddit"],
                )
            return WebRoutingDecision(
                route="url_read", needs_live_web=True, mode="url",
                target_url=raw_url, question=q_part, confidence=1.0,
                reason="explicit_url_command", signals=["url"],
            )
        if remainder:
            # e.g. `/web latest AI news` -> treat cleanly as general search rather than failing on URL!
            clean = remainder
            low = clean.lower()

    # 2. Pasted direct URL inside ordinary chat composer (no button/modal needed)
    url_m = _URL_RE.search(clean)
    if url_m:
        raw_url = url_m.group(0).rstrip(".,;!?)")
        q_part = (clean[:url_m.start()] + " " + clean[url_m.end():]).strip() or None
        host = (urllib.parse.urlsplit(raw_url).hostname or "").lower()
        if host in ALLOWED_YOUTUBE_HOSTS:
            return WebRoutingDecision(
                route="youtube_read",
                needs_live_web=True,
                mode="youtube",
                target_url=raw_url,
                question=q_part,
                confidence=1.0,
                reason="youtube_url_detected",
                signals=["url", "youtube"],
            )
        if _is_reddit_host(host):
            return WebRoutingDecision(
                route="reddit_read",
                needs_live_web=True,
                mode="reddit",
                target_url=raw_url,
                question=q_part,
                confidence=1.0,
                reason="reddit_url_detected",
                signals=["url", "reddit"],
            )
        return WebRoutingDecision(
            route="url_read",
            needs_live_web=True,
            mode="url",
            target_url=raw_url,
            question=q_part,
            confidence=1.0,
            reason="http_url_detected",
            signals=["url"],
        )

    # 3. Conversational non-web baseline checks (greetings, creator, pure math)
    if any(p.search(clean) for p in _GREETING_PATTERNS):
        return WebRoutingDecision(route="normal_chat", needs_live_web=False, reason="greeting")
    if any(p.search(clean) for p in _CREATOR_PATTERNS):
        return WebRoutingDecision(route="normal_chat", needs_live_web=False, reason="creator_identity")
    if _ARITHMETIC_RE.match(clean):
        return WebRoutingDecision(route="normal_chat", needs_live_web=False, reason="arithmetic")

    # 4. Follow-up questions referencing earlier research or URL in THIS session
    prior_ctx = _history_has_research_context(history or [])
    if prior_ctx is not None:
        has_followup_cue = any(p.search(clean) for p in _FOLLOWUP_PATTERNS)
        # Also allow short follow-ups cleanly if NOT switching into an unrelated greeting/command/new search
        is_explicit_new_search = any(p.search(clean) for p in _EXPLICIT_SEARCH_PATTERNS) or any(p.search(clean) for p in _NEWS_PATTERNS)
        if has_followup_cue and not is_explicit_new_search:
            if prior_ctx["kind"] == "url":
                meta = prior_ctx["meta"]
                is_yt = meta.get("source_type") == "youtube_video"
                is_rd = meta.get("source_type") == "reddit_thread"
                return WebRoutingDecision(
                    route="youtube_read" if is_yt else ("reddit_read" if is_rd else "url_read"),
                    needs_live_web=True,
                    mode="youtube" if is_yt else ("reddit" if is_rd else "url"),
                    target_url=meta.get("source_url"),
                    question=clean,
                    confidence=0.92,
                    reason="session_url_followup",
                    signals=["followup", "session_context"],
                )
            return WebRoutingDecision(
                route="web_followup",
                needs_live_web=True,
                mode="followup",
                question=clean,
                confidence=0.92,
                reason="session_research_followup",
                signals=["followup", "session_research_context"],
            )

    # 5. Pure coding/creative generation without freshness/external triggers stays local
    explicit_search = any(p.search(clean) for p in _EXPLICIT_SEARCH_PATTERNS)
    if not explicit_search and _CREATIVE_OR_CODING_LOCAL_RE.match(clean):
        if not any(p.search(clean) for p in _TEMPORAL_FRESHNESS_PATTERNS):
            return WebRoutingDecision(route="normal_chat", needs_live_web=False, reason="creative_or_local_code")

    # 6. Static conceptual explanations ("Explain photosynthesis", "Explain quantum computing in detail")
    if not explicit_search and _STATIC_EXPLANATION_RE.match(clean):
        # Double-check against company/current-event/version patterns just in case
        if not any(p.search(clean) for p in _TEMPORAL_FRESHNESS_PATTERNS + _VERSION_PATTERNS + _NEWS_PATTERNS):
            return WebRoutingDecision(route="normal_chat", needs_live_web=False, reason="established_concept")

    # 7. Multi-signal freshness / research / search scoring
    signals: List[str] = []
    score = 0.0
    mode = "general_search"
    freshness: Optional[str] = None
    region_hint = "IN" if _INDIA_HINT_RE.search(clean) else None
    if region_hint:
        signals.append("region:IN")

    if explicit_search:
        score += 1.0
        signals.append("explicit_search")

    if any(p.search(clean) for p in _DEEP_RESEARCH_PATTERNS):
        score += 0.9
        mode = "product_comparison" if "compare" in low else "research_deep"
        signals.append("deep_research_or_compare")

    if any(p.search(clean) for p in _NEWS_PATTERNS):
        score += 1.0
        mode = "news"
        freshness = "day"
        signals.append("news_query")

    if any(p.search(clean) for p in _VERSION_PATTERNS):
        score += 0.9
        if mode == "general_search":
            mode = "tech_version"
        freshness = freshness or "month"
        signals.append("software_version_query")

    for pat in _TEMPORAL_FRESHNESS_PATTERNS:
        if pat.search(clean):
            score += 0.55
            signals.append("temporal_freshness")
            if freshness is None:
                if re.search(r"\b(?:today|tonight|yesterday|breaking)\b", clean, re.I):
                    freshness = "day"
                elif re.search(r"\b(?:this\s+week|latest|recent|recently|new)\b", clean, re.I):
                    freshness = "week"
                else:
                    freshness = "month"
            if score >= 1.1:
                break

    # Extra semantic live-information phrases (e.g., "current company information", "recent scientific research")
    if re.search(r"\b(?:current|latest|recent)\s+(?:government|company|market|economic|scientific|tech|technology|product|sports|ai)\b", clean, re.I):
        score += 0.4
        signals.append("live_domain_topic")

    if score >= 0.85 or (explicit_search and len(clean.split()) >= 2):
        route = "web_research" if (
            mode in ("news", "product_comparison", "research_deep")
            or "deep_research_or_compare" in signals
        ) else "web_search"
        return WebRoutingDecision(
            route=route,
            needs_live_web=True,
            mode=mode,
            freshness=freshness,
            region_hint=region_hint,
            question=clean,
            confidence=min(1.0, round(score, 2)),
            reason="+".join(signals) or "freshness_trigger",
            signals=signals,
        )

    return WebRoutingDecision(
        route="normal_chat",
        needs_live_web=False,
        confidence=0.0,
        reason="no_live_web_signal",
        signals=signals,
    )
