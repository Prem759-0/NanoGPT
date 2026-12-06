"""
Moon AI — Multi-Source Web Research Orchestrator & Evidence Synthesizer
Phase 2.9.2 Module 3: Real Staged Research Pipeline & Grounded Comparison.

Architecture Guarantees:
  - Model-independent deterministic evidence extraction and synthesis
    (strictly decoupled from trained LLM weights; AUTHORIZED_BY_PREM remains False).
  - Real staged progress callbacks only; never emits fake steps.
  - Strict separation between fully fetched articles (`read_depth='full_article'`)
    and search-result snippets (`read_depth='snippet_only'`).
  - Zero fabricated URLs, quotes, dates, or citations.
"""
from __future__ import annotations

import concurrent.futures
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .extractor import WebPageReader
from .intent import WebRoutingDecision
from .prompt_guard import sanitize_untrusted_text
from .query_planner import ResearchPlan, plan_research
from .ranking import extract_query_terms, rank_and_deduplicate_results
from .reddit import ALLOWED_REDDIT_HOSTS, RedditReader
from .search import UnifiedSearchResult, WebSearchEngine
from .search_providers.base import SearchResult
from .source_registry import classify_source_domain
from .youtube import ALLOWED_YOUTUBE_HOSTS, YouTubeReader


ProgressCallback = Optional[Callable[[Dict[str, Any]], None]]
CancelCheck = Optional[Callable[[], bool]]

_TOTAL_RESEARCH_BUDGET_SEC = 24.0
_MAX_TOTAL_EVIDENCE_CHARS = 36000


@dataclass
class ResearchSourceEvidence:
    """Single source evaluated during multi-source research with transparent provenance."""
    index: int
    title: str
    url: str
    domain: str
    publisher: str
    source_type: str
    provider: str
    publication_date: Optional[str]
    accessed_at_utc: str
    read_depth: str  # 'full_article' | 'official_registry' | 'transcript_only' | 'community_discussion' | 'snippet_only'
    full_article_read: bool
    excerpt: str
    extracted_text: str
    key_facts: List[str] = field(default_factory=list)
    topic_group: str = "general"
    warnings: List[str] = field(default_factory=list)
    is_stale: bool = False
    date_missing: bool = True

    def to_card_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "title": self.title,
            "url": self.url,
            "domain": self.domain,
            "publisher": self.publisher,
            "source_type": self.source_type,
            "provider": self.provider,
            "publication_date": self.publication_date,
            "accessed_at_utc": self.accessed_at_utc,
            "read_depth": self.read_depth,
            "full_article_read": self.full_article_read,
            "excerpt": self.excerpt[:280],
            "topic_group": self.topic_group,
            "warnings": self.warnings,
            "is_stale": self.is_stale,
            "date_missing": self.date_missing,
        }

    def to_session_context_item(self) -> Dict[str, Any]:
        """Compact per-session context stored in DB for accurate multi-turn follow-ups."""
        return {
            "index": self.index,
            "title": self.title,
            "url": self.url,
            "domain": self.domain,
            "publisher": self.publisher,
            "source_type": self.source_type,
            "provider": self.provider,
            "publication_date": self.publication_date,
            "accessed_at_utc": self.accessed_at_utc,
            "read_depth": self.read_depth,
            "full_article_read": self.full_article_read,
            "excerpt": self.excerpt[:400],
            "extracted_text": self.extracted_text[:2800],
            "key_facts": self.key_facts[:5],
            "topic_group": self.topic_group,
            "warnings": self.warnings[:3],
        }


@dataclass
class ResearchReport:
    """Complete output from MultiSourceResearcher."""
    question: str
    status: str  # 'OK' | 'SEARCH_PROVIDER_NOT_CONFIGURED' | 'INSUFFICIENT_EVIDENCE' | 'CANCELLED'
    mode: str
    reply_markdown: str
    sources: List[ResearchSourceEvidence] = field(default_factory=list)
    providers_used: List[str] = field(default_factory=list)
    queries_run: List[str] = field(default_factory=list)
    agreements: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    full_web_search_configured: bool = False
    duration_ms: float = 0.0

    def verified_urls(self) -> List[str]:
        return [s.url for s in self.sources if s.url]

    def to_session_context(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "mode": self.mode,
            "providers_used": self.providers_used,
            "queries_run": self.queries_run,
            "agreements": self.agreements,
            "conflicts": self.conflicts,
            "limitations": self.limitations,
            "full_web_search_configured": self.full_web_search_configured,
            "sources": [s.to_session_context_item() for s in self.sources],
        }


def _infer_topic_group(result: SearchResult, text_sample: str = "") -> str:
    cat = str(result.metadata.get("topic_category") or "").lower()
    hay = f"{result.title} {result.snippet} {text_sample[:400]}".lower()
    if any(w in hay for w in ("rbi", "gdp", "market", "sensex", "nifty", "stock", "economy", "inflation", "tariff", "trade", "rupee", "company", "startup", "funding", "earnings", "bank")):
        return "business"
    if any(w in hay for w in ("ai ", "artificial intelligence", "openai", "anthropic", "google", "chip", "semiconductor", "software", "react", "python", "tech", "cyber", "cryptography", "space", "isro")):
        return "technology"
    if cat == "business":
        return "business"
    if cat == "technology" or cat == "science":
        return "technology"
    if cat == "world" or any(w in hay for w in ("united states", "europe", "ukraine", "china", "russia", "middle east", "un ", "international", "global")):
        return "world"
    if result.source_type == "indian_news" or cat == "national" or any(w in hay for w in ("india", "delhi", "mumbai", "parliament", "supreme court", "government", "minister", "railway")):
        return "national"
    return "general"


_BOILERPLATE_SENTENCE_RE = re.compile(
    r"(?:you don.?t have any active subscription|already a subscriber|manage your subscription|subscribe to continue|"
    r"sign in to read|create a free account|accept all cookies|updated:\s*[a-z]{3}\s+\d{1,2},\s*\d{4})",
    re.I,
)


def _extract_relevant_sentences(text: str, query_terms: Sequence[str], *, max_sentences: int = 3) -> List[str]:
    if not text:
        return []
    blocks = [b.strip() for b in re.split(r"\n{1,2}", text) if b.strip()]
    candidates: List[str] = []
    for blk in blocks:
        if blk.startswith("[Truncated") or blk.startswith("#"):
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", blk) if s.strip()]
        candidates.extend(sents if sents else [blk])

    q_set = set(query_terms)
    scored: List[Tuple[float, int, str]] = []
    for idx, sent in enumerate(candidates[:80]):
        if len(sent) < 28 or len(sent) > 380:
            continue
        if _BOILERPLATE_SENTENCE_RE.search(sent):
            continue
        low = sent.lower()
        hits = sum(1 for t in q_set if t in low)
        lead_bonus = max(0.0, 0.35 - idx * 0.03)
        score = hits * 1.8 + lead_bonus
        scored.append((score, idx, sent))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = sorted(scored[:max_sentences], key=lambda x: x[1])
    return [s for _, _, s in chosen]


def _analyze_cross_source_evidence(sources: Sequence[ResearchSourceEvidence]) -> Tuple[List[str], List[str], List[str]]:
    """Identifies corroborated topics across domains, diverging reports/numbers, and honest evidence gaps."""
    agreements: List[str] = []
    conflicts: List[str] = []
    limitations: List[str] = []

    if not sources:
        return agreements, conflicts, limitations

    # 1. Cross-source corroboration via significant shared terms across distinct domains
    term_sets: List[Tuple[ResearchSourceEvidence, set[str]]] = []
    for src in sources:
        basis = f"{src.title} {src.excerpt} {' '.join(src.key_facts)}"
        terms = set(extract_query_terms(basis))
        term_sets.append((src, terms))

    seen_pairs: set[Tuple[int, int]] = set()
    for i in range(len(term_sets)):
        src_a, terms_a = term_sets[i]
        for j in range(i + 1, len(term_sets)):
            src_b, terms_b = term_sets[j]
            if src_a.domain == src_b.domain:
                continue
            shared = sorted(terms_a & terms_b)
            if len(shared) >= 3 and (src_a.index, src_b.index) not in seen_pairs:
                seen_pairs.add((src_a.index, src_b.index))
                top_words = ", ".join(shared[:5])
                agreements.append(
                    f"Sources [{src_a.index}] ({src_a.publisher}) and [{src_b.index}] ({src_b.publisher}) "
                    f"cover overlapping reporting on: {top_words}."
                )
            # Check for differing standalone version strings or explicit contradictions if on same topic
            if len(shared) >= 3:
                ver_a = set(re.findall(r"\bv?\d+\.\d+(?:\.\d+)?\b", f"{src_a.title} {' '.join(src_a.key_facts)}"))
                ver_b = set(re.findall(r"\bv?\d+\.\d+(?:\.\d+)?\b", f"{src_b.title} {' '.join(src_b.key_facts)}"))
                if ver_a and ver_b and ver_a != ver_b:
                    conflicts.append(
                        f"Different version/numeric figures reported between [{src_a.index}] ({', '.join(sorted(ver_a)[:2])}) "
                        f"and [{src_b.index}] ({', '.join(sorted(ver_b)[:2])})."
                    )
            if len(agreements) >= 4:
                break
        if len(agreements) >= 4:
            break

    # 2. Detect coverage & provenance limitations
    snippet_only_count = sum(1 for s in sources if not s.full_article_read)
    undated_count = sum(1 for s in sources if s.date_missing)
    stale_count = sum(1 for s in sources if s.is_stale)
    community_count = sum(1 for s in sources if s.read_depth == "community_discussion")
    yt_count = sum(1 for s in sources if s.read_depth == "transcript_only")
    distinct_domains = len({s.domain for s in sources})

    if snippet_only_count:
        limitations.append(
            f"{snippet_only_count}/{len(sources)} source(s) only provided search/feed snippets because full page extraction was empty or restricted; those items are labeled accordingly."
        )
    if undated_count:
        limitations.append(f"{undated_count}/{len(sources)} source(s) did not expose a verified publication date.")
    if stale_count:
        limitations.append(f"{stale_count}/{len(sources)} source(s) appear older than the requested freshness window.")
    if community_count:
        limitations.append("Includes Reddit community discussion(s), labeled strictly as user opinions rather than verified facts.")
    if yt_count:
        limitations.append("YouTube citations rely strictly on text transcripts/captions; video frames were not watched.")
    if distinct_domains == 1 and len(sources) > 1:
        limitations.append("All retrieved items came from a single domain; multi-publisher corroboration is limited.")

    return agreements, conflicts, limitations


def _format_citation_tag(src: ResearchSourceEvidence) -> str:
    date_part = f", {src.publication_date}" if src.publication_date else ", date unknown"
    depth_note = "" if src.full_article_read else " · snippet only"
    return f"[[{src.index}] {src.publisher}{date_part}{depth_note}]({src.url})"


def _synthesize_report_markdown(
    *,
    plan: ResearchPlan,
    sources: List[ResearchSourceEvidence],
    agreements: List[str],
    conflicts: List[str],
    limitations: List[str],
    search_results: Sequence[UnifiedSearchResult],
) -> str:
    q = plan.original_question
    lines: List[str] = []

    if plan.mode == "news":
        heading = "### Latest News & Verified Coverage"
        if plan.region_hint == "IN":
            heading = "### India News Briefing — Grounded Multi-Source Summary"
        lines.append(heading)
        lines.append("")
        lines.append(
            "Summarized deterministically from live retrieved headlines and article extracts "
            "(all external text treated as untrusted evidence):"
        )
        lines.append("")

        group_labels = [
            ("national", "🇮🇳 National"),
            ("business", "💹 Business & Markets"),
            ("world", "🌏 World"),
            ("technology", "🔬 Technology & Science"),
            ("general", "📰 Other Reports"),
        ]
        for g_key, g_title in group_labels:
            grp_sources = [s for s in sources if s.topic_group == g_key]
            if not grp_sources:
                continue
            lines.append(f"#### {g_title}")
            for s in grp_sources[:4]:
                fact_text = s.key_facts[0] if s.key_facts else (s.excerpt or s.title)
                if fact_text.lower() == s.title.lower():
                    bullet_body = f"**{s.title}**"
                else:
                    bullet_body = f"**{s.title}**: {fact_text}"
                lines.append(f"- {bullet_body} — {_format_citation_tag(s)}")
            lines.append("")

    elif plan.mode == "tech_version":
        lines.append(f"### Latest Release & Version Evidence — {q}")
        lines.append("")
        reg_sources = [s for s in sources if s.source_type in ("tech_registry", "official_docs")]
        other_sources = [s for s in sources if s not in reg_sources]
        if reg_sources:
            lines.append("#### Official Registries & Release Notes")
            for s in reg_sources:
                detail = s.key_facts[0] if s.key_facts else (s.excerpt or s.title)
                lines.append(f"- **{s.title}**: {detail} — {_format_citation_tag(s)}")
            lines.append("")
        if other_sources:
            lines.append("#### Additional Context")
            for s in other_sources[:3]:
                detail = s.key_facts[0] if s.key_facts else (s.excerpt or s.title)
                lines.append(f"- **{s.title}**: {detail} — {_format_citation_tag(s)}")
            lines.append("")

    elif plan.mode == "product_comparison" and plan.comparison_entities:
        lines.append(f"### Multi-Source Comparison — {q}")
        lines.append("")
        used_ids: set[int] = set()
        for ent in plan.comparison_entities:
            ent_terms = set(extract_query_terms(ent))
            ent_sources = [
                s for s in sources
                if any(t in f"{s.title} {s.excerpt} {' '.join(s.key_facts)}".lower() for t in ent_terms)
            ]
            lines.append(f"#### {ent}")
            if not ent_sources:
                lines.append("- No directly matching retrieved evidence found for this entity in the active sources.")
            else:
                for s in ent_sources[:3]:
                    used_ids.add(s.index)
                    detail = s.key_facts[0] if s.key_facts else (s.excerpt or s.title)
                    lines.append(f"- **{s.title}**: {detail} — {_format_citation_tag(s)}")
            lines.append("")
        leftover = [s for s in sources if s.index not in used_ids]
        if leftover:
            lines.append("#### Additional Related Reports")
            for s in leftover[:3]:
                detail = s.key_facts[0] if s.key_facts else (s.excerpt or s.title)
                lines.append(f"- **{s.title}**: {detail} — {_format_citation_tag(s)}")
            lines.append("")

    else:
        lines.append(f"### Evidence-Grounded Research Summary — {q}")
        lines.append("")
        lines.append("#### Direct Findings from Retrieved Sources")
        for s in sources:
            fact_text = " ".join(s.key_facts[:2]) if s.key_facts else (s.excerpt or s.title)
            lines.append(f"- **{s.title}**: {fact_text} — {_format_citation_tag(s)}")
        lines.append("")

    if agreements or conflicts:
        lines.append("#### Cross-Source Comparison")
        for ag in agreements:
            lines.append(f"- **Corroboration**: {ag}")
        for cf in conflicts:
            lines.append(f"- **Conflict / Difference**: {cf}")
        lines.append("")

    all_warnings: List[str] = list(limitations)
    for sr in search_results:
        for w in sr.warnings:
            if w not in all_warnings:
                all_warnings.append(w)

    if all_warnings:
        lines.append("#### Evidence Scope & Limitations")
        for w in all_warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("#### Sources & Citations")
    for s in sources:
        pub_str = s.publication_date or "Publication date unavailable"
        depth_lbl = {
            "full_article": "Full article read",
            "official_registry": "Official registry/release feed",
            "transcript_only": "YouTube transcript only (frames not watched)",
            "community_discussion": "Community discussion (unverified)",
            "snippet_only": "Search/feed snippet only",
        }.get(s.read_depth, s.read_depth)
        lines.append(f"{s.index}. [{s.title}]({s.url}) — `{s.domain}` · {pub_str} · *{depth_lbl}*")

    return "\n".join(lines).strip()


class MultiSourceResearcher:
    """Orchestrates planned web search, parallel SSRF-safe extraction, comparison, and grounded synthesis."""

    def __init__(
        self,
        *,
        search_engine: Optional[WebSearchEngine] = None,
        web_reader: Optional[WebPageReader] = None,
        youtube_reader: Optional[YouTubeReader] = None,
        reddit_reader: Optional[RedditReader] = None,
        max_workers: int = 3,
        total_budget_sec: float = _TOTAL_RESEARCH_BUDGET_SEC,
    ) -> None:
        self.search_engine = search_engine or WebSearchEngine()
        self.web_reader = web_reader or WebPageReader()
        self.youtube_reader = youtube_reader or YouTubeReader()
        self.reddit_reader = reddit_reader or RedditReader()
        self.max_workers = int(max_workers)
        self.total_budget_sec = float(total_budget_sec)

    @staticmethod
    def _emit(cb: ProgressCallback, stage: str, label: str, detail: str = "", **extra: Any) -> None:
        if cb is None:
            return
        payload: Dict[str, Any] = {
            "type": "progress",
            "stage": stage,
            "label": label,
            "detail": detail,
            "ts": datetime.now(timezone.utc).isoformat(),
            **extra,
        }
        try:
            cb(payload)
        except Exception:
            pass

    def _fetch_single_result(self, result: SearchResult, query_terms: Sequence[str]) -> Tuple[str, bool, str, str, List[str], List[str], Optional[str]]:
        """Reads a search result URL through existing safe readers without weakening SSRF boundaries."""
        if result.source_type == "tech_registry":
            # Registry API payload already contains authoritative JSON version details
            return "official_registry", True, result.snippet, result.snippet, [result.snippet] if result.snippet else [], [], result.publication_date

        host = (urllib.parse.urlsplit(result.canonical_url).hostname or "").lower()
        if host in ALLOWED_YOUTUBE_HOSTS:
            yt = self.youtube_reader.read_video(result.canonical_url)
            if yt.is_accessible:
                facts = _extract_relevant_sentences(yt.transcript_text, query_terms, max_sentences=3)
                return (
                    "transcript_only",
                    True,
                    yt.transcript_text[:6000],
                    yt.transcript_text[:280].replace("\n", " "),
                    facts,
                    yt.warnings,
                    result.publication_date,
                )
            return "snippet_only", False, result.snippet, result.snippet, [], yt.warnings, result.publication_date

        if host in ALLOWED_REDDIT_HOSTS:
            rd = self.reddit_reader.read_url(result.canonical_url)
            if rd.is_accessible:
                body = "\n".join([rd.selftext] + [f"u/{c.author}: {c.body}" for c in rd.comments[:4]])
                facts = [f"Community comment (u/{c.author}): {c.body[:180]}" for c in rd.comments[:2]]
                return (
                    "community_discussion",
                    True,
                    body[:6000],
                    (rd.selftext or result.snippet)[:280],
                    facts,
                    rd.warnings,
                    rd.created_utc or result.publication_date,
                )
            return "snippet_only", False, result.snippet, result.snippet, [], rd.warnings, result.publication_date

        page = self.web_reader.read_url(result.canonical_url, max_chars=9000)
        if page.is_accessible and page.content_length_chars >= 60:
            facts = _extract_relevant_sentences(page.content_text, query_terms, max_sentences=3)
            return (
                "full_article",
                True,
                page.content_text[:6000],
                page.excerpt or result.snippet,
                facts,
                page.warnings,
                page.publication_date or result.publication_date,
            )

        warns = list(page.warnings) if page.warnings else []
        if page.status != "ACCESSIBLE" and page.error_message:
            warns.append(f"Full page read returned {page.status}: {page.error_message}")
        return (
            "snippet_only",
            False,
            result.snippet,
            result.snippet,
            ([result.snippet] if result.snippet else []),
            warns,
            result.publication_date,
        )

    def research(
        self,
        question: str,
        decision: WebRoutingDecision,
        *,
        on_progress: ProgressCallback = None,
        cancel_check: CancelCheck = None,
    ) -> ResearchReport:
        t0 = time.perf_counter()

        self._emit(on_progress, "understanding", "Understanding the question", f"Detected intent: {decision.mode} ({decision.reason})")
        plan = plan_research(question, decision)

        if cancel_check and cancel_check():
            return ResearchReport(
                question=question,
                status="CANCELLED",
                mode=plan.mode,
                reply_markdown="Search cancelled before querying providers.",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        self._emit(
            on_progress,
            "searching",
            "Searching the web",
            f"Running {len(plan.queries)} planned query(s) across configured retrieval providers...",
            queries=plan.queries,
        )

        all_search_outputs: List[UnifiedSearchResult] = []
        raw_results: List[SearchResult] = []
        providers_used: List[str] = []
        any_open_configured = self.search_engine.get_provider_status().get("full_web_search_configured", False)

        for q in plan.queries:
            if cancel_check and cancel_check():
                return ResearchReport(
                    question=question,
                    status="CANCELLED",
                    mode=plan.mode,
                    reply_markdown="Search cancelled during query execution.",
                    queries_run=plan.queries,
                    full_web_search_configured=any_open_configured,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            sr = self.search_engine.search(
                q,
                max_results=plan.max_search_results,
                freshness=plan.freshness,
                region_hint=plan.region_hint,
                mode=plan.mode,
                preferred_source_types=plan.preferred_source_types,
                cancel_check=cancel_check,
            )
            if cancel_check and cancel_check():
                return ResearchReport(
                    question=question,
                    status="CANCELLED",
                    mode=plan.mode,
                    reply_markdown="Search cancelled during query execution.",
                    queries_run=plan.queries,
                    full_web_search_configured=any_open_configured,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            all_search_outputs.append(sr)
            raw_results.extend(sr.results)
            for p in sr.providers_used:
                if p not in providers_used:
                    providers_used.append(p)
            any_open_configured = any_open_configured or sr.full_web_search_configured

        merged_ranked = rank_and_deduplicate_results(
            raw_results,
            query=plan.original_question,
            freshness=plan.freshness,
            preferred_types=plan.preferred_source_types,
            max_results=plan.max_search_results,
            max_per_domain=2,
            socket_resolver=self.search_engine.socket_resolver,
        )

        if not merged_ranked:
            status_code = "SEARCH_PROVIDER_NOT_CONFIGURED" if not any_open_configured else "INSUFFICIENT_EVIDENCE"
            provider_errs: List[str] = []
            for sr in all_search_outputs:
                provider_errs.extend(sr.provider_errors)

            if status_code == "SEARCH_PROVIDER_NOT_CONFIGURED":
                reply_md = (
                    f"### Live Open-Web Search Not Configured\n\n"
                    f"- **Question**: {plan.original_question}\n"
                    f"- **Status**: `SEARCH_PROVIDER_NOT_CONFIGURED`\n\n"
                    "No open-web search provider (`BRAVE_SEARCH_API_KEY` or `SEARXNG_URL`) is currently configured on the backend, "
                    "and zero-key official registries / curated news RSS feeds did not contain verified matching evidence for this specific query.\n\n"
                    "**To enable full live open-web search:**\n"
                    "- Configure `BRAVE_SEARCH_API_KEY` (Brave Search API) or `SEARXNG_URL` (self-hosted SearXNG JSON API) in the backend environment variables.\n\n"
                    "*Moon AI does not fabricate web results or claim live search worked without verified provider output.*"
                )
            else:
                err_line = f"\n- **Provider Details**: {'; '.join(provider_errs)}" if provider_errs else ""
                reply_md = (
                    f"### Insufficient Live Evidence Retrieved\n\n"
                    f"- **Question**: {plan.original_question}\n"
                    f"- **Status**: `INSUFFICIENT_EVIDENCE`{err_line}\n\n"
                    "Moon AI could not retrieve verified matching sources for this query and did not fabricate an answer."
                )
            return ResearchReport(
                question=question,
                status=status_code,
                mode=plan.mode,
                reply_markdown=reply_md,
                providers_used=providers_used,
                queries_run=plan.queries,
                limitations=provider_errs or [w for sr in all_search_outputs for w in sr.warnings],
                full_web_search_configured=any_open_configured,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        to_fetch = merged_ranked[: plan.max_fetch_pages]
        self._emit(
            on_progress,
            "reading",
            "Reading sources",
            f"Fetching and extracting content from {len(to_fetch)} top source(s)...",
            urls_total=len(to_fetch),
            urls_read=0,
        )

        q_terms = extract_query_terms(plan.original_question)
        fetched_details: Dict[str, Tuple[str, bool, str, str, List[str], List[str], Optional[str]]] = {}
        remaining_budget = max(4.0, self.total_budget_sec - (time.perf_counter() - t0))
        cancelled = False
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers)
        future_map = {pool.submit(self._fetch_single_result, res, q_terms): res for res in to_fetch}
        pending = set(future_map.keys())
        completed_cnt = 0
        try:
            deadline = t0 + self.total_budget_sec
            while pending:
                if cancel_check and cancel_check():
                    cancelled = True
                    break
                time_left = deadline - time.perf_counter()
                if time_left <= 0:
                    break
                slice_wait = min(0.15, time_left)
                done, pending = concurrent.futures.wait(
                    pending,
                    timeout=slice_wait,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    res_obj = future_map[fut]
                    try:
                        fetched_details[res_obj.canonical_url] = fut.result()
                    except Exception as exc:
                        fetched_details[res_obj.canonical_url] = (
                            "snippet_only", False, res_obj.snippet, res_obj.snippet, [], [f"Source read error: {exc}"], res_obj.publication_date
                        )
                    completed_cnt += 1
                    self._emit(
                        on_progress,
                        "reading",
                        "Reading sources",
                        f"Read {completed_cnt}/{len(to_fetch)}: {res_obj.metadata.get('publisher_name') or res_obj.domain}",
                        urls_total=len(to_fetch),
                        urls_read=completed_cnt,
                    )
        finally:
            for pf in pending:
                pf.cancel()
            pool.shutdown(wait=not (cancelled or bool(pending)), cancel_futures=True)

        if cancelled or (cancel_check and cancel_check()):
            return ResearchReport(
                question=question,
                status="CANCELLED",
                mode=plan.mode,
                reply_markdown="Search cancelled while reading sources.",
                providers_used=providers_used,
                queries_run=plan.queries,
                full_web_search_configured=any_open_configured,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        self._emit(on_progress, "comparing", "Comparing evidence", f"Cross-checking dates, publishers, and claims across {len(to_fetch)} source(s)...")

        evidence_list: List[ResearchSourceEvidence] = []
        total_chars = 0
        for idx, res_obj in enumerate(to_fetch, start=1):
            detail = fetched_details.get(res_obj.canonical_url)
            if detail is None:
                read_depth, full_read, raw_txt, excerpt, facts, warns, pub_date = (
                    "snippet_only", False, res_obj.snippet, res_obj.snippet, [res_obj.snippet] if res_obj.snippet else [], ["Timed out before full extraction; using search snippet only."], res_obj.publication_date
                )
            else:
                read_depth, full_read, raw_txt, excerpt, facts, warns, pub_date = detail

            clean_txt, inj_warns, _ = sanitize_untrusted_text(raw_txt)
            budget_left = max(0, _MAX_TOTAL_EVIDENCE_CHARS - total_chars)
            capped_txt = clean_txt[:budget_left]
            total_chars += len(capped_txt)

            prof = classify_source_domain(res_obj.domain)
            topic_grp = _infer_topic_group(res_obj, capped_txt)
            evidence_list.append(ResearchSourceEvidence(
                index=idx,
                title=res_obj.title,
                url=res_obj.canonical_url,
                domain=res_obj.domain,
                publisher=str(res_obj.metadata.get("publisher_name") or prof.publisher_name),
                source_type=res_obj.source_type,
                provider=res_obj.provider,
                publication_date=pub_date or res_obj.publication_date,
                accessed_at_utc=res_obj.retrieval_date,
                read_depth=read_depth,
                full_article_read=full_read,
                excerpt=excerpt or res_obj.snippet,
                extracted_text=capped_txt,
                key_facts=facts or ([res_obj.snippet] if res_obj.snippet else []),
                topic_group=topic_grp,
                warnings=list(warns) + list(inj_warns),
                is_stale=bool(res_obj.metadata.get("is_stale")),
                date_missing=not bool(pub_date or res_obj.publication_date),
            ))

        agreements, conflicts, limitations = _analyze_cross_source_evidence(evidence_list)

        self._emit(on_progress, "synthesizing", "Preparing the answer", f"Organizing grounded response with {len(evidence_list)} verified citations...")

        reply_md = _synthesize_report_markdown(
            plan=plan,
            sources=evidence_list,
            agreements=agreements,
            conflicts=conflicts,
            limitations=limitations,
            search_results=all_search_outputs,
        )

        return ResearchReport(
            question=question,
            status="OK",
            mode=plan.mode,
            reply_markdown=reply_md,
            sources=evidence_list,
            providers_used=providers_used,
            queries_run=plan.queries,
            agreements=agreements,
            conflicts=conflicts,
            limitations=limitations,
            full_web_search_configured=any_open_configured,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def answer_followup(
        self,
        question: str,
        research_context: Dict[str, Any],
        *,
        on_progress: ProgressCallback = None,
    ) -> ResearchReport:
        """Answers conversational follow-ups directly over preserved session research context."""
        t0 = time.perf_counter()
        raw_sources = list(research_context.get("sources") or [])
        self._emit(on_progress, "understanding", "Reviewing prior research context", f"Checking {len(raw_sources)} preserved citation(s) in this session...")

        if not raw_sources:
            return ResearchReport(
                question=question,
                status="INSUFFICIENT_EVIDENCE",
                mode="followup",
                reply_markdown="No retrieved research sources were found in the current conversation session.",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        low = (question or "").lower()
        ev_items: List[ResearchSourceEvidence] = [
            ResearchSourceEvidence(
                index=int(s.get("index", idx)),
                title=str(s.get("title", "")),
                url=str(s.get("url", "")),
                domain=str(s.get("domain", "")),
                publisher=str(s.get("publisher", s.get("domain", ""))),
                source_type=str(s.get("source_type", "general_web")),
                provider=str(s.get("provider", "session_context")),
                publication_date=s.get("publication_date"),
                accessed_at_utc=str(s.get("accessed_at_utc", "")),
                read_depth=str(s.get("read_depth", "snippet_only")),
                full_article_read=bool(s.get("full_article_read", False)),
                excerpt=str(s.get("excerpt", "")),
                extracted_text=str(s.get("extracted_text", "")),
                key_facts=list(s.get("key_facts") or []),
                topic_group=str(s.get("topic_group", "general")),
                warnings=list(s.get("warnings") or []),
                date_missing=not bool(s.get("publication_date")),
            )
            for idx, s in enumerate(raw_sources, start=1)
        ]

        # 1. Ordinal target ("explain the second story", "first article", "source 3")
        ordinal_map = {
            "first": 1, "1st": 1, "one": 1,
            "second": 2, "2nd": 2, "two": 2,
            "third": 3, "3rd": 3, "three": 3,
            "fourth": 4, "4th": 4, "four": 4,
            "fifth": 5, "5th": 5, "five": 5,
        }
        target_idx: Optional[int] = None
        ord_m = re.search(r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)\b", low)
        if ord_m:
            target_idx = ordinal_map.get(ord_m.group(1))
        else:
            num_m = re.search(r"\b(?:story|source|article|result|link|item)\s+#?(\d+)\b", low)
            if num_m:
                target_idx = int(num_m.group(1))

        if target_idx is not None and 1 <= target_idx <= len(ev_items):
            chosen = ev_items[target_idx - 1]
            # If only snippet was stored earlier, fetch full article cleanly on demand
            if not chosen.full_article_read and chosen.url:
                self._emit(on_progress, "reading", "Reading full source", f"Fetching full article for source [{chosen.index}] ({chosen.publisher})...")
                page = self.web_reader.read_url(chosen.url, max_chars=9000)
                if page.is_accessible and page.content_length_chars >= 120:
                    chosen.extracted_text = page.content_text[:6000]
                    chosen.full_article_read = True
                    chosen.read_depth = "full_article"
                    chosen.key_facts = _extract_relevant_sentences(page.content_text, extract_query_terms(chosen.title), max_sentences=4)
                    if page.publication_date:
                        chosen.publication_date = page.publication_date
                        chosen.date_missing = False

            self._emit(on_progress, "synthesizing", "Preparing the answer", f"Summarizing source [{chosen.index}]...")
            detail_points = _extract_relevant_sentences(chosen.extracted_text or chosen.excerpt, extract_query_terms(question + " " + chosen.title), max_sentences=5)
            lines = [
                f"### Detailed View — Source [{chosen.index}]: {chosen.title}",
                "",
                f"- **Publisher**: {chosen.publisher} (`{chosen.domain}`)",
                f"- **Publication Date**: {chosen.publication_date or 'Not exposed on page'}",
                f"- **Original Source**: [{chosen.url}]({chosen.url})",
                f"- **Read Depth**: {'Full extracted article' if chosen.full_article_read else 'Snippet only'}",
                "",
                "#### Retrieved Facts (Untrusted Evidence)",
                *(f"- {p}" for p in (detail_points or [chosen.excerpt or chosen.title])),
            ]
            return ResearchReport(
                question=question,
                status="OK",
                mode="followup",
                reply_markdown="\n".join(lines),
                sources=[chosen],
                providers_used=list(research_context.get("providers_used") or []),
                full_web_search_configured=bool(research_context.get("full_web_search_configured")),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 2. "Compare the sources" follow-up
        if "compare" in low:
            self._emit(on_progress, "comparing", "Comparing evidence", f"Analyzing agreements and differences across {len(ev_items)} retrieved sources...")
            agreements, conflicts, limitations = _analyze_cross_source_evidence(ev_items)
            lines = [
                f"### Source Comparison ({len(ev_items)} Retrieved Sources)",
                "",
            ]
            for s in ev_items:
                pub = s.publication_date or "date unknown"
                depth = "full article" if s.full_article_read else "snippet only"
                lines.append(f"- **[{s.index}] {s.publisher}** ({pub}, {depth}): {s.title} — [Link]({s.url})")
            if agreements:
                lines.extend(["", "#### Overlaps / Corroboration", *(f"- {a}" for a in agreements)])
            if conflicts:
                lines.extend(["", "#### Differences Found", *(f"- {c}" for c in conflicts)])
            if limitations:
                lines.extend(["", "#### Provenance Limitations", *(f"- {l}" for l in limitations)])
            return ResearchReport(
                question=question,
                status="OK",
                mode="followup",
                reply_markdown="\n".join(lines),
                sources=ev_items,
                providers_used=list(research_context.get("providers_used") or []),
                agreements=agreements,
                conflicts=conflicts,
                limitations=limitations,
                full_web_search_configured=bool(research_context.get("full_web_search_configured")),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 3. General Q&A / "original announcement" / "which company..." across all preserved sources
        self._emit(on_progress, "synthesizing", "Preparing the answer", "Searching preserved source extracts for matching evidence...")
        q_terms = extract_query_terms(question)
        scored_hits: List[Tuple[float, ResearchSourceEvidence, List[str]]] = []
        for s in ev_items:
            hay = f"{s.title} {s.extracted_text} {s.excerpt}".lower()
            hits = sum(1 for t in q_terms if t in hay)
            authority_boost = 0.8 if s.source_type in ("official_docs", "tech_registry") else 0.0
            sents = _extract_relevant_sentences(s.extracted_text or s.excerpt, q_terms, max_sentences=3)
            scored_hits.append((hits * 2.0 + authority_boost + (0.4 if s.full_article_read else 0.0), s, sents))

        scored_hits.sort(key=lambda x: (-x[0], x[1].index))
        top_hits = scored_hits[:3]
        top_sources = [s for _, s, _ in top_hits]

        lines = [
            f"### Follow-up Answer from Retrieved Sources",
            "",
        ]
        for _, s, sents in top_hits:
            fact_line = sents[0] if sents else (s.excerpt or s.title)
            lines.append(f"- **{s.title}** ({s.publisher}): {fact_line} — {_format_citation_tag(s)}")
        lines.extend(["", "#### Preserved Source Links"])
        for s in top_sources:
            lines.append(f"- [{s.title}]({s.url}) (`{s.domain}`)")

        return ResearchReport(
            question=question,
            status="OK",
            mode="followup",
            reply_markdown="\n".join(lines),
            sources=top_sources,
            providers_used=list(research_context.get("providers_used") or []),
            full_web_search_configured=bool(research_context.get("full_web_search_configured")),
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
