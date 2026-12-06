"""
Moon AI — Deterministic Multi-Query Research Planner
Phase 2.9.2: Breaks complex questions (news topics, entity comparisons, tech
version checks, deep research) into targeted sub-queries without LLM APIs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from .intent import WebRoutingDecision
from .ranking import extract_query_terms


@dataclass(frozen=True)
class ResearchPlan:
    """Execution plan driving web search, page fetching, and synthesis organization."""
    original_question: str
    mode: str  # 'news' | 'tech_version' | 'product_comparison' | 'research_deep' | 'general_search'
    queries: List[str]
    freshness: Optional[str] = None
    region_hint: Optional[str] = None
    preferred_source_types: List[str] = field(default_factory=list)
    max_search_results: int = 8
    max_fetch_pages: int = 5
    group_by_topic: bool = False
    comparison_entities: List[str] = field(default_factory=list)
    package_candidates: List[str] = field(default_factory=list)


_KNOWN_TECH_PACKAGES = {
    "react": ("npm", "react", "facebook/react"),
    "react.js": ("npm", "react", "facebook/react"),
    "nextjs": ("npm", "next", "vercel/next.js"),
    "next.js": ("npm", "next", "vercel/next.js"),
    "next": ("npm", "next", "vercel/next.js"),
    "typescript": ("npm", "typescript", "microsoft/TypeScript"),
    "vite": ("npm", "vite", "vitejs/vite"),
    "vue": ("npm", "vue", "vuejs/core"),
    "angular": ("npm", "@angular/core", "angular/angular"),
    "tailwind": ("npm", "tailwindcss", "tailwindlabs/tailwindcss"),
    "tailwindcss": ("npm", "tailwindcss", "tailwindlabs/tailwindcss"),
    "fastapi": ("pypi", "fastapi", "fastapi/fastapi"),
    "pytorch": ("pypi", "torch", "pytorch/pytorch"),
    "torch": ("pypi", "torch", "pytorch/pytorch"),
    "transformers": ("pypi", "transformers", "huggingface/transformers"),
    "django": ("pypi", "django", "django/django"),
    "pydantic": ("pypi", "pydantic", "pydantic/pydantic"),
    "uvicorn": ("pypi", "uvicorn", "encode/uvicorn"),
}

_STOP_QUERY_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:search\s+(?:the\s+web\s+)?for|look\s+up|research|find\s+sources\s+(?:for|on)|tell\s+me\s+(?:about)?)\s+",
    re.I,
)


def _extract_comparison_entities(question: str) -> List[str]:
    clean = re.sub(r"[?!.]+$", "", question or "").strip()
    patterns = (
        re.compile(r"\bbetween\s+(.+?)\s+and\s+(.+)$", re.I),
        re.compile(r"\bannouncements?\s+from\s+(.+?)\s+and\s+(.+)$", re.I),
        re.compile(r"\b(.+?)\s+(?:vs\.?|versus)\s+(.+)$", re.I),
        re.compile(r"\bcompare\s+(?:the\s+|recent\s+|latest\s+)?(.+?)\s+and\s+(.+)$", re.I),
    )
    trim_prefix_re = re.compile(
        r"^(?:(?:the|two|three|both|major|top)\s+)*(?:(?:technology|tech|software|ai)\s+)?compan(?:y|ies)\s+",
        re.I,
    )
    for pat in patterns:
        m = pat.search(clean)
        if m:
            left = trim_prefix_re.sub("", m.group(1)).strip()
            right = trim_prefix_re.sub("", m.group(2)).strip()
            if len(left) >= 2 and len(right) >= 2:
                return [left[:60], right[:60]]
    return []


def plan_research(question: str, decision: WebRoutingDecision) -> ResearchPlan:
    """Produces a bounded deterministic search & extraction plan for `decision`."""
    q_raw = (question or "").strip()
    q_clean = _STOP_QUERY_PREFIX_RE.sub("", q_raw).strip() or q_raw
    low = q_clean.lower()

    if decision.mode == "news":
        is_india = decision.region_hint == "IN" or "india" in low
        if is_india and any(w in low for w in ("top news", "top stories", "news stories", "headlines", "today")):
            queries = [
                "India top news headlines today",
                "India business economy markets news",
                "India international world affairs news",
            ]
            return ResearchPlan(
                original_question=q_raw,
                mode="news",
                queries=queries,
                freshness=decision.freshness or "day",
                region_hint="IN",
                preferred_source_types=["indian_news", "major_news_wire", "official_docs"],
                max_search_results=10,
                max_fetch_pages=6,
                group_by_topic=True,
            )
        return ResearchPlan(
            original_question=q_raw,
            mode="news",
            queries=[q_clean],
            freshness=decision.freshness or "day",
            region_hint=decision.region_hint,
            preferred_source_types=["indian_news", "major_news_wire", "official_docs"],
            max_search_results=8,
            max_fetch_pages=5,
            group_by_topic=True,
        )

    if decision.mode == "tech_version":
        matched_pkgs: List[str] = []
        for token in re.findall(r"[a-zA-Z0-9.+_-]+", low):
            if token in _KNOWN_TECH_PACKAGES and token not in matched_pkgs:
                matched_pkgs.append(token)
        return ResearchPlan(
            original_question=q_raw,
            mode="tech_version",
            queries=[q_clean],
            freshness="month",
            preferred_source_types=["tech_registry", "official_docs"],
            max_search_results=6,
            max_fetch_pages=4,
            package_candidates=matched_pkgs,
        )

    if decision.mode == "product_comparison":
        entities = _extract_comparison_entities(q_clean)
        queries = [q_clean]
        for ent in entities:
            queries.append(f"{ent} recent announcement news release")
        return ResearchPlan(
            original_question=q_raw,
            mode="product_comparison",
            queries=queries[:3],
            freshness=decision.freshness or "month",
            region_hint=decision.region_hint,
            preferred_source_types=["official_docs", "major_news_wire"],
            max_search_results=9,
            max_fetch_pages=5,
            comparison_entities=entities,
        )

    if decision.mode == "research_deep":
        terms = extract_query_terms(q_clean)
        queries = [q_clean]
        if len(terms) >= 2:
            queries.append(" ".join(terms[:5]) + " official report documentation")
        return ResearchPlan(
            original_question=q_raw,
            mode="research_deep",
            queries=queries[:2],
            freshness=decision.freshness or "month",
            region_hint=decision.region_hint,
            preferred_source_types=["official_docs", "academic", "major_news_wire"],
            max_search_results=10,
            max_fetch_pages=6,
        )

    return ResearchPlan(
        original_question=q_raw,
        mode="general_search",
        queries=[q_clean],
        freshness=decision.freshness,
        region_hint=decision.region_hint,
        preferred_source_types=["official_docs", "major_news_wire", "indian_news", "tech_registry", "academic"],
        max_search_results=6,
        max_fetch_pages=4,
    )
