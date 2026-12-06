"""
Moon AI — Domain & Source Authority Registry
Phase 2.9.2: Classifies publisher source types and primary-source trust priors
to improve ranking transparency without relying on a single outlet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class SourceProfile:
    """Metadata describing a domain's editorial category and authority weight."""
    domain: str
    publisher_name: str
    source_type: str  # 'official_docs' | 'tech_registry' | 'indian_news' | 'major_news_wire' | 'academic' | 'reference_wiki' | 'community_discussion' | 'youtube_video' | 'general_web'
    authority_weight: float  # 0.0 - 1.0 prior (additive with query relevance & freshness)


_KNOWN_DOMAINS: Dict[str, SourceProfile] = {
    # Indian news publishers
    "thehindu.com": SourceProfile("thehindu.com", "The Hindu", "indian_news", 0.88),
    "indianexpress.com": SourceProfile("indianexpress.com", "The Indian Express", "indian_news", 0.87),
    "livemint.com": SourceProfile("livemint.com", "LiveMint", "indian_news", 0.85),
    "economictimes.indiatimes.com": SourceProfile("economictimes.indiatimes.com", "The Economic Times", "indian_news", 0.84),
    "pib.gov.in": SourceProfile("pib.gov.in", "Press Information Bureau (India)", "official_docs", 0.96),
    "rbi.org.in": SourceProfile("rbi.org.in", "Reserve Bank of India", "official_docs", 0.97),
    # Global news & public media
    "bbc.co.uk": SourceProfile("bbc.co.uk", "BBC News", "major_news_wire", 0.90),
    "bbc.com": SourceProfile("bbc.com", "BBC News", "major_news_wire", 0.90),
    "npr.org": SourceProfile("npr.org", "NPR", "major_news_wire", 0.88),
    "reuters.com": SourceProfile("reuters.com", "Reuters", "major_news_wire", 0.95),
    "apnews.com": SourceProfile("apnews.com", "Associated Press", "major_news_wire", 0.94),
    "techcrunch.com": SourceProfile("techcrunch.com", "TechCrunch", "major_news_wire", 0.82),
    # Official developer docs, standards & package registries
    "react.dev": SourceProfile("react.dev", "React Official Docs", "official_docs", 0.98),
    "nextjs.org": SourceProfile("nextjs.org", "Next.js Official Docs", "official_docs", 0.98),
    "docs.python.org": SourceProfile("docs.python.org", "Python Documentation", "official_docs", 0.98),
    "peps.python.org": SourceProfile("peps.python.org", "Python PEPs", "official_docs", 0.97),
    "nodejs.org": SourceProfile("nodejs.org", "Node.js Official", "official_docs", 0.97),
    "registry.npmjs.org": SourceProfile("registry.npmjs.org", "npm Registry", "tech_registry", 0.97),
    "npmjs.com": SourceProfile("npmjs.com", "npm", "tech_registry", 0.95),
    "pypi.org": SourceProfile("pypi.org", "PyPI", "tech_registry", 0.97),
    "github.com": SourceProfile("github.com", "GitHub", "official_docs", 0.88),
    # Academic & reference
    "arxiv.org": SourceProfile("arxiv.org", "arXiv", "academic", 0.91),
    "en.wikipedia.org": SourceProfile("en.wikipedia.org", "Wikipedia", "reference_wiki", 0.78),
    # Community & video
    "news.ycombinator.com": SourceProfile("news.ycombinator.com", "Hacker News", "community_discussion", 0.65),
    "reddit.com": SourceProfile("reddit.com", "Reddit", "community_discussion", 0.50),
    "old.reddit.com": SourceProfile("old.reddit.com", "Reddit", "community_discussion", 0.50),
    "youtube.com": SourceProfile("youtube.com", "YouTube", "youtube_video", 0.72),
    "youtu.be": SourceProfile("youtu.be", "YouTube", "youtube_video", 0.72),
}


def normalize_domain(domain: str) -> str:
    d = (domain or "").strip().lower()
    if d.startswith("www."):
        d = d[4:]
    return d


def classify_source_domain(domain: str) -> SourceProfile:
    """Resolves a domain to its SourceProfile using exact or subdomain matching."""
    norm = normalize_domain(domain)
    if norm in _KNOWN_DOMAINS:
        return _KNOWN_DOMAINS[norm]

    parts = norm.split(".")
    for idx in range(1, len(parts) - 1):
        suffix = ".".join(parts[idx:])
        if suffix in _KNOWN_DOMAINS:
            return _KNOWN_DOMAINS[suffix]

    if norm.endswith(".gov") or norm.endswith(".gov.in") or norm.endswith(".nic.in") or norm.endswith(".edu"):
        return SourceProfile(norm, norm, "official_docs", 0.92)
    if norm.startswith("docs.") or norm.startswith("developer."):
        return SourceProfile(norm, norm, "official_docs", 0.90)

    return SourceProfile(norm, norm or "unknown", "general_web", 0.65)
