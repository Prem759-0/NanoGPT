"""
Moon AI — Search Provider Interface & Normalized Search Result Schema
Phase 2.9.2 Provider-Independent Web Search Architecture.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class SearchResult:
    """Normalized search result returned by every SearchProvider."""
    title: str
    url: str
    canonical_url: str
    snippet: str
    domain: str
    publication_date: Optional[str] = None
    retrieval_date: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider: str = ""
    relevance_score: float = 0.0
    source_type: str = "general_web"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "canonical_url": self.canonical_url,
            "snippet": self.snippet,
            "domain": self.domain,
            "publication_date": self.publication_date,
            "retrieval_date": self.retrieval_date,
            "provider": self.provider,
            "relevance_score": self.relevance_score,
            "source_type": self.source_type,
            "metadata": self.metadata,
        }


@dataclass
class ProviderSearchResponse:
    """Envelope returned by a single SearchProvider query attempt."""
    provider_name: str
    query: str
    status: str  # 'OK' | 'NOT_CONFIGURED' | 'RATE_LIMITED' | 'AUTH_ERROR' | 'TIMEOUT' | 'ERROR' | 'NO_RESULTS'
    results: List[SearchResult] = field(default_factory=list)
    provider_scope: str = "open_web"  # 'open_web' | 'curated_public_feeds' | 'official_registries'
    error_message: Optional[str] = None
    latency_ms: float = 0.0
    rate_limit_remaining: Optional[str] = None

    @property
    def is_ok(self) -> bool:
        return self.status == "OK" and len(self.results) > 0


class SearchProvider(ABC):
    """Abstract base class for backend-only non-generative search providers."""

    name: str = "base"
    requires_credentials: bool = False
    is_full_web: bool = False
    provider_scope: str = "open_web"

    @abstractmethod
    def is_configured(self) -> bool:
        """Returns True iff backend credentials/endpoints are present and enabled."""

    @abstractmethod
    def status_summary(self) -> Dict[str, Any]:
        """Returns non-secret configuration diagnostics for observability endpoints."""

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        freshness: Optional[str] = None,
        region_hint: Optional[str] = None,
        mode: str = "general_search",
    ) -> ProviderSearchResponse:
        """Executes search query strictly against non-generative retrieval endpoints."""
