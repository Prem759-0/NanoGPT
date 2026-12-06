"""
Moon AI — Provider-Independent Web Search Engine
Phase 2.9.2: Coordinates configured open-web search providers (Brave / SearXNG)
with compliant zero-key official registry & curated RSS fallbacks while never
claiming full-web search works when no open-web search provider is configured.
"""
from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .ranking import rank_and_deduplicate_results
from .search_providers import (
    BraveSearchProvider,
    CuratedNewsRSSProvider,
    OfficialRegistrySearchProvider,
    ProviderSearchResponse,
    SearchProvider,
    SearchResult,
    SearXNGSearchProvider,
)


@dataclass
class UnifiedSearchResult:
    """Consolidated response across one or more non-generative SearchProviders."""
    query: str
    status: str  # 'OK' | 'SEARCH_PROVIDER_NOT_CONFIGURED' | 'NO_RESULTS' | 'PROVIDER_ERROR'
    results: List[SearchResult] = field(default_factory=list)
    providers_used: List[str] = field(default_factory=list)
    provider_errors: List[str] = field(default_factory=list)
    full_web_search_configured: bool = False
    used_curated_scope_only: bool = False
    warnings: List[str] = field(default_factory=list)

    @property
    def is_ok(self) -> bool:
        return self.status == "OK" and len(self.results) > 0


class WebSearchEngine:
    """Orchestrates configured open-web providers with graceful fallback and strict SSRF hygiene."""

    def __init__(
        self,
        *,
        open_web_providers: Optional[Sequence[SearchProvider]] = None,
        registry_provider: Optional[SearchProvider] = None,
        curated_news_provider: Optional[SearchProvider] = None,
        allow_curated_fallback: bool = True,
        socket_resolver=None,
    ) -> None:
        self.open_web_providers: List[SearchProvider] = list(
            open_web_providers
            if open_web_providers is not None
            else [SearXNGSearchProvider(), BraveSearchProvider()]
        )
        self.registry_provider = registry_provider if registry_provider is not None else OfficialRegistrySearchProvider()
        self.curated_news_provider = curated_news_provider if curated_news_provider is not None else CuratedNewsRSSProvider()
        self.allow_curated_fallback = bool(allow_curated_fallback)
        self.socket_resolver = socket_resolver

    def _run_cancellable(self, fn, cancel_check):
        """Executes a synchronous search call with responsive cancel polling & non-blocking cleanup."""
        if cancel_check is None:
            return fn()
        if cancel_check():
            return None
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(fn)
        try:
            while True:
                if cancel_check():
                    return None
                done, _ = concurrent.futures.wait({fut}, timeout=0.15)
                if done:
                    return fut.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def get_provider_status(self) -> Dict[str, Any]:
        """Returns non-secret provider availability metadata for API & UI diagnostics."""
        open_statuses = [p.status_summary() for p in self.open_web_providers]
        full_web_ready = any(s.get("configured") for s in open_statuses)
        curated_statuses = []
        if self.registry_provider:
            curated_statuses.append(self.registry_provider.status_summary())
        if self.curated_news_provider:
            curated_statuses.append(self.curated_news_provider.status_summary())
        return {
            "full_web_search_configured": full_web_ready,
            "configured_open_web_providers": [s["provider"] for s in open_statuses if s.get("configured")],
            "open_web_providers": open_statuses,
            "compliant_public_providers": curated_statuses,
            "setup_instructions": (
                "Set SEARXNG_URL (for self-hosted SearXNG JSON API) or BRAVE_SEARCH_API_KEY "
                "(for Brave Search API) in backend environment variables to enable full open-web search."
            ),
        }

    def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        freshness: Optional[str] = None,
        region_hint: Optional[str] = None,
        mode: str = "general_search",
        preferred_source_types: Optional[Sequence[str]] = None,
        validate_urls: bool = True,
        cancel_check=None,
    ) -> UnifiedSearchResult:
        configured_open = [p for p in self.open_web_providers if p.is_configured()]
        full_web_ready = len(configured_open) > 0

        collected: List[SearchResult] = []
        providers_used: List[str] = []
        provider_errors: List[str] = []
        warnings: List[str] = []
        used_curated_only = False

        # 1. Exact software release / registry enrichment whenever mode matches or official registries apply
        if mode == "tech_version" and self.registry_provider and self.registry_provider.is_configured():
            reg_res = self._run_cancellable(
                lambda: self.registry_provider.search(
                    query,
                    max_results=max_results,
                    freshness=freshness,
                    region_hint=region_hint,
                    mode=mode,
                ),
                cancel_check,
            )
            if reg_res is None:
                return UnifiedSearchResult(
                    query=query,
                    status="NO_RESULTS",
                    results=[],
                    providers_used=providers_used,
                    provider_errors=provider_errors,
                    full_web_search_configured=full_web_ready,
                    warnings=["Search cancelled by client."],
                )
            if reg_res.is_ok:
                collected.extend(reg_res.results)
                providers_used.append(self.registry_provider.name)

        # 2. Primary configured open-web search providers (with automatic failover)
        open_web_succeeded = False
        for provider in configured_open:
            if cancel_check and cancel_check():
                break
            p_res = self._run_cancellable(
                lambda prov=provider: prov.search(
                    query,
                    max_results=max_results,
                    freshness=freshness,
                    region_hint=region_hint,
                    mode=mode,
                ),
                cancel_check,
            )
            if p_res is None:
                break
            if p_res.is_ok:
                collected.extend(p_res.results)
                if provider.name not in providers_used:
                    providers_used.append(provider.name)
                open_web_succeeded = True
                break
            elif p_res.error_message:
                provider_errors.append(f"{provider.name}: {p_res.status} — {p_res.error_message}")
            else:
                provider_errors.append(f"{provider.name}: {p_res.status}")

        if cancel_check and cancel_check():
            return UnifiedSearchResult(
                query=query,
                status="NO_RESULTS",
                results=[],
                providers_used=providers_used,
                provider_errors=provider_errors,
                full_web_search_configured=full_web_ready,
                warnings=["Search cancelled by client."],
            )

        # 3. Compliant zero-key curated public feeds / registries when configured open-web wasn't present or failed
        if (not open_web_succeeded or mode in ("news", "research_deep")) and self.allow_curated_fallback:
            if cancel_check and cancel_check():
                return UnifiedSearchResult(
                    query=query,
                    status="NO_RESULTS",
                    results=[],
                    providers_used=providers_used,
                    provider_errors=provider_errors,
                    full_web_search_configured=full_web_ready,
                    used_curated_scope_only=True,
                    warnings=["Search cancelled by client."],
                )
            if self.registry_provider and self.registry_provider.is_configured() and self.registry_provider.name not in providers_used:
                reg_res = self.registry_provider.search(
                    query, max_results=max_results, freshness=freshness, region_hint=region_hint, mode=mode
                )
                if reg_res.is_ok:
                    collected.extend(reg_res.results)
                    providers_used.append(self.registry_provider.name)

            if self.curated_news_provider and self.curated_news_provider.is_configured():
                if mode in ("news", "research_deep", "product_comparison", "general_search"):
                    if isinstance(self.curated_news_provider, CuratedNewsRSSProvider):
                        rss_res = self.curated_news_provider.search(
                            query, max_results=max_results, freshness=freshness, region_hint=region_hint, mode=mode, cancel_check=cancel_check
                        )
                    else:
                        rss_res = self.curated_news_provider.search(
                            query, max_results=max_results, freshness=freshness, region_hint=region_hint, mode=mode
                        )
                    if rss_res.is_ok:
                        collected.extend(rss_res.results)
                        providers_used.append(self.curated_news_provider.name)

        ranked = rank_and_deduplicate_results(
            collected,
            query=query,
            freshness=freshness,
            preferred_types=preferred_source_types,
            max_results=max_results,
            max_per_domain=2,
            validate_urls=validate_urls,
            socket_resolver=self.socket_resolver,
        )

        if ranked and not open_web_succeeded:
            used_curated_only = True
            if not full_web_ready:
                warnings.append(
                    "Open-web search provider (BRAVE_SEARCH_API_KEY or SEARXNG_URL) is not configured; "
                    "results came strictly from zero-key official registries and curated public RSS/Atom feeds."
                )

        if ranked:
            return UnifiedSearchResult(
                query=query,
                status="OK",
                results=ranked,
                providers_used=providers_used,
                provider_errors=provider_errors,
                full_web_search_configured=full_web_ready,
                used_curated_scope_only=used_curated_only,
                warnings=warnings,
            )

        if not full_web_ready:
            warnings.append(
                "No open-web search provider (BRAVE_SEARCH_API_KEY or SEARXNG_URL) is configured on the backend, "
                "and curated public feeds/registries had no relevant verified match for this query."
            )
            return UnifiedSearchResult(
                query=query,
                status="SEARCH_PROVIDER_NOT_CONFIGURED",
                results=[],
                providers_used=providers_used,
                provider_errors=provider_errors,
                full_web_search_configured=False,
                used_curated_scope_only=True,
                warnings=warnings,
            )

        return UnifiedSearchResult(
            query=query,
            status="PROVIDER_ERROR" if provider_errors else "NO_RESULTS",
            results=[],
            providers_used=providers_used,
            provider_errors=provider_errors,
            full_web_search_configured=True,
            used_curated_scope_only=False,
            warnings=warnings,
        )
