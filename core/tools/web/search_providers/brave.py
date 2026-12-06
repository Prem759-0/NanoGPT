"""
Moon AI — Brave Search API Provider (Official Independent Web Index)
Phase 2.9.2 Compliant Search Provider.

API Verification (Brave Search REST API):
  - Endpoint: https://api.search.brave.com/res/v1/web/search
  - Auth Header: X-Subscription-Token: <BRAVE_SEARCH_API_KEY> (env-only, never exposed)
  - Parameters: q, count, freshness ('pd'|'pw'|'pm'|'py'), country, search_lang
  - Rate limits: X-RateLimit-Limit / X-RateLimit-Remaining / HTTP 429 handled cleanly
  - Terms note: Retrieved only as search metadata; never used for model training weights.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..client import FetchStatus, SafeHTTPClient
from ..prompt_guard import sanitize_untrusted_text
from ..ranking import canonicalize_url, filter_safe_result_url
from ..source_registry import classify_source_domain, normalize_domain
from .base import ProviderSearchResponse, SearchProvider, SearchResult


BRAVE_WEB_SEARCH_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
_FRESHNESS_MAP = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}


class BraveSearchProvider(SearchProvider):
    """Official Brave Search API provider reading BRAVE_SEARCH_API_KEY exclusively from backend env."""

    name = "brave_search"
    requires_credentials = True
    is_full_web = True
    provider_scope = "open_web"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        client: Optional[SafeHTTPClient] = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.client = client or SafeHTTPClient(
            connect_timeout=5.0,
            read_timeout=10.0,
            max_response_size=2 * 1024 * 1024,
            max_redirects=2,
        )

    def _get_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        return os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()

    def is_configured(self) -> bool:
        return bool(self._get_api_key())

    def status_summary(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "configured": self.is_configured(),
            "requires_credentials": True,
            "env_var": "BRAVE_SEARCH_API_KEY",
            "full_web_coverage": True,
            "endpoint": BRAVE_WEB_SEARCH_ENDPOINT,
        }

    def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        freshness: Optional[str] = None,
        region_hint: Optional[str] = None,
        mode: str = "general_search",
    ) -> ProviderSearchResponse:
        t0 = time.perf_counter()
        api_key = self._get_api_key()
        if not api_key:
            return ProviderSearchResponse(
                provider_name=self.name,
                query=query,
                status="NOT_CONFIGURED",
                provider_scope=self.provider_scope,
                error_message="BRAVE_SEARCH_API_KEY is not set in backend environment.",
            )

        params: Dict[str, str] = {
            "q": str(query or "").strip()[:400],
            "count": str(max(1, min(int(max_results), 20))),
            "search_lang": "en",
            "text_decorations": "0",
        }
        if freshness and freshness in _FRESHNESS_MAP:
            params["freshness"] = _FRESHNESS_MAP[freshness]
        if region_hint:
            params["country"] = region_hint.upper()

        url = f"{BRAVE_WEB_SEARCH_ENDPOINT}?{urllib.parse.urlencode(params)}"
        res = self.client.get(
            url,
            custom_headers={
                "Accept": "application/json",
                "X-Subscription-Token": api_key,
                "User-Agent": "MoonAI-WebSearch/2.9.2 (+https://github.com/Prem759-0/NanoGPT)",
            },
        )
        latency = (time.perf_counter() - t0) * 1000.0
        rl_remaining = res.headers.get("X-RateLimit-Remaining") or res.headers.get("x-ratelimit-remaining")

        if not res.is_success:
            status_map = {
                FetchStatus.RATE_LIMITED: "RATE_LIMITED",
                FetchStatus.LOGIN_REQUIRED: "AUTH_ERROR",
                FetchStatus.ACCESS_DENIED: "AUTH_ERROR",
                FetchStatus.TIMEOUT: "TIMEOUT",
            }
            return ProviderSearchResponse(
                provider_name=self.name,
                query=query,
                status=status_map.get(res.status, "ERROR"),
                provider_scope=self.provider_scope,
                error_message=res.error_message or f"Brave Search HTTP failure ({res.status.value})",
                latency_ms=latency,
                rate_limit_remaining=rl_remaining,
            )

        try:
            payload = json.loads(res.content_text)
        except Exception as exc:
            return ProviderSearchResponse(
                provider_name=self.name,
                query=query,
                status="ERROR",
                provider_scope=self.provider_scope,
                error_message=f"Invalid JSON from Brave Search API: {exc}",
                latency_ms=latency,
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        results: List[SearchResult] = []
        raw_sections: List[tuple[str, List[Dict[str, Any]]]] = []
        if isinstance(payload.get("news"), dict):
            raw_sections.append(("news", list(payload["news"].get("results") or [])))
        if isinstance(payload.get("web"), dict):
            raw_sections.append(("web", list(payload["web"].get("results") or [])))

        for section_kind, rows in raw_sections:
            for idx, item in enumerate(rows):
                raw_u = str(item.get("url") or "").strip()
                if not raw_u or not filter_safe_result_url(raw_u, allow_ssrf_check=True, socket_resolver=self.client.socket_resolver):
                    continue
                canon = canonicalize_url(raw_u)
                domain = normalize_domain(urllib.parse.urlsplit(canon).hostname or "")
                profile = classify_source_domain(domain)
                clean_title, _, _ = sanitize_untrusted_text(str(item.get("title") or ""))
                clean_snip, _, _ = sanitize_untrusted_text(str(item.get("description") or ""))
                pub_raw = item.get("page_age") or item.get("age")
                results.append(SearchResult(
                    title=clean_title or domain,
                    url=raw_u,
                    canonical_url=canon,
                    snippet=clean_snip,
                    domain=domain,
                    publication_date=str(pub_raw).strip() if pub_raw else None,
                    retrieval_date=now_iso,
                    provider=self.name,
                    relevance_score=max(0.1, 1.0 - idx * 0.05),
                    source_type=profile.source_type if section_kind != "news" else (
                        profile.source_type if profile.source_type != "general_web" else "major_news_wire"
                    ),
                    metadata={"brave_section": section_kind, "raw_age": item.get("age")},
                ))

        return ProviderSearchResponse(
            provider_name=self.name,
            query=query,
            status="OK" if results else "NO_RESULTS",
            results=results[:max_results],
            provider_scope=self.provider_scope,
            latency_ms=latency,
            rate_limit_remaining=rl_remaining,
        )
