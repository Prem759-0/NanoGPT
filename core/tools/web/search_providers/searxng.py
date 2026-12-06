"""
Moon AI — Self-Hosted SearXNG JSON Search Provider
Phase 2.9.2 Compliant Open-Source Metasearch Adapter.

Configuration (Backend Env Only):
  - SEARXNG_URL: Base URL of user's SearXNG instance (e.g. https://search.example.org or http://localhost:8080)
  - SEARXNG_ALLOW_LOCALHOST: Set 'true' ONLY when running local Docker/localhost SearXNG;
    every search result URL still passes full un-weakened SSRF checks via ssrf_guard.py.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import urllib3

from ..client import FetchStatus, SafeHTTPClient
from ..prompt_guard import sanitize_untrusted_text
from ..ranking import canonicalize_url, filter_safe_result_url
from ..source_registry import classify_source_domain, normalize_domain
from .base import ProviderSearchResponse, SearchProvider, SearchResult


class SearXNGSearchProvider(SearchProvider):
    """Queries an operator-configured SearXNG `/search?format=json` endpoint safely."""

    name = "searxng"
    requires_credentials = False
    is_full_web = True
    provider_scope = "open_web"

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        allow_localhost: Optional[bool] = None,
        client: Optional[SafeHTTPClient] = None,
        local_pool_factory=None,
    ) -> None:
        self._explicit_base_url = base_url
        self._explicit_allow_localhost = allow_localhost
        self.client = client or SafeHTTPClient(
            connect_timeout=5.0,
            read_timeout=10.0,
            max_response_size=2 * 1024 * 1024,
            max_redirects=2,
        )
        self._local_pool_factory = local_pool_factory

    def _get_base_url(self) -> str:
        raw = self._explicit_base_url if self._explicit_base_url is not None else os.environ.get("SEARXNG_URL", "")
        return str(raw or "").strip().rstrip("/")

    def _localhost_allowed(self) -> bool:
        if self._explicit_allow_localhost is not None:
            return bool(self._explicit_allow_localhost)
        return os.environ.get("SEARXNG_ALLOW_LOCALHOST", "").strip().lower() in ("1", "true", "yes")

    def is_configured(self) -> bool:
        base = self._get_base_url()
        if not base:
            return False
        parsed = urllib.parse.urlsplit(base)
        return parsed.scheme.lower() in ("http", "https") and bool(parsed.hostname)

    def status_summary(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "configured": self.is_configured(),
            "requires_credentials": False,
            "env_var": "SEARXNG_URL",
            "full_web_coverage": True,
            "localhost_opt_in_env": "SEARXNG_ALLOW_LOCALHOST",
        }

    def _fetch_searxng_json(self, target_url: str) -> tuple[str, int, str, Optional[str]]:
        parsed = urllib.parse.urlsplit(target_url)
        host = (parsed.hostname or "").lower()
        is_local = host in ("localhost", "127.0.0.1", "::1")

        if is_local and self._localhost_allowed():
            pool = (
                self._local_pool_factory(parsed.scheme, host, parsed.port or (443 if parsed.scheme == "https" else 80))
                if self._local_pool_factory
                else urllib3.PoolManager(retries=False)
            )
            try:
                resp = pool.request(
                    "GET",
                    target_url,
                    headers={"Accept": "application/json", "User-Agent": "MoonAI-WebSearch/2.9.2"},
                    timeout=urllib3.Timeout(connect=5.0, read=10.0),
                    redirect=False,
                    preload_content=False,
                )
                chunks: List[bytes] = []
                total = 0
                while True:
                    chunk = resp.read(16384)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > 2 * 1024 * 1024:
                        return "ERROR", resp.status, "", "SearXNG response exceeded 2 MB limit."
                    chunks.append(chunk)
                text = b"".join(chunks).decode("utf-8", errors="replace")
                if resp.status == 403:
                    return "AUTH_ERROR", 403, text, "SearXNG returned HTTP 403 (ensure `json` format is enabled in SearXNG settings.yml)."
                if resp.status == 429:
                    return "RATE_LIMITED", 429, text, "SearXNG rate-limited the request."
                if resp.status != 200:
                    return "ERROR", resp.status, text, f"SearXNG returned HTTP {resp.status}."
                return "OK", 200, text, None
            except Exception as exc:
                return "TIMEOUT" if "timeout" in str(exc).lower() else "ERROR", 0, "", str(exc)
            finally:
                try:
                    pool.clear()
                except Exception:
                    pass

        res = self.client.get(
            target_url,
            custom_headers={
                "Accept": "application/json",
                "User-Agent": "MoonAI-WebSearch/2.9.2 (+https://github.com/Prem759-0/NanoGPT)",
            },
        )
        if not res.is_success:
            err = res.error_message
            if res.status == FetchStatus.ACCESS_DENIED:
                err = "SearXNG returned HTTP 403 (verify `formats: [html, json]` in SearXNG settings.yml)."
            status_map = {
                FetchStatus.RATE_LIMITED: "RATE_LIMITED",
                FetchStatus.ACCESS_DENIED: "AUTH_ERROR",
                FetchStatus.TIMEOUT: "TIMEOUT",
            }
            return status_map.get(res.status, "ERROR"), res.status_code or 0, "", err
        return "OK", 200, res.content_text, None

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
        base = self._get_base_url()
        if not self.is_configured():
            return ProviderSearchResponse(
                provider_name=self.name,
                query=query,
                status="NOT_CONFIGURED",
                provider_scope=self.provider_scope,
                error_message="SEARXNG_URL is not configured in backend environment.",
            )

        categories = "news" if mode == "news" else ("it" if mode == "tech_version" else "general")
        params: Dict[str, str] = {
            "q": str(query or "").strip()[:400],
            "format": "json",
            "categories": categories,
            "language": "en-IN" if region_hint == "IN" else "en",
            "pageno": "1",
        }
        if freshness in ("day", "month", "year"):
            params["time_range"] = freshness
        elif freshness == "week":
            params["time_range"] = "month"

        endpoint = f"{base}/search" if not base.endswith("/search") else base
        target_url = f"{endpoint}?{urllib.parse.urlencode(params)}"
        status, code, body_text, err_msg = self._fetch_searxng_json(target_url)
        latency = (time.perf_counter() - t0) * 1000.0

        if status != "OK":
            return ProviderSearchResponse(
                provider_name=self.name,
                query=query,
                status=status,
                provider_scope=self.provider_scope,
                error_message=err_msg,
                latency_ms=latency,
            )

        try:
            payload = json.loads(body_text)
        except Exception as exc:
            return ProviderSearchResponse(
                provider_name=self.name,
                query=query,
                status="ERROR",
                provider_scope=self.provider_scope,
                error_message=f"SearXNG returned invalid JSON: {exc}",
                latency_ms=latency,
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        results: List[SearchResult] = []
        for idx, item in enumerate(payload.get("results") or []):
            raw_u = str(item.get("url") or "").strip()
            if not raw_u or not filter_safe_result_url(raw_u, allow_ssrf_check=True, socket_resolver=self.client.socket_resolver):
                continue
            canon = canonicalize_url(raw_u)
            domain = normalize_domain(urllib.parse.urlsplit(canon).hostname or "")
            profile = classify_source_domain(domain)
            clean_title, _, _ = sanitize_untrusted_text(str(item.get("title") or ""))
            clean_snip, _, _ = sanitize_untrusted_text(str(item.get("content") or ""))
            pub_raw = item.get("publishedDate") or item.get("pubdate")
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
                source_type=profile.source_type,
                metadata={"searxng_engines": item.get("engines") or ([item.get("engine")] if item.get("engine") else [])},
            ))

        return ProviderSearchResponse(
            provider_name=self.name,
            query=query,
            status="OK" if results else "NO_RESULTS",
            results=results[:max_results],
            provider_scope=self.provider_scope,
            latency_ms=latency,
        )
