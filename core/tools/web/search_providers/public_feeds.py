"""
Moon AI — Zero-Key Official Syndication Feeds & Public Registry Search Providers
Phase 2.9.2: Strictly documented, ToS-compliant structured APIs & RSS/Atom feeds.

Important Scope Transparency:
  - CuratedNewsRSSProvider queries a curated set of official public news RSS feeds
    (The Hindu, Indian Express, LiveMint, BBC India/World, NPR World, TechCrunch)
    plus the official HN Algolia API. It is NOT a full open-web search index.
  - OfficialRegistrySearchProvider queries official public package/release/academic
    JSON & Atom APIs (npm registry `/latest`, PyPI JSON, GitHub Releases `.atom`,
    arXiv Atom API, and Wikimedia Action API with compliant Api-User-Agent).
  - Scraping search-engine HTML SERPs is strictly prohibited.
"""
from __future__ import annotations

import concurrent.futures
import html as html_lib
import json
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..client import SafeHTTPClient
from ..prompt_guard import sanitize_untrusted_text
from ..query_planner import _KNOWN_TECH_PACKAGES
from ..ranking import canonicalize_url, extract_query_terms, filter_safe_result_url, parse_publication_date
from ..source_registry import classify_source_domain, normalize_domain
from .base import ProviderSearchResponse, SearchProvider, SearchResult


RESEARCH_USER_AGENT = "MoonAI-WebResearch/2.9.2 (+https://github.com/Prem759-0/NanoGPT; research-reader)"

_RSS_FEEDS: Dict[str, List[Tuple[str, str, str, str]]] = {
    # (feed_id, url, publisher, topic_category)
    "india": [
        ("thehindu_india", "https://www.thehindu.com/news/national/feeder/default.rss", "The Hindu", "national"),
        ("indianexpress_india", "https://indianexpress.com/section/india/feed/", "The Indian Express", "national"),
        ("livemint_news", "https://www.livemint.com/rss/news", "LiveMint", "business"),
        ("bbc_india", "https://feeds.bbci.co.uk/news/world/asia/india/rss.xml", "BBC News India", "national"),
    ],
    "world": [
        ("bbc_world", "https://feeds.bbci.co.uk/news/world/rss.xml", "BBC World", "world"),
        ("npr_world", "https://feeds.npr.org/1004/rss.xml", "NPR World", "world"),
    ],
    "tech": [
        ("techcrunch", "https://techcrunch.com/feed/", "TechCrunch", "technology"),
    ],
}

_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_DC_DATE_TAG = "{http://purl.org/dc/elements/1.1/}date"


def _strip_html(raw: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", html_lib.unescape(raw or ""))
    return " ".join(no_tags.split()).strip()


def _parse_rss_or_atom(xml_text: str, *, publisher: str, category: str, now_iso: str, socket_resolver=None) -> List[SearchResult]:
    raw = (xml_text or "").strip()
    if not raw:
        return []
    head_low = raw[:512].lower()
    if "<!doctype" in head_low or "<!entity" in head_low:
        return []
    try:
        root = ET.fromstring(raw)
    except Exception:
        return []

    items: List[SearchResult] = []
    # RSS 2.0 <item>
    for idx, node in enumerate(root.findall(".//item")[:25]):
        link = (node.findtext("link") or "").strip()
        if not link or not filter_safe_result_url(link, allow_ssrf_check=True, socket_resolver=socket_resolver):
            continue
        title, _, _ = sanitize_untrusted_text(_strip_html(node.findtext("title") or ""))
        desc, _, _ = sanitize_untrusted_text(_strip_html(node.findtext("description") or ""))
        pub_raw = (node.findtext("pubDate") or node.findtext(_DC_DATE_TAG) or "").strip() or None
        pub_dt = parse_publication_date(pub_raw)
        canon = canonicalize_url(link)
        dom = normalize_domain(urllib.parse.urlsplit(canon).hostname or "")
        prof = classify_source_domain(dom)
        if title:
            items.append(SearchResult(
                title=title,
                url=link,
                canonical_url=canon,
                snippet=desc[:420],
                domain=dom,
                publication_date=pub_dt.strftime("%Y-%m-%d") if pub_dt else pub_raw,
                retrieval_date=now_iso,
                provider="curated_public_rss",
                relevance_score=max(0.25, 0.85 - idx * 0.02),
                source_type=prof.source_type,
                metadata={"publisher": publisher, "topic_category": category, "provider_scope": "curated_public_feeds"},
            ))

    # Atom <entry>
    if not items:
        for idx, entry in enumerate(root.findall(f".//{_ATOM_NS}entry")[:25]):
            link_el = entry.find(f"{_ATOM_NS}link[@rel='alternate']") or entry.find(f"{_ATOM_NS}link")
            link = str(link_el.attrib.get("href", "") if link_el is not None else "").strip()
            if not link or not filter_safe_result_url(link, allow_ssrf_check=True, socket_resolver=socket_resolver):
                continue
            title, _, _ = sanitize_untrusted_text(_strip_html(entry.findtext(f"{_ATOM_NS}title") or ""))
            desc, _, _ = sanitize_untrusted_text(_strip_html(entry.findtext(f"{_ATOM_NS}summary") or entry.findtext(f"{_ATOM_NS}content") or ""))
            pub_raw = (entry.findtext(f"{_ATOM_NS}updated") or entry.findtext(f"{_ATOM_NS}published") or "").strip() or None
            pub_dt = parse_publication_date(pub_raw)
            canon = canonicalize_url(link)
            dom = normalize_domain(urllib.parse.urlsplit(canon).hostname or "")
            prof = classify_source_domain(dom)
            if title:
                items.append(SearchResult(
                    title=title,
                    url=link,
                    canonical_url=canon,
                    snippet=desc[:420],
                    domain=dom,
                    publication_date=pub_dt.strftime("%Y-%m-%d") if pub_dt else pub_raw,
                    retrieval_date=now_iso,
                    provider="curated_public_rss",
                    relevance_score=max(0.25, 0.85 - idx * 0.02),
                    source_type=prof.source_type,
                    metadata={"publisher": publisher, "topic_category": category, "provider_scope": "curated_public_feeds"},
                ))
    return items


class CuratedNewsRSSProvider(SearchProvider):
    """Official RSS feeds + HN Algolia public JSON API for news and recent tech/AI coverage."""

    name = "curated_public_rss"
    requires_credentials = False
    is_full_web = False
    provider_scope = "curated_public_feeds"

    def __init__(self, client: Optional[SafeHTTPClient] = None) -> None:
        self.client = client or SafeHTTPClient(
            connect_timeout=4.0,
            read_timeout=8.0,
            max_response_size=2 * 1024 * 1024,
            max_redirects=2,
        )

    def is_configured(self) -> bool:
        return os.environ.get("MOON_DISABLE_PUBLIC_FEEDS", "").strip().lower() not in ("1", "true", "yes")

    def status_summary(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "configured": self.is_configured(),
            "requires_credentials": False,
            "full_web_coverage": False,
            "provider_scope": self.provider_scope,
            "notes": "Searches curated official India/World/Tech RSS feeds and HN Algolia JSON only.",
        }

    def _select_feeds(self, query: str, region_hint: Optional[str], mode: str) -> List[Tuple[str, str, str, str]]:
        low = (query or "").lower()
        selected: List[Tuple[str, str, str, str]] = []
        if region_hint == "IN" or "india" in low:
            selected.extend(_RSS_FEEDS["india"])
            if any(w in low for w in ("world", "international", "global")):
                selected.extend(_RSS_FEEDS["world"])
        elif any(w in low for w in ("ai", "tech", "software", "openai", "anthropic", "google", "microsoft", "apple", "nvidia", "react")):
            selected.extend(_RSS_FEEDS["tech"])
            if mode == "news" or "world" in low:
                selected.extend(_RSS_FEEDS["world"][:1])
        else:
            selected.extend(_RSS_FEEDS["world"])
            selected.extend(_RSS_FEEDS["tech"])
            selected.extend(_RSS_FEEDS["india"][:2])
        return selected

    def _fetch_hn_algolia(self, query: str, now_iso: str) -> List[SearchResult]:
        terms = extract_query_terms(query)
        q_clean = " ".join(terms[:6]) or (query or "")[:120]
        url = f"https://hn.algolia.com/api/v1/search_by_date?{urllib.parse.urlencode({'query': q_clean, 'tags': 'story', 'hitsPerPage': 8})}"
        res = self.client.get(url, custom_headers={"User-Agent": RESEARCH_USER_AGENT, "Accept": "application/json"})
        if not res.is_success:
            return []
        try:
            data = json.loads(res.content_text)
        except Exception:
            return []
        out: List[SearchResult] = []
        for idx, hit in enumerate(data.get("hits") or []):
            target_url = str(hit.get("url") or "").strip()
            if not target_url:
                obj_id = hit.get("objectID")
                if obj_id:
                    target_url = f"https://news.ycombinator.com/item?id={obj_id}"
            if not target_url or not filter_safe_result_url(target_url, allow_ssrf_check=True, socket_resolver=self.client.socket_resolver):
                continue
            canon = canonicalize_url(target_url)
            dom = normalize_domain(urllib.parse.urlsplit(canon).hostname or "")
            prof = classify_source_domain(dom)
            title, _, _ = sanitize_untrusted_text(str(hit.get("title") or ""))
            story_txt = str(hit.get("story_text") or "").strip()
            snippet = _strip_html(story_txt)[:360] if story_txt else f"Submitted to Hacker News (points={hit.get('points', 0)}, comments={hit.get('num_comments', 0)})."
            pub_dt = parse_publication_date(hit.get("created_at"))
            if title:
                out.append(SearchResult(
                    title=title,
                    url=target_url,
                    canonical_url=canon,
                    snippet=snippet,
                    domain=dom,
                    publication_date=pub_dt.strftime("%Y-%m-%d") if pub_dt else hit.get("created_at"),
                    retrieval_date=now_iso,
                    provider="hn_algolia_api",
                    relevance_score=max(0.2, 0.80 - idx * 0.04),
                    source_type=prof.source_type,
                    metadata={"topic_category": "technology", "provider_scope": "curated_public_feeds", "hn_points": hit.get("points", 0)},
                ))
        return out

    def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        freshness: Optional[str] = None,
        region_hint: Optional[str] = None,
        mode: str = "general_search",
        cancel_check=None,
    ) -> ProviderSearchResponse:
        if not self.is_configured():
            return ProviderSearchResponse(provider_name=self.name, query=query, status="NOT_CONFIGURED", provider_scope=self.provider_scope)
        if cancel_check and cancel_check():
            return ProviderSearchResponse(provider_name=self.name, query=query, status="NO_RESULTS", provider_scope=self.provider_scope)

        now_iso = datetime.now(timezone.utc).isoformat()
        feeds = self._select_feeds(query, region_hint, mode)
        low = (query or "").lower()
        q_terms = [t for t in extract_query_terms(query) if t not in {"india", "indian", "world", "global", "headlines", "developments", "company", "companies", "announcements"}]
        is_broad_news = mode == "news" and len(q_terms) == 0

        results: List[SearchResult] = []
        cancelled = False
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        futures = {
            executor.submit(
                self.client.get,
                url,
                custom_headers={"User-Agent": RESEARCH_USER_AGENT, "Accept": "application/rss+xml, application/xml, text/xml"},
            ): (fid, pub, cat)
            for fid, url, pub, cat in feeds
        }
        pending = set(futures.keys())
        try:
            import time as _time
            deadline = _time.perf_counter() + 14.0
            while pending:
                if cancel_check and cancel_check():
                    cancelled = True
                    break
                left = deadline - _time.perf_counter()
                if left <= 0:
                    break
                done, pending = concurrent.futures.wait(
                    pending,
                    timeout=min(0.15, left),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    fid, pub, cat = futures[fut]
                    try:
                        f_res = fut.result()
                    except Exception:
                        continue
                    if f_res.is_success:
                        parsed_feed_items = _parse_rss_or_atom(
                            f_res.content_text,
                            publisher=pub,
                            category=cat,
                            now_iso=now_iso,
                            socket_resolver=self.client.socket_resolver,
                        )
                        # Keep bounded diverse slice per feed so fastest HTTP response never starves others
                        results.extend(parsed_feed_items[:8])
        finally:
            for pf in pending:
                pf.cancel()
            executor.shutdown(wait=not (cancelled or bool(pending)), cancel_futures=True)

        if any(w in low for w in ("ai", "tech", "software", "framework", "react", "next", "python", "openai", "anthropic", "google", "nvidia", "model", "benchmark")):
            results.extend(self._fetch_hn_algolia(query, now_iso))

        # Apply strict relevance gating unless broad general news headlines were asked
        if not is_broad_news and q_terms:
            filtered: List[SearchResult] = []
            min_hits = 1 if len(q_terms) <= 2 else 2
            for item in results:
                hay = f"{item.title} {item.snippet}".lower()
                hits = sum(1 for t in q_terms if re.search(rf"\b{re.escape(t)}\b", hay))
                if hits >= min_hits or (len(q_terms) == 1 and q_terms[0] in hay):
                    item.relevance_score = round(min(1.0, 0.4 + hits * 0.2), 4)
                    filtered.append(item)
            results = filtered

        return ProviderSearchResponse(
            provider_name=self.name,
            query=query,
            status="OK" if results else "NO_RESULTS",
            results=results[: max(max_results, 32)],
            provider_scope=self.provider_scope,
            error_message=None if results else "Curated news feeds returned no matching items for this query.",
        )


class OfficialRegistrySearchProvider(SearchProvider):
    """Queries npm Registry /latest, PyPI JSON, GitHub Releases Atom, arXiv Atom, and Wikimedia Action API."""

    name = "official_registries"
    requires_credentials = False
    is_full_web = False
    provider_scope = "official_registries"

    def __init__(self, client: Optional[SafeHTTPClient] = None) -> None:
        self.client = client or SafeHTTPClient(
            connect_timeout=4.0,
            read_timeout=8.0,
            max_response_size=2 * 1024 * 1024,
            max_redirects=2,
        )

    def is_configured(self) -> bool:
        return os.environ.get("MOON_DISABLE_PUBLIC_FEEDS", "").strip().lower() not in ("1", "true", "yes")

    def status_summary(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "configured": self.is_configured(),
            "requires_credentials": False,
            "full_web_coverage": False,
            "provider_scope": self.provider_scope,
            "notes": "Official software package/release APIs (npm, PyPI, GitHub Releases), arXiv, and Wikimedia Action API.",
        }

    def _query_package_and_github(self, token: str, now_iso: str) -> List[SearchResult]:
        spec = _KNOWN_TECH_PACKAGES.get(token.lower())
        if not spec:
            return []
        eco, pkg, gh_repo = spec
        out: List[SearchResult] = []

        if eco == "npm":
            enc_pkg = urllib.parse.quote(pkg, safe="@/")
            npm_url = f"https://registry.npmjs.org/{enc_pkg}/latest"
            res = self.client.get(npm_url, custom_headers={"User-Agent": RESEARCH_USER_AGENT, "Accept": "application/json"})
            if res.is_success:
                try:
                    data = json.loads(res.content_text)
                    ver = str(data.get("version") or "").strip()
                    home = str(data.get("homepage") or f"https://www.npmjs.com/package/{pkg}").strip()
                    desc = str(data.get("description") or "").strip()
                    if ver:
                        canon = f"https://www.npmjs.com/package/{pkg}"
                        out.append(SearchResult(
                            title=f"{pkg} latest stable npm release: v{ver}",
                            url=canon,
                            canonical_url=canon,
                            snippet=f"npm registry reports latest stable version `{ver}` for package `{pkg}`. {desc}".strip(),
                            domain="npmjs.com",
                            publication_date=None,
                            retrieval_date=now_iso,
                            provider="npm_registry_api",
                            relevance_score=0.98,
                            source_type="tech_registry",
                            metadata={"package": pkg, "version": ver, "homepage": home, "provider_scope": self.provider_scope},
                        ))
                except Exception:
                    pass
        elif eco == "pypi":
            pypi_url = f"https://pypi.org/pypi/{urllib.parse.quote(pkg)}/json"
            res = self.client.get(pypi_url, custom_headers={"User-Agent": RESEARCH_USER_AGENT, "Accept": "application/json"})
            if res.is_success:
                try:
                    data = json.loads(res.content_text)
                    info = data.get("info") or {}
                    ver = str(info.get("version") or "").strip()
                    rel_files = (data.get("releases") or {}).get(ver) or []
                    pub_raw = rel_files[0].get("upload_time_iso_8601") if rel_files and isinstance(rel_files[0], dict) else None
                    pub_dt = parse_publication_date(pub_raw)
                    if ver:
                        canon = f"https://pypi.org/project/{pkg}/"
                        out.append(SearchResult(
                            title=f"{pkg} latest PyPI release: v{ver}",
                            url=canon,
                            canonical_url=canon,
                            snippet=f"PyPI reports latest release `{ver}` for `{pkg}`: {str(info.get('summary') or '').strip()}",
                            domain="pypi.org",
                            publication_date=pub_dt.strftime("%Y-%m-%d") if pub_dt else pub_raw,
                            retrieval_date=now_iso,
                            provider="pypi_json_api",
                            relevance_score=0.98,
                            source_type="tech_registry",
                            metadata={"package": pkg, "version": ver, "provider_scope": self.provider_scope},
                        ))
                except Exception:
                    pass

        if gh_repo:
            atom_url = f"https://github.com/{gh_repo}/releases.atom"
            gh_res = self.client.get(atom_url, custom_headers={"User-Agent": RESEARCH_USER_AGENT, "Accept": "application/atom+xml, application/xml"})
            if gh_res.is_success:
                gh_items = _parse_rss_or_atom(
                    gh_res.content_text,
                    publisher=f"GitHub ({gh_repo})",
                    category="technology",
                    now_iso=now_iso,
                    socket_resolver=self.client.socket_resolver,
                )
                for item in gh_items[:2]:
                    item.provider = "github_releases_atom"
                    item.source_type = "official_docs"
                    item.relevance_score = 0.96
                    item.metadata["provider_scope"] = self.provider_scope
                    out.append(item)
        return out

    def _query_arxiv(self, query: str, now_iso: str) -> List[SearchResult]:
        terms = extract_query_terms(query)
        if not terms:
            return []
        search_q = " AND ".join(f"all:{t}" for t in terms[:4])
        url = f"https://export.arxiv.org/api/query?{urllib.parse.urlencode({'search_query': search_q, 'sortBy': 'submittedDate', 'sortOrder': 'descending', 'max_results': 5})}"
        res = self.client.get(url, custom_headers={"User-Agent": RESEARCH_USER_AGENT, "Accept": "application/atom+xml"})
        if not res.is_success:
            return []
        items = _parse_rss_or_atom(
            res.content_text,
            publisher="arXiv",
            category="science",
            now_iso=now_iso,
            socket_resolver=self.client.socket_resolver,
        )
        for item in items:
            item.provider = "arxiv_api"
            item.source_type = "academic"
            item.metadata["provider_scope"] = self.provider_scope
        return items

    def _query_wikipedia(self, query: str, now_iso: str) -> List[SearchResult]:
        terms = extract_query_terms(query)
        if not terms:
            return []
        q_str = " ".join(terms[:6])
        url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({
                "action": "query",
                "list": "search",
                "srsearch": q_str,
                "srlimit": 3,
                "format": "json",
            })
        )
        res = self.client.get(
            url,
            custom_headers={
                "User-Agent": RESEARCH_USER_AGENT,
                "Api-User-Agent": RESEARCH_USER_AGENT,
                "Accept": "application/json",
            },
        )
        if not res.is_success:
            return []
        try:
            payload = json.loads(res.content_text)
        except Exception:
            return []
        out: List[SearchResult] = []
        for idx, hit in enumerate(((payload.get("query") or {}).get("search") or [])):
            title = str(hit.get("title") or "").strip()
            if not title:
                continue
            slug = urllib.parse.quote(title.replace(" ", "_"))
            wiki_url = f"https://en.wikipedia.org/wiki/{slug}"
            snip, _, _ = sanitize_untrusted_text(_strip_html(str(hit.get("snippet") or "")))
            pub_dt = parse_publication_date(hit.get("timestamp"))
            out.append(SearchResult(
                title=f"{title} — Wikipedia",
                url=wiki_url,
                canonical_url=wiki_url,
                snippet=snip,
                domain="en.wikipedia.org",
                publication_date=pub_dt.strftime("%Y-%m-%d") if pub_dt else None,
                retrieval_date=now_iso,
                provider="wikimedia_action_api",
                relevance_score=max(0.2, 0.72 - idx * 0.08),
                source_type="reference_wiki",
                metadata={"provider_scope": self.provider_scope},
            ))
        return out

    def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        freshness: Optional[str] = None,
        region_hint: Optional[str] = None,
        mode: str = "general_search",
    ) -> ProviderSearchResponse:
        if not self.is_configured():
            return ProviderSearchResponse(provider_name=self.name, query=query, status="NOT_CONFIGURED", provider_scope=self.provider_scope)

        now_iso = datetime.now(timezone.utc).isoformat()
        low = (query or "").lower()
        results: List[SearchResult] = []

        # 1. Exact software package / framework release queries
        for tok in re.findall(r"[a-zA-Z0-9.+_-]+", low):
            if tok in _KNOWN_TECH_PACKAGES:
                results.extend(self._query_package_and_github(tok, now_iso))

        # 2. Recent scientific / AI research papers
        if any(w in low for w in ("scientific", "research paper", "arxiv", "paper", "study", "ai developments", "ai research")):
            results.extend(self._query_arxiv(query, now_iso))

        # 3. Reference Wikipedia ONLY for non-news encyclopedic lookups when explicitly helpful
        if not results and freshness != "day" and mode not in ("news", "product_comparison"):
            wiki_hits = self._query_wikipedia(query, now_iso)
            q_terms = extract_query_terms(query)
            for wh in wiki_hits:
                if q_terms and any(t in wh.title.lower() for t in q_terms):
                    results.append(wh)

        return ProviderSearchResponse(
            provider_name=self.name,
            query=query,
            status="OK" if results else "NO_RESULTS",
            results=results[:max_results],
            provider_scope=self.provider_scope,
        )
