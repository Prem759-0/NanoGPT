"""
Moon AI — Search Result Canonicalization, Date Parsing, Deduplication & Ranking
Phase 2.9.2 Web Search Quality & Anti-SSRF Result Filtering.
"""
from __future__ import annotations

import email.utils
import re
import urllib.parse
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .source_registry import classify_source_domain, normalize_domain
from .ssrf_guard import SSRFSecurityError, validate_url


_TRACKING_PARAM_PREFIXES = ("utm_", "mc_", "at_", "fbclid", "gclid", "igshid", "yclid")
_TRACKING_EXACT_PARAMS = {"ref", "ref_src", "source", "ved", "usg", "ei", "si"}

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "what", "when", "where", "which", "who", "whom", "why", "how", "does", "did",
    "about", "into", "your", "have", "has", "had", "can", "could", "would",
    "should", "will", "just", "than", "then", "also", "there", "their", "they",
    "top", "latest", "recent", "today", "news", "stories", "in", "on", "of", "to",
    "a", "an", "is", "compare", "research", "depth", "search", "find",
}


def canonicalize_url(raw_url: str) -> str:
    """Strips known tracking parameters/fragments and normalizes host casing."""
    url = str(raw_url or "").strip()
    if not url:
        return ""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not host:
        return url
    port = parsed.port
    netloc = f"[{host}]" if ":" in host else host
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{netloc}:{port}"

    qs_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    filtered_qs = [
        (k, v)
        for k, v in qs_pairs
        if not k.lower().startswith(_TRACKING_PARAM_PREFIXES) and k.lower() not in _TRACKING_EXACT_PARAMS
    ]
    clean_query = urllib.parse.urlencode(filtered_qs, doseq=True)
    path = parsed.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return urllib.parse.urlunsplit((scheme, netloc, path, clean_query, ""))


def parse_publication_date(raw_date: Optional[str], now_utc: Optional[datetime] = None) -> Optional[datetime]:
    """Parses ISO-8601, RFC 2822 RSS timestamps, YYYY-MM-DD, or simple relative ages cleanly."""
    if not raw_date:
        return None
    val = str(raw_date).strip()
    if not val:
        return None
    now = now_utc or datetime.now(timezone.utc)

    # Reject clearly future dates (> 48h ahead) caused by manipulated metadata
    def _clamp_sane(dt: Optional[datetime]) -> Optional[datetime]:
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc)
        if dt_utc > now + timedelta(hours=48):
            return None
        if dt_utc.year < 1995:
            return None
        return dt_utc

    iso_candidate = val[:-1] + "+00:00" if val.endswith("Z") else val
    try:
        return _clamp_sane(datetime.fromisoformat(iso_candidate))
    except Exception:
        pass

    try:
        dt_rfc = email.utils.parsedate_to_datetime(val)
        if dt_rfc is not None:
            return _clamp_sane(dt_rfc)
    except Exception:
        pass

    ymd = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", val)
    if ymd:
        try:
            return _clamp_sane(datetime(int(ymd.group(1)), int(ymd.group(2)), int(ymd.group(3)), tzinfo=timezone.utc))
        except Exception:
            pass

    rel = re.match(r"^\s*(\d+)\s+(minute|hour|day|week|month|year)s?\s+ago\s*$", val, re.I)
    if rel:
        amt = int(rel.group(1))
        unit = rel.group(2).lower()
        mult = {"minute": 60, "hour": 3600, "day": 86400, "week": 604800, "month": 2592000, "year": 31536000}[unit]
        return _clamp_sane(now - timedelta(seconds=amt * mult))

    return None


def is_stale_for_freshness(
    pub_dt: Optional[datetime],
    freshness: Optional[str],
    now_utc: Optional[datetime] = None,
) -> bool:
    """Flags older articles when query requested fresh/recent reporting."""
    if not freshness or pub_dt is None:
        return False
    now = now_utc or datetime.now(timezone.utc)
    age_days = (now - pub_dt).total_seconds() / 86400.0
    limits = {"day": 4.0, "week": 14.0, "month": 45.0, "year": 400.0}
    max_days = limits.get(freshness)
    return bool(max_days and age_days > max_days)


def extract_query_terms(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9.+_-]{1,}", (text or "").lower())
    seen: Set[str] = set()
    out: List[str] = []
    for t in tokens:
        t_clean = t.strip(".")
        if len(t_clean) < 2 or t_clean in _STOPWORDS or t_clean in seen:
            continue
        seen.add(t_clean)
        out.append(t_clean)
    return out


def _titles_near_duplicate(title_a: str, title_b: str) -> bool:
    na = re.sub(r"[^a-z0-9\s]", " ", (title_a or "").lower()).split()
    nb = re.sub(r"[^a-z0-9\s]", " ", (title_b or "").lower()).split()
    if not na or not nb:
        return False
    sa, sb = set(na), set(nb)
    jaccard = len(sa & sb) / max(1, len(sa | sb))
    if jaccard >= 0.78:
        return True
    ratio = SequenceMatcher(None, " ".join(na), " ".join(nb)).ratio()
    return ratio >= 0.84


def filter_safe_result_url(url: str, *, allow_ssrf_check: bool = True, socket_resolver=None) -> bool:
    """Ensures every search result URL obeys http/https public SSRF rules before storage or fetching."""
    if not url:
        return False
    if not allow_ssrf_check:
        parsed = urllib.parse.urlsplit(url)
        return parsed.scheme.lower() in ("http", "https") and bool(parsed.hostname)
    try:
        validate_url(url, socket_resolver=socket_resolver)
        return True
    except SSRFSecurityError:
        return False
    except Exception:
        return False


def rank_and_deduplicate_results(
    results: Sequence,
    *,
    query: str,
    freshness: Optional[str] = None,
    preferred_types: Optional[Iterable[str]] = None,
    max_results: int = 10,
    max_per_domain: int = 2,
    now_utc: Optional[datetime] = None,
    validate_urls: bool = True,
    socket_resolver=None,
) -> List:
    """
    Canonicalizes URLs, drops unsafe/private targets, removes duplicate & near-duplicate items,
    scores relevance + freshness + authority, and preserves domain diversity.
    """
    now = now_utc or datetime.now(timezone.utc)
    q_terms = extract_query_terms(query)
    q_clean = " ".join(re.findall(r"[a-zA-Z0-9]+", (query or "").lower()))
    pref_set = set(preferred_types or ())

    by_canonical: Dict[str, object] = {}
    for item in results:
        canon = canonicalize_url(getattr(item, "canonical_url", "") or getattr(item, "url", ""))
        if not canon:
            continue
        if not filter_safe_result_url(canon, allow_ssrf_check=validate_urls, socket_resolver=socket_resolver):
            continue

        item_domain = normalize_domain(getattr(item, "domain", "") or (urllib.parse.urlsplit(canon).hostname or ""))
        profile = classify_source_domain(item_domain)
        src_type = getattr(item, "source_type", "") or profile.source_type
        if src_type == "general_web":
            src_type = profile.source_type

        title = str(getattr(item, "title", "") or "").strip()
        snippet = str(getattr(item, "snippet", "") or "").strip()
        haystack = f"{title} {snippet} {item_domain}".lower()

        if q_terms:
            matched_terms = sum(1 for t in q_terms if re.search(rf"\b{re.escape(t)}\b", haystack))
            title_hits = sum(1 for t in q_terms if re.search(rf"\b{re.escape(t)}\b", title.lower()))
            lexical_score = (matched_terms / len(q_terms)) * 0.55 + (title_hits / len(q_terms)) * 0.25
        else:
            # General/broad news queries with no specific noun constraints rely on freshness & authority
            lexical_score = 0.45

        if len(q_clean) >= 6 and q_clean in re.sub(r"[^a-z0-9\s]", " ", title.lower()):
            lexical_score += 0.20

        pub_dt = parse_publication_date(getattr(item, "publication_date", None), now_utc=now)
        stale = is_stale_for_freshness(pub_dt, freshness, now_utc=now)
        freshness_bonus = 0.0
        if pub_dt is not None:
            age_hours = max(0.0, (now - pub_dt).total_seconds() / 3600.0)
            if age_hours <= 24:
                freshness_bonus = 0.30
            elif age_hours <= 72:
                freshness_bonus = 0.22
            elif age_hours <= 7 * 24:
                freshness_bonus = 0.14
            elif age_hours <= 30 * 24:
                freshness_bonus = 0.07
            if stale:
                freshness_bonus -= 0.65
        elif freshness:
            freshness_bonus -= 0.08  # Slight penalty for undated results when freshness matters

        authority_bonus = profile.authority_weight * 0.20
        if pref_set and src_type in pref_set:
            authority_bonus += 0.14

        provider_prior = max(0.0, min(0.25, float(getattr(item, "relevance_score", 0.0) or 0.0) * 0.25))
        total_score = round(max(0.0, lexical_score + freshness_bonus + authority_bonus + provider_prior), 4)

        meta = dict(getattr(item, "metadata", {}) or {})
        meta["date_missing"] = pub_dt is None
        meta["is_stale"] = stale
        meta["publisher_name"] = profile.publisher_name
        if pub_dt is not None:
            meta["parsed_date_iso"] = pub_dt.isoformat()

        updated = item.__class__(
            title=title or item_domain or canon,
            url=getattr(item, "url", canon),
            canonical_url=canon,
            snippet=snippet,
            domain=item_domain,
            publication_date=pub_dt.strftime("%Y-%m-%d") if pub_dt else getattr(item, "publication_date", None),
            retrieval_date=getattr(item, "retrieval_date", now.isoformat()),
            provider=getattr(item, "provider", "unknown"),
            relevance_score=total_score,
            source_type=src_type,
            metadata=meta,
        )

        existing = by_canonical.get(canon)
        if existing is None:
            by_canonical[canon] = updated
        else:
            existing_providers = set(existing.metadata.get("corroborated_by", [existing.provider]))
            existing_providers.add(updated.provider)
            if updated.relevance_score > existing.relevance_score or (not existing.publication_date and updated.publication_date):
                updated.metadata["corroborated_by"] = sorted(existing_providers)
                by_canonical[canon] = updated
            else:
                existing.metadata["corroborated_by"] = sorted(existing_providers)

    ordered = sorted(
        by_canonical.values(),
        key=lambda r: (-r.relevance_score, 1 if r.metadata.get("date_missing") else 0, r.canonical_url),
    )

    # Deduplicate near-duplicate titles first, keeping highest-scoring unique stories
    unique_candidates: List = []
    for cand in ordered:
        if not any(_titles_near_duplicate(cand.title, prev.title) for prev in unique_candidates):
            unique_candidates.append(cand)

    # Round-robin across domains up to max_per_domain so no single publisher dominates
    kept: List = []
    domain_counts: Dict[str, int] = {}
    used_urls: Set[str] = set()
    for _round in range(max(1, max_per_domain)):
        for cand in unique_candidates:
            if len(kept) >= max_results:
                return kept
            if cand.canonical_url in used_urls:
                continue
            cnt = domain_counts.get(cand.domain, 0)
            if cnt <= _round and cnt < max_per_domain:
                kept.append(cand)
                used_urls.add(cand.canonical_url)
                domain_counts[cand.domain] = cnt + 1

    # Only fill remaining slots with same-domain overflow if few unique publishers matched
    if len(kept) < min(max_results, 4):
        for cand in unique_candidates:
            if len(kept) >= max_results:
                break
            if cand.canonical_url not in used_urls:
                kept.append(cand)
                used_urls.add(cand.canonical_url)

    return kept[:max_results]
