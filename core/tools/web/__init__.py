"""
Moon AI — Sovereign Web Intelligence Subsystem
Chief ML Systems Architect: Prem Gaikwad (India 🇮🇳)
Active Sovereign Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
Training Gate: AUTHORIZED_BY_PREM = False (LOCKED)

Phase 2.7 Milestone 1: Secure Networking & SSRF Defense Foundation.
"""

from .ssrf_guard import (
    SSRFSecurityError,
    MaxRedirectsExceededError,
    is_ip_allowed,
    resolve_and_validate_host,
    validate_url,
    validate_redirect,
    ValidatedURL,
)
from .client import (
    SafeHTTPClient,
    FetchResult,
    FetchStatus,
)
from .prompt_guard import (
    UNTRUSTED_SYSTEM_PREAMBLE,
    SanitizedContentResult,
    sanitize_untrusted_text,
    wrap_untrusted_content,
)
from .extractor import (
    MAX_EXTRACTED_CHARS,
    WebPageReader,
    WebReadResult,
)
from .youtube import (
    ALLOWED_YOUTUBE_HOSTS,
    MAX_TRANSCRIPT_CHARS,
    TranscriptSegment,
    YouTubeReadResult,
    YouTubeReader,
    YouTubeURLInfo,
    format_timestamp,
    parse_timedtext_xml,
    parse_youtube_url,
)
from .grounded_answer import (
    answer_from_web_result,
    answer_from_youtube_result,
)
from .intent import (
    WebRoutingDecision,
    classify_web_intent,
)
from .reddit import (
    ALLOWED_REDDIT_HOSTS,
    RedditComment,
    RedditReadResult,
    RedditReader,
    answer_from_reddit_result,
)
from .source_registry import (
    SourceProfile,
    classify_source_domain,
    normalize_domain,
)
from .ranking import (
    canonicalize_url,
    parse_publication_date,
    rank_and_deduplicate_results,
)
from .query_planner import (
    ResearchPlan,
    plan_research,
)
from .search_providers import (
    BraveSearchProvider,
    CuratedNewsRSSProvider,
    OfficialRegistrySearchProvider,
    ProviderSearchResponse,
    SearchProvider,
    SearchResult,
    SearXNGSearchProvider,
)
from .search import (
    UnifiedSearchResult,
    WebSearchEngine,
)
from .research import (
    MultiSourceResearcher,
    ResearchReport,
    ResearchSourceEvidence,
)

__all__ = [
    "SSRFSecurityError",
    "MaxRedirectsExceededError",
    "is_ip_allowed",
    "resolve_and_validate_host",
    "validate_url",
    "validate_redirect",
    "ValidatedURL",
    "SafeHTTPClient",
    "FetchResult",
    "FetchStatus",
    "UNTRUSTED_SYSTEM_PREAMBLE",
    "SanitizedContentResult",
    "sanitize_untrusted_text",
    "wrap_untrusted_content",
    "MAX_EXTRACTED_CHARS",
    "WebPageReader",
    "WebReadResult",
    "ALLOWED_YOUTUBE_HOSTS",
    "MAX_TRANSCRIPT_CHARS",
    "TranscriptSegment",
    "YouTubeReadResult",
    "YouTubeReader",
    "YouTubeURLInfo",
    "format_timestamp",
    "parse_timedtext_xml",
    "parse_youtube_url",
    "answer_from_web_result",
    "answer_from_youtube_result",
    "WebRoutingDecision",
    "classify_web_intent",
    "ALLOWED_REDDIT_HOSTS",
    "RedditComment",
    "RedditReadResult",
    "RedditReader",
    "answer_from_reddit_result",
    "SourceProfile",
    "classify_source_domain",
    "normalize_domain",
    "canonicalize_url",
    "parse_publication_date",
    "rank_and_deduplicate_results",
    "ResearchPlan",
    "plan_research",
    "ProviderSearchResponse",
    "SearchProvider",
    "SearchResult",
    "BraveSearchProvider",
    "SearXNGSearchProvider",
    "CuratedNewsRSSProvider",
    "OfficialRegistrySearchProvider",
    "UnifiedSearchResult",
    "WebSearchEngine",
    "MultiSourceResearcher",
    "ResearchReport",
    "ResearchSourceEvidence",
]
