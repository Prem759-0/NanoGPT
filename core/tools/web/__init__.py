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
]
