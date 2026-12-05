"""
Moon AI — Sovereign YouTube Transcript & Metadata Provider
Phase 2.9.1 Module 3 Vertical Slice: YouTube Content Reader.

Dependency & Security Evaluation:
  - Routes 100% of HTTP requests (watch HTML, InnerTube ANDROID player JSON, and
    TimedText XML captions) through `SafeHTTPClient` (SSRF CIDR blocks, DNS pinning,
    TLS verification, 2 MB streaming limit, isolated from system proxies).
  - Never downloads entire video/audio streams and never shells out to external binaries.
  - Never bypasses login walls, private/age restrictions, or copyright/DRM barriers.
  - Evaluates manual vs auto-generated captions, multiple languages, and timestamps.
"""
from __future__ import annotations

import html as html_lib
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .client import DEFAULT_ALLOWED_CONTENT_TYPES, FetchStatus, SafeHTTPClient
from .prompt_guard import sanitize_untrusted_text, wrap_untrusted_content


MAX_TRANSCRIPT_CHARS = 32000

ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
    "youtu.be",
}

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_TIMESTAMP_TOKEN_RE = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?$", re.I)


def format_timestamp(seconds: float) -> str:
    """Formats non-negative seconds into MM:SS or HH:MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _parse_timestamp_param(raw: Optional[str]) -> Optional[int]:
    if not raw:
        return None
    val = str(raw).strip()
    if val.isdigit():
        return int(val)
    m = _TIMESTAMP_TOKEN_RE.match(val)
    if not m or not any(m.groups()):
        return None
    h = int(m.group(1) or 0)
    mins = int(m.group(2) or 0)
    secs = int(m.group(3) or 0)
    return h * 3600 + mins * 60 + secs


@dataclass(frozen=True)
class YouTubeURLInfo:
    """Parsed metadata from a YouTube URL."""
    original_url: str
    canonical_watch_url: str
    video_id: str
    url_kind: str  # 'watch', 'short_link', 'shorts', 'embed', 'live'
    start_seconds: Optional[int] = None


def parse_youtube_url(url: str) -> YouTubeURLInfo:
    """
    Validates and extracts canonical video ID and optional timestamp from supported
    YouTube URL formats (`watch?v=`, `youtu.be/`, `shorts/`, `embed/`, `live/`).
    Rejects non-HTTP(S) URLs, embedded credentials, non-YouTube domains, and bad IDs.
    """
    raw = str(url or "").strip()
    if not raw or any(c.isspace() for c in raw):
        raise ValueError("Invalid or empty YouTube URL.")
    parsed = urllib.parse.urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme '{parsed.scheme}'; only http/https allowed.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are prohibited.")

    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_YOUTUBE_HOSTS:
        raise ValueError(f"Host '{host}' is not an allowed YouTube domain.")

    path_parts = [p for p in parsed.path.split("/") if p]
    qs = urllib.parse.parse_qs(parsed.query)
    frag_qs = urllib.parse.parse_qs(parsed.fragment) if parsed.fragment else {}

    video_id: Optional[str] = None
    url_kind = "watch"

    if host == "youtu.be":
        if path_parts:
            video_id = path_parts[0]
            url_kind = "short_link"
    elif path_parts and path_parts[0] == "watch":
        v_vals = qs.get("v")
        if v_vals:
            video_id = v_vals[0]
            url_kind = "watch"
    elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "embed", "live", "v"):
        video_id = path_parts[1]
        url_kind = path_parts[0]

    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise ValueError("Could not extract a valid 11-character YouTube video ID from URL.")

    raw_t = (qs.get("t") or qs.get("start") or frag_qs.get("t") or [None])[0]
    start_sec = _parse_timestamp_param(raw_t)
    canonical = f"https://www.youtube.com/watch?v={video_id}"
    return YouTubeURLInfo(
        original_url=raw,
        canonical_watch_url=canonical,
        video_id=video_id,
        url_kind=url_kind,
        start_seconds=start_sec,
    )


def _extract_balanced_json_object(text: str, anchor: str) -> Optional[Dict[str, Any]]:
    """Finds `anchor = { ... }` in HTML and parses balanced JSON safely."""
    idx = text.find(anchor)
    if idx == -1:
        return None
    brace_start = text.find("{", idx + len(anchor))
    if brace_start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for pos in range(brace_start, min(len(text), brace_start + 900_000)):
        ch = text[pos]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[brace_start:pos + 1]
                try:
                    obj = json.loads(candidate)
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


@dataclass(frozen=True)
class TranscriptSegment:
    """Single timestamped YouTube caption segment."""
    start_sec: float
    duration_sec: float
    timestamp: str
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_sec": round(self.start_sec, 2),
            "duration_sec": round(self.duration_sec, 2),
            "timestamp": self.timestamp,
            "text": self.text,
        }


def parse_timedtext_xml(xml_text: str) -> List[TranscriptSegment]:
    """
    Parses YouTube TimedText format=3 (`<timedtext><p t="..." d="...">`) and legacy
    `<transcript><text start="..." dur="...">` XML into ordered timestamped segments.
    Rejects XML DOCTYPE / ENTITY declarations to defend against XML entity attacks.
    """
    raw = str(xml_text or "").strip()
    if not raw:
        return []
    low_head = raw[:512].lower()
    if "<!doctype" in low_head or "<!entity" in low_head:
        raise ValueError("Malicious XML DOCTYPE/ENTITY declaration rejected in caption payload.")

    root = ET.fromstring(raw)
    segments: List[TranscriptSegment] = []

    p_nodes = list(root.iter("p"))
    if p_nodes:
        for p in p_nodes:
            raw_line = " ".join("".join(p.itertext()).split())
            clean_line = html_lib.unescape(raw_line).strip()
            if not clean_line:
                continue
            sanitized, _, _ = sanitize_untrusted_text(clean_line)
            if not sanitized:
                continue
            start_ms = float(p.attrib.get("t", "0") or 0)
            dur_ms = float(p.attrib.get("d", "0") or 0)
            start_s = max(0.0, start_ms / 1000.0)
            dur_s = max(0.0, dur_ms / 1000.0)
            segments.append(TranscriptSegment(
                start_sec=start_s,
                duration_sec=dur_s,
                timestamp=format_timestamp(start_s),
                text=sanitized,
            ))
        return segments

    for node in root.iter("text"):
        raw_line = " ".join("".join(node.itertext()).split())
        clean_line = html_lib.unescape(raw_line).strip()
        if not clean_line:
            continue
        sanitized, _, _ = sanitize_untrusted_text(clean_line)
        if not sanitized:
            continue
        start_s = max(0.0, float(node.attrib.get("start", "0") or 0))
        dur_s = max(0.0, float(node.attrib.get("dur", "0") or 0))
        segments.append(TranscriptSegment(
            start_sec=start_s,
            duration_sec=dur_s,
            timestamp=format_timestamp(start_s),
            text=sanitized,
        ))
    return segments


def _select_caption_track(
    tracks: List[Dict[str, Any]],
    preferred_language: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
    """
    Selects the best caption track matching `preferred_language` (or English/default),
    preferring human-authored manual captions over ASR auto-generated tracks.
    Returns (selected_track, translation_tlang_or_None, is_translated).
    """
    if not tracks:
        return None, None, False

    def _track_score(tr: Dict[str, Any], lang_pref: Optional[str]) -> Tuple[int, int]:
        code = str(tr.get("languageCode") or "").lower()
        is_manual = 1 if tr.get("kind") != "asr" else 0
        if lang_pref:
            p = lang_pref.lower()
            if code == p:
                return (3, is_manual)
            if code.startswith(p + "-") or p.startswith(code + "-"):
                return (2, is_manual)
            return (0, is_manual)
        if code == "en":
            return (3, is_manual)
        if code.startswith("en-"):
            return (2, is_manual)
        return (1, is_manual)

    if preferred_language:
        best = max(tracks, key=lambda t: _track_score(t, preferred_language))
        score, _ = _track_score(best, preferred_language)
        if score >= 2:
            return best, None, False
        # Otherwise check translatable original track
        translatable = [t for t in tracks if t.get("isTranslatable")]
        if translatable:
            base_best = max(translatable, key=lambda t: _track_score(t, None))
            return base_best, preferred_language, True
        return None, None, False

    best = max(tracks, key=lambda t: _track_score(t, None))
    return best, None, False


@dataclass
class YouTubeReadResult:
    """Structured result for Moon Web YouTube Transcript & Metadata Reader."""
    source_url: str
    canonical_url: str
    video_id: str
    url_kind: str
    title: str
    channel: Optional[str]
    duration_seconds: Optional[int]
    start_seconds: Optional[int]
    transcript_text: str
    segments: List[TranscriptSegment]
    available_languages: List[Dict[str, Any]]
    selected_language: Optional[str]
    original_language: Optional[str]
    is_auto_generated: Optional[bool]
    is_translated: bool
    is_incomplete: bool
    truncated: bool
    status: str
    retrieval_method: str
    accessed_at_utc: str
    warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    untrusted_content_wrapped: str = ""
    injection_warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_accessible(self) -> bool:
        return self.status == "ACCESSIBLE" and len(self.segments) > 0


class YouTubeReader:
    """SSRF-safe YouTube metadata and transcript reader without full video download."""

    def __init__(
        self,
        client: Optional[SafeHTTPClient] = None,
        max_transcript_chars: int = MAX_TRANSCRIPT_CHARS,
    ) -> None:
        self.client = client or SafeHTTPClient(
            connect_timeout=5.0,
            read_timeout=10.0,
            max_response_size=2 * 1024 * 1024,
            max_redirects=3,
            allowed_content_types=DEFAULT_ALLOWED_CONTENT_TYPES,
        )
        self.max_transcript_chars = int(max_transcript_chars)

    def read_video(
        self,
        url: str,
        preferred_language: Optional[str] = None,
    ) -> YouTubeReadResult:
        accessed_at = datetime.now(timezone.utc).isoformat()
        clean_url = str(url or "").strip()

        try:
            url_info = parse_youtube_url(clean_url)
        except ValueError as exc:
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=clean_url,
                video_id="",
                url_kind="invalid",
                title="",
                channel=None,
                duration_seconds=None,
                start_seconds=None,
                transcript_text="",
                segments=[],
                available_languages=[],
                selected_language=None,
                original_language=None,
                is_auto_generated=None,
                is_translated=False,
                is_incomplete=True,
                truncated=False,
                status="INVALID_YOUTUBE_URL",
                retrieval_method="youtube_url_parser",
                accessed_at_utc=accessed_at,
                error_message=str(exc),
                metadata={"transcript_only": True, "visual_frames_watched": False},
            )

        watch_res = self.client.get(url_info.canonical_watch_url)
        if not watch_res.is_success:
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=url_info.canonical_watch_url,
                video_id=url_info.video_id,
                url_kind=url_info.url_kind,
                title="",
                channel=None,
                duration_seconds=None,
                start_seconds=url_info.start_seconds,
                transcript_text="",
                segments=[],
                available_languages=[],
                selected_language=None,
                original_language=None,
                is_auto_generated=None,
                is_translated=False,
                is_incomplete=True,
                truncated=False,
                status=watch_res.status.value,
                retrieval_method="safe_http_youtube_watch",
                accessed_at_utc=accessed_at,
                warnings=[watch_res.error_message] if watch_res.error_message else [],
                error_message=watch_res.error_message or f"YouTube watch page returned {watch_res.status.value}.",
                metadata={"transcript_only": True, "visual_frames_watched": False},
            )

        html_player = _extract_balanced_json_object(watch_res.content_text, "ytInitialPlayerResponse")
        api_key_match = re.search(r'"INNERTUBE_API_KEY":\s*"([a-zA-Z0-9_-]+)"', watch_res.content_text)

        player_data = html_player or {}
        retrieval_method = "safe_http_youtube_watch_player"

        if api_key_match:
            innertube_url = f"https://www.youtube.com/youtubei/v1/player?key={api_key_match.group(1)}"
            it_res = self.client.post_json(
                innertube_url,
                {
                    "context": {
                        "client": {
                            "clientName": "ANDROID",
                            "clientVersion": "20.10.38",
                        }
                    },
                    "videoId": url_info.video_id,
                },
                custom_headers={
                    "User-Agent": "com.google.android.youtube/20.10.38 (Linux; U; Android 14)",
                },
            )
            if it_res.is_success:
                try:
                    it_json = json.loads(it_res.content_text)
                    if isinstance(it_json, dict) and (it_json.get("captions") or it_json.get("videoDetails") or it_json.get("playabilityStatus")):
                        player_data = it_json
                        retrieval_method = "safe_http_youtube_innertube_android"
                except Exception:
                    pass

        video_details = player_data.get("videoDetails") or (html_player or {}).get("videoDetails") or {}
        title = str(video_details.get("title") or "").strip()
        channel = str(video_details.get("author") or "").strip() or None
        raw_len = video_details.get("lengthSeconds")
        duration_sec = int(raw_len) if str(raw_len or "").isdigit() else None
        short_desc = str(video_details.get("shortDescription") or "").strip()

        playability = player_data.get("playabilityStatus") or {}
        play_status = str(playability.get("status") or "").upper()
        play_reason = str(playability.get("reason") or "").strip()

        if play_status in ("LOGIN_REQUIRED", "AGE_CHECK_REQUIRED"):
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=url_info.canonical_watch_url,
                video_id=url_info.video_id,
                url_kind=url_info.url_kind,
                title=title,
                channel=channel,
                duration_seconds=duration_sec,
                start_seconds=url_info.start_seconds,
                transcript_text="",
                segments=[],
                available_languages=[],
                selected_language=None,
                original_language=None,
                is_auto_generated=None,
                is_translated=False,
                is_incomplete=True,
                truncated=False,
                status="LOGIN_REQUIRED",
                retrieval_method=retrieval_method,
                accessed_at_utc=accessed_at,
                error_message=play_reason or "Video requires sign-in or age verification; Moon never bypasses access controls.",
                metadata={"playability_status": play_status, "transcript_only": True, "visual_frames_watched": False},
            )
        if play_status in ("ERROR", "UNPLAYABLE", "CONTENT_CHECK_REQUIRED"):
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=url_info.canonical_watch_url,
                video_id=url_info.video_id,
                url_kind=url_info.url_kind,
                title=title,
                channel=channel,
                duration_seconds=duration_sec,
                start_seconds=url_info.start_seconds,
                transcript_text="",
                segments=[],
                available_languages=[],
                selected_language=None,
                original_language=None,
                is_auto_generated=None,
                is_translated=False,
                is_incomplete=True,
                truncated=False,
                status="ACCESS_DENIED" if "private" in play_reason.lower() or "blocked" in play_reason.lower() else "UNAVAILABLE",
                retrieval_method=retrieval_method,
                accessed_at_utc=accessed_at,
                error_message=play_reason or f"YouTube reported video status '{play_status}'.",
                metadata={"playability_status": play_status, "transcript_only": True, "visual_frames_watched": False},
            )

        captions_renderer = (player_data.get("captions") or {}).get("playerCaptionsTracklistRenderer") or {}
        tracks = list(captions_renderer.get("captionTracks") or [])

        available_languages: List[Dict[str, Any]] = []
        for tr in tracks:
            name_obj = tr.get("name") or {}
            label = name_obj.get("simpleText") or (
                (name_obj.get("runs") or [{}])[0].get("text") if isinstance(name_obj.get("runs"), list) else None
            )
            available_languages.append({
                "language_code": tr.get("languageCode", ""),
                "name": str(label or tr.get("languageCode", "")),
                "is_auto_generated": tr.get("kind") == "asr",
                "is_translatable": bool(tr.get("isTranslatable", False)),
            })

        if not tracks:
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=url_info.canonical_watch_url,
                video_id=url_info.video_id,
                url_kind=url_info.url_kind,
                title=title,
                channel=channel,
                duration_seconds=duration_sec,
                start_seconds=url_info.start_seconds,
                transcript_text="",
                segments=[],
                available_languages=[],
                selected_language=None,
                original_language=None,
                is_auto_generated=None,
                is_translated=False,
                is_incomplete=True,
                truncated=False,
                status="TRANSCRIPT_UNAVAILABLE",
                retrieval_method=retrieval_method,
                accessed_at_utc=accessed_at,
                warnings=["No captions/subtitles are published or accessible for this video."],
                error_message="Captions are disabled or unavailable for this YouTube video.",
                metadata={"short_description": short_desc[:500] if short_desc else None, "transcript_only": True, "visual_frames_watched": False},
            )

        selected_track, tlang, is_translated = _select_caption_track(tracks, preferred_language=preferred_language)
        if selected_track is None:
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=url_info.canonical_watch_url,
                video_id=url_info.video_id,
                url_kind=url_info.url_kind,
                title=title,
                channel=channel,
                duration_seconds=duration_sec,
                start_seconds=url_info.start_seconds,
                transcript_text="",
                segments=[],
                available_languages=available_languages,
                selected_language=preferred_language,
                original_language=None,
                is_auto_generated=None,
                is_translated=False,
                is_incomplete=True,
                truncated=False,
                status="TRANSCRIPT_LANGUAGE_UNAVAILABLE",
                retrieval_method=retrieval_method,
                accessed_at_utc=accessed_at,
                warnings=[f"Requested caption language '{preferred_language}' is not available."],
                error_message=f"Requested caption language '{preferred_language}' unavailable; available: {[a['language_code'] for a in available_languages]}",
                metadata={"transcript_only": True, "visual_frames_watched": False},
            )

        cap_url = str(selected_track.get("baseUrl") or "").strip()
        if not cap_url:
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=url_info.canonical_watch_url,
                video_id=url_info.video_id,
                url_kind=url_info.url_kind,
                title=title,
                channel=channel,
                duration_seconds=duration_sec,
                start_seconds=url_info.start_seconds,
                transcript_text="",
                segments=[],
                available_languages=available_languages,
                selected_language=selected_track.get("languageCode"),
                original_language=selected_track.get("languageCode"),
                is_auto_generated=selected_track.get("kind") == "asr",
                is_translated=False,
                is_incomplete=True,
                truncated=False,
                status="TRANSCRIPT_UNAVAILABLE",
                retrieval_method=retrieval_method,
                accessed_at_utc=accessed_at,
                error_message="Selected caption track lacks an accessible timedtext URL.",
                metadata={"transcript_only": True, "visual_frames_watched": False},
            )

        if tlang:
            sep = "&" if "?" in cap_url else "?"
            cap_url = f"{cap_url}{sep}tlang={urllib.parse.quote(tlang)}"

        cap_res = self.client.get(cap_url)
        if not cap_res.is_success:
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=url_info.canonical_watch_url,
                video_id=url_info.video_id,
                url_kind=url_info.url_kind,
                title=title,
                channel=channel,
                duration_seconds=duration_sec,
                start_seconds=url_info.start_seconds,
                transcript_text="",
                segments=[],
                available_languages=available_languages,
                selected_language=tlang or selected_track.get("languageCode"),
                original_language=selected_track.get("languageCode"),
                is_auto_generated=selected_track.get("kind") == "asr",
                is_translated=is_translated,
                is_incomplete=True,
                truncated=False,
                status=cap_res.status.value,
                retrieval_method=f"{retrieval_method}+timedtext",
                accessed_at_utc=accessed_at,
                error_message=cap_res.error_message or f"TimedText fetch returned {cap_res.status.value}.",
                metadata={"transcript_only": True, "visual_frames_watched": False},
            )

        try:
            segments = parse_timedtext_xml(cap_res.content_text)
        except Exception as exc:
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=url_info.canonical_watch_url,
                video_id=url_info.video_id,
                url_kind=url_info.url_kind,
                title=title,
                channel=channel,
                duration_seconds=duration_sec,
                start_seconds=url_info.start_seconds,
                transcript_text="",
                segments=[],
                available_languages=available_languages,
                selected_language=tlang or selected_track.get("languageCode"),
                original_language=selected_track.get("languageCode"),
                is_auto_generated=selected_track.get("kind") == "asr",
                is_translated=is_translated,
                is_incomplete=True,
                truncated=False,
                status="TRANSCRIPT_PARSE_ERROR",
                retrieval_method=f"{retrieval_method}+timedtext",
                accessed_at_utc=accessed_at,
                error_message=f"Malformed or unsafe TimedText caption XML: {exc}",
                metadata={"transcript_only": True, "visual_frames_watched": False},
            )

        if not segments:
            return YouTubeReadResult(
                source_url=clean_url,
                canonical_url=url_info.canonical_watch_url,
                video_id=url_info.video_id,
                url_kind=url_info.url_kind,
                title=title,
                channel=channel,
                duration_seconds=duration_sec,
                start_seconds=url_info.start_seconds,
                transcript_text="",
                segments=[],
                available_languages=available_languages,
                selected_language=tlang or selected_track.get("languageCode"),
                original_language=selected_track.get("languageCode"),
                is_auto_generated=selected_track.get("kind") == "asr",
                is_translated=is_translated,
                is_incomplete=True,
                truncated=False,
                status="TRANSCRIPT_EMPTY",
                retrieval_method=f"{retrieval_method}+timedtext",
                accessed_at_utc=accessed_at,
                warnings=["TimedText endpoint returned zero usable caption segments."],
                error_message="Retrieved caption payload contained empty or unavailable transcript text.",
                metadata={"transcript_only": True, "visual_frames_watched": False},
            )

        is_auto = selected_track.get("kind") == "asr"
        orig_lang = str(selected_track.get("languageCode") or "")
        sel_lang = str(tlang or orig_lang)

        formatted_lines = [f"[{seg.timestamp}] {seg.text}" for seg in segments]
        full_transcript = "\n".join(formatted_lines)
        wrapped = wrap_untrusted_content(
            source_url=url_info.canonical_watch_url,
            domain="www.youtube.com",
            source_type="youtube_transcript",
            raw_text=full_transcript,
            accessed_at_utc=accessed_at,
        )
        sanitized = wrapped.sanitized_text
        truncated = False
        warnings: List[str] = list(wrapped.injection_warnings)
        if len(sanitized) > self.max_transcript_chars:
            sanitized = sanitized[:self.max_transcript_chars].rsplit("\n", 1)[0].rstrip() + "\n[Transcript truncated at character limit]"
            truncated = True
            warnings.append(f"Transcript truncated to {self.max_transcript_chars:,} characters.")

        if is_auto:
            warnings.append("Transcript uses auto-generated ASR captions and may contain recognition inaccuracies.")
        if is_translated:
            warnings.append(f"Transcript was machine-translated by YouTube from '{orig_lang}' to '{sel_lang}'.")

        is_incomplete = truncated or bool(duration_sec and duration_sec > 30 and segments[-1].start_sec < duration_sec * 0.4)
        if is_incomplete and not truncated:
            warnings.append("Transcript coverage ends well before total video duration; transcript may be incomplete.")

        return YouTubeReadResult(
            source_url=clean_url,
            canonical_url=url_info.canonical_watch_url,
            video_id=url_info.video_id,
            url_kind=url_info.url_kind,
            title=title or f"YouTube Video ({url_info.video_id})",
            channel=channel,
            duration_seconds=duration_sec,
            start_seconds=url_info.start_seconds,
            transcript_text=sanitized,
            segments=segments,
            available_languages=available_languages,
            selected_language=sel_lang,
            original_language=orig_lang,
            is_auto_generated=is_auto,
            is_translated=is_translated,
            is_incomplete=is_incomplete,
            truncated=truncated,
            status="ACCESSIBLE",
            retrieval_method=f"{retrieval_method}+timedtext_xml",
            accessed_at_utc=accessed_at,
            warnings=warnings,
            error_message=None,
            untrusted_content_wrapped=wrapped.wrapped_xml,
            injection_warnings=wrapped.injection_warnings,
            metadata={
                "transcript_only": True,
                "visual_frames_watched": False,
                "is_live": bool(video_details.get("isLiveContent", False)),
                "short_description": short_desc[:500] if short_desc else None,
                "segment_count": len(segments),
            },
        )
