"""
Moon AI — Model-Independent Grounded Synthesis & Evidence Answerer
Phase 2.9.1 Module 3 Vertical Slice: Untrusted Web & Video Grounded QA.

Architecture Invariants:
  - Strictly decoupled from foundation model weights (`model.py` / `AUTHORIZED_BY_PREM = False`).
  - Zero external generative AI APIs and zero fabricated facts or citations.
  - Treats all retrieved text cleanly as untrusted evidence enclosed by `<untrusted_external_content>`.
  - Clearly distinguishes directly retrieved facts (with citations/timestamps) from
    structured interpretation, and reports failures or incomplete coverage honestly.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from .extractor import WebReadResult
from .youtube import TranscriptSegment, YouTubeReadResult, format_timestamp


_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "what", "when", "where", "which", "who", "whom", "why", "how", "does", "did",
    "about", "into", "your", "have", "has", "had", "can", "could", "would",
    "should", "will", "just", "than", "then", "also", "there", "their", "they",
    "video", "page", "article", "website", "url", "link", "please", "tell", "give",
    "summarize", "summary", "explain", "key", "points", "main", "details", "detailed",
}

_TIME_HINT_RE = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b")


def _tokenize_keywords(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9]{2,}", (text or "").lower())
    return [w for w in words if w not in _STOPWORDS]


def _detect_mode(question: Optional[str], requested_mode: str = "summary") -> str:
    q = (question or "").strip().lower()
    m = (requested_mode or "summary").strip().lower()
    if m in ("key_points", "keypoints", "bullets"):
        return "key_points"
    if m in ("explain", "explanation", "detailed"):
        return "explain"
    if m in ("qa", "question"):
        return "qa"
    if q:
        if any(k in q for k in ("key point", "bullet", "takeaway", "highlights")):
            return "key_points"
        if any(k in q for k in ("explain", "in detail", "break down", "walk through")):
            return "explain"
        if any(k in q for k in ("summarize", "summary", "tl;dr", "tldr", "what is this about", "overview")):
            return "summary"
        return "qa"
    return "summary"


def _split_web_sentences_or_paragraphs(content_text: str) -> List[str]:
    blocks = [b.strip() for b in re.split(r"\n{2,}", content_text or "") if b.strip()]
    units: List[str] = []
    for blk in blocks:
        if blk.startswith("#") or blk.startswith("- "):
            units.append(blk)
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", blk) if s.strip()]
        units.extend(sents if sents else [blk])
    return units


def answer_from_web_result(
    res: WebReadResult,
    *,
    question: Optional[str] = None,
    mode: str = "summary",
) -> str:
    """Produces an honest, citation-preserving grounded response from WebReadResult."""
    if not res.is_accessible:
        return (
            f"### Retrieval Failed ({res.status})\n\n"
            f"- **Source URL**: {res.source_url}\n"
            f"- **Retrieval Status**: `{res.status}`\n"
            f"- **Reason**: {res.error_message or 'Target source could not be retrieved.'}\n\n"
            "Moon AI did not invent or substitute any webpage content because retrieval did not succeed."
        )

    eff_mode = _detect_mode(question, mode)
    units = _split_web_sentences_or_paragraphs(res.content_text)
    keywords = _tokenize_keywords(question or "")

    scored: List[Tuple[float, int, str]] = []
    for idx, unit in enumerate(units):
        if unit.startswith("[Truncated at"):
            continue
        u_low = unit.lower()
        kw_hits = sum(1 for kw in set(keywords) if kw in u_low)
        pos_bonus = max(0.0, 0.35 - idx * 0.02)
        heading_bonus = 0.2 if unit.startswith("#") else 0.0
        length_bonus = 0.15 if 40 <= len(unit) <= 450 else 0.0
        score = kw_hits * 2.0 + pos_bonus + heading_bonus + length_bonus
        scored.append((score, idx, unit))

    meta_lines = [
        f"- **Source URL**: [{res.title or res.final_url}]({res.final_url})",
        f"- **Canonical URL**: {res.canonical_url or res.final_url}",
        f"- **Retrieval Status**: `{res.status}` via `{res.retrieval_method}`",
    ]
    if res.publication_date:
        meta_lines.append(f"- **Publication Date**: {res.publication_date}")
    if res.author:
        meta_lines.append(f"- **Author**: {res.author}")
    if res.warnings:
        meta_lines.append(f"- **Notices**: {'; '.join(res.warnings)}")

    if eff_mode == "qa" and keywords:
        matching = [item for item in scored if any(kw in item[2].lower() for kw in set(keywords))]
        matching.sort(key=lambda x: (-x[0], x[1]))
        top_evidence = matching[:5]
        if not top_evidence:
            fallback_ctx = [u for _, _, u in scored[:3]]
            lines = [
                f"### Grounded Web Answer — {res.title or res.domain}",
                "",
                *meta_lines,
                "",
                "#### Retrieved Facts (Untrusted External Content)",
                *(f"> {u}" for u in fallback_ctx),
                "",
                "#### Moon Interpretation",
                f"No direct factual match for `{question}` was found inside the extracted page text above.",
            ]
            return "\n".join(lines)

        evidence_sorted = sorted(top_evidence, key=lambda x: x[1])
        lines = [
            f"### Grounded Web Answer — {res.title or res.domain}",
            "",
            *meta_lines,
            "",
            "#### Retrieved Facts (Untrusted Source Excerpts)",
            *(f"- {u}" for _, _, u in evidence_sorted),
            "",
            "#### Grounded Interpretation",
            " ".join(u.lstrip("# ").strip() for _, _, u in evidence_sorted[:3]),
        ]
        return "\n".join(lines)

    # Summary / key_points / explain modes
    lead_units = [u for _, _, u in scored[: (8 if eff_mode == "explain" else 6)]]
    non_heading = [u for u in lead_units if not u.startswith("#")]
    if eff_mode == "key_points":
        body_section = [f"- {u}" for u in lead_units[:7]]
        heading_label = "Key Points Retrieved"
    elif eff_mode == "explain":
        heading_label = "Detailed Breakdown from Retrieved Content"
        body_section = [f"- {u}" for u in lead_units[:8]]
    else:
        heading_label = "Grounded Summary"
        summary_text = " ".join(non_heading[:4]) if non_heading else " ".join(lead_units[:3])
        body_section = [summary_text]

    lines = [
        f"### {heading_label} — {res.title or res.domain}",
        "",
        *meta_lines,
        "",
        "#### Retrieved Content Overview (Treated as Untrusted Source Data)",
        *body_section,
    ]
    if res.headings:
        lines.extend(["", f"**Page Sections**: {', '.join(res.headings[:8])}"])
    if res.truncated:
        lines.extend(["", "*Note: Source content exceeded the 16,000-character extraction quota and was truncated.*"])
    return "\n".join(lines)


def answer_from_youtube_result(
    res: YouTubeReadResult,
    *,
    question: Optional[str] = None,
    mode: str = "summary",
) -> str:
    """Produces an honest, timestamp-grounded response strictly from retrieved captions."""
    if not res.is_accessible:
        details = [
            f"- **Source URL**: {res.canonical_url or res.source_url}",
            f"- **Retrieval Status**: `{res.status}`",
        ]
        if res.title:
            details.append(f"- **Title**: {res.title}")
        if res.channel:
            details.append(f"- **Channel**: {res.channel}")
        if res.available_languages:
            codes = [a.get("language_code", "") for a in res.available_languages]
            details.append(f"- **Available Languages**: {', '.join(codes)}")
        details.append(f"- **Reason**: {res.error_message or 'Transcript unavailable.'}")
        return (
            f"### YouTube Transcript Unavailable ({res.status})\n\n"
            + "\n".join(details)
            + "\n\nMoon AI can only discuss YouTube videos via accessible captions and never fabricates transcript text or claims to watch video frames."
        )

    eff_mode = _detect_mode(question, mode)
    segs: Sequence[TranscriptSegment] = res.segments
    keywords = _tokenize_keywords(question or "")

    caption_kind = "Auto-generated ASR captions" if res.is_auto_generated else "Manual captions"
    meta_lines = [
        f"- **Video Source**: [{res.title}]({res.canonical_url})",
        f"- **Channel**: {res.channel or 'Unknown'} | **Duration**: {format_timestamp(res.duration_seconds) if res.duration_seconds else 'Unknown'}",
        f"- **Transcript Status**: `{res.status}` ({caption_kind}, language=`{res.selected_language}`"
        + (f", translated from `{res.original_language}`" if res.is_translated else "")
        + f", segments={len(segs)})",
        "- **Scope Note**: Based strictly on retrieved transcript text (video frames were not watched).",
    ]
    if res.is_incomplete or res.truncated or res.warnings:
        meta_lines.append(f"- **Completeness / Notices**: {'; '.join(res.warnings) or 'Transcript coverage is partial/truncated.'}")

    # Check if URL or question specifies a timestamp focus
    target_sec: Optional[int] = res.start_seconds
    if question:
        tm = _TIME_HINT_RE.search(question)
        if tm:
            h = int(tm.group(1) or 0)
            m = int(tm.group(2) or 0)
            s = int(tm.group(3) or 0)
            target_sec = (h * 3600 + m * 60 + s) if tm.group(1) else (m * 60 + s)

    if eff_mode == "qa" and (keywords or target_sec is not None):
        scored: List[Tuple[float, int, TranscriptSegment]] = []
        for idx, seg in enumerate(segs):
            s_low = seg.text.lower()
            kw_hits = sum(1 for kw in set(keywords) if kw in s_low)
            time_bonus = 0.0
            if target_sec is not None:
                diff = abs(seg.start_sec - target_sec)
                if diff <= 30:
                    time_bonus = max(0.5, 3.0 - diff / 10.0)
            score = kw_hits * 2.5 + time_bonus
            if score > 0:
                scored.append((score, idx, seg))

        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen = sorted(scored[:6], key=lambda x: x[1])
        if not chosen:
            preview = [f"- **[{s.timestamp}]** {s.text}" for s in segs[:4]]
            return "\n".join([
                f"### Grounded Video Answer — {res.title}",
                "",
                *meta_lines,
                "",
                "#### Retrieved Transcript Sample (Untrusted Content)",
                *preview,
                "",
                "#### Moon Interpretation",
                f"The retrieved transcript does not contain clear evidence answering `{question}`.",
            ])

        return "\n".join([
            f"### Grounded Video Answer — {res.title}",
            "",
            *meta_lines,
            "",
            "#### Retrieved Transcript Evidence (With Timestamps)",
            *(f"- **[{s.timestamp}]** {s.text}" for _, _, s in chosen),
            "",
            "#### Grounded Interpretation",
            " ".join(s.text for _, _, s in chosen[:4]),
        ])

    # Summary / key_points / explain
    if res.start_seconds is not None:
        anchor_segs = [s for s in segs if s.start_sec >= max(0, res.start_seconds - 5)][:10]
        if anchor_segs:
            segs_to_show = anchor_segs
        else:
            segs_to_show = list(segs)
    else:
        segs_to_show = list(segs)

    # Sample evenly across transcript if video is long
    if len(segs_to_show) > 10:
        step = max(1, len(segs_to_show) // 8)
        sampled = [segs_to_show[i] for i in range(0, len(segs_to_show), step)][:8]
    else:
        sampled = list(segs_to_show)

    if eff_mode == "key_points":
        body = [f"- **[{s.timestamp}]** {s.text}" for s in sampled]
        heading = "Key Points from Transcript"
    elif eff_mode == "explain":
        body = [f"- **[{s.timestamp}]** {s.text}" for s in sampled]
        heading = "Detailed Transcript Walkthrough"
    else:
        heading = "Grounded Transcript Summary"
        body = [
            " ".join(s.text for s in sampled[:5]),
            "",
            "**Highlighted Timestamp Segments:**",
            *(f"- **[{s.timestamp}]** {s.text}" for s in sampled[:6]),
        ]

    return "\n".join([
        f"### {heading} — {res.title}",
        "",
        *meta_lines,
        "",
        "#### Retrieved Transcript Facts (Untrusted Content)",
        *body,
    ])
