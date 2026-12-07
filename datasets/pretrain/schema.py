"""
datasets/pretrain/schema.py
Schema, Provenance, License, Normalization, and Anti-Contamination Validators
for Moon AI Sovereign Stage A Raw-Text Pretraining Corpus.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Key Guarantees:
1. Fail-closed provenance validation (19 mandatory attribution/version/hash fields).
2. Strict separation of candidate intake (PENDING_REVIEW) vs production approved docs.
   Mere presence in datasets/sources/source_registry.json NEVER grants approval.
3. Zero tolerance for synthetic fixtures, templates, or third-party AI/teacher outputs.
4. Lossless Python-indent-safe text normalization + exact/near-duplicate shingle checks.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import datetime
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple
from urllib.parse import urlparse

APPROVAL_STATUS_PENDING = "PENDING_REVIEW"
APPROVAL_STATUS_APPROVED = "APPROVED"
APPROVAL_STATUS_REJECTED = "REJECTED"
VALID_APPROVAL_STATUSES = frozenset({
    APPROVAL_STATUS_PENDING,
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_REJECTED,
})

VALID_SPLITS = ("train", "val", "test")
STAGING_SPLIT = "unassigned"

PRETRAIN_APPROVED_LICENSES: Dict[str, Dict[str, Any]] = {
    "CC0-1.0": {"share_alike": False, "attribution_recommended": False, "commercial_ok": True},
    "PublicDomain": {"share_alike": False, "attribution_recommended": False, "commercial_ok": True},
    "CustomSovereign": {"share_alike": False, "attribution_recommended": True, "commercial_ok": True},
    "CC-BY-4.0": {"share_alike": False, "attribution_recommended": True, "commercial_ok": True},
    "CC-BY-3.0": {"share_alike": False, "attribution_recommended": True, "commercial_ok": True},
    "CC-BY-SA-4.0": {"share_alike": True, "attribution_recommended": True, "commercial_ok": True},
    "CC-BY-SA-3.0": {"share_alike": True, "attribution_recommended": True, "commercial_ok": True},
    "MIT": {"share_alike": False, "attribution_recommended": True, "commercial_ok": True},
    "Apache-2.0": {"share_alike": False, "attribution_recommended": True, "commercial_ok": True},
    "BSD-2-Clause": {"share_alike": False, "attribution_recommended": True, "commercial_ok": True},
    "BSD-3-Clause": {"share_alike": False, "attribution_recommended": True, "commercial_ok": True},
    "0BSD": {"share_alike": False, "attribution_recommended": False, "commercial_ok": True},
    "PSF-2.0": {"share_alike": False, "attribution_recommended": True, "commercial_ok": True},
    "ISC": {"share_alike": False, "attribution_recommended": True, "commercial_ok": True},
}

PRETRAIN_PROHIBITED_LICENSES: FrozenSet[str] = frozenset({
    "CC-BY-NC",
    "CC-BY-NC-4.0",
    "CC-BY-NC-SA-4.0",
    "CC-BY-ND",
    "CC-BY-ND-4.0",
    "PROPRIETARY",
    "UNKNOWN",
    "UNSPECIFIED",
    "ALL_RIGHTS_RESERVED",
})

DISALLOWED_PRETRAIN_MARKERS: Tuple[str, ...] = (
    "synthetic",
    "dev_fixture",
    "deterministic_template",
    "teacher_distillation",
    "ai_generated",
    "kimi",
    "qwen",
    "openai",
    "anthropic",
    "quarantined",
)

TEMPLATE_TEXT_MARKERS: Tuple[str, ...] = (
    "Key Takeaway: Understanding these principles provides foundational insight",
    "<|im_start|>",
    "<|im_end|>",
)

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
MULTIBLANK_RE = re.compile(r"\n{3,}")
NEAR_DUPLICATE_JACCARD_THRESHOLD = 0.85


def normalize_pretrain_text(text: str) -> str:
    """
    Normalizes raw text safely for pretraining while preserving code indentation:
    - Unicode NFC normalization
    - CRLF / CR -> LF line endings
    - Strip trailing whitespace per line (preserving leading whitespace for code!)
    - Collapse >= 3 consecutive blank lines to 2
    """
    if not isinstance(text, str):
        return ""
    norm = unicodedata.normalize("NFC", text)
    norm = norm.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in norm.split("\n")]
    norm = "\n".join(lines).strip()
    norm = MULTIBLANK_RE.sub("\n\n", norm)
    return norm


def compute_raw_sha256(raw_text: str) -> str:
    return hashlib.sha256((raw_text or "").encode("utf-8")).hexdigest().lower()


def compute_normalized_sha256(normalized_text: str) -> str:
    return hashlib.sha256((normalized_text or "").encode("utf-8")).hexdigest().lower()


def compute_word_shingles(text: str, shingle_size: int = 5) -> Set[int]:
    """Computes compact 64-bit hashed word n-grams for scalable near-duplicate detection."""
    words = re.findall(r"\S+", (text or "").lower())
    if not words:
        return set()
    if len(words) < shingle_size:
        digest = hashlib.blake2b(" ".join(words).encode("utf-8"), digest_size=8).digest()
        return {int.from_bytes(digest, "big")}
    shingles: Set[int] = set()
    for i in range(len(words) - shingle_size + 1):
        gram = " ".join(words[i : i + shingle_size])
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        shingles.add(int.from_bytes(digest, "big"))
    return shingles


def shingle_jaccard_similarity(shingles_a: Set[int], shingles_b: Set[int]) -> float:
    """Calculates Jaccard similarity between two document shingle sets."""
    if not shingles_a or not shingles_b:
        return 0.0
    inter = len(shingles_a.intersection(shingles_b))
    if inter == 0:
        return 0.0
    union = len(shingles_a) + len(shingles_b) - inter
    return inter / max(1, union)


def _is_valid_uri(uri: str) -> bool:
    if not isinstance(uri, str) or not uri.strip():
        return False
    parsed = urlparse(uri.strip())
    if parsed.scheme in ("https", "http", "sovereign"):
        return bool(parsed.netloc or parsed.path)
    return False


def _is_valid_iso8601_utc(ts: str) -> bool:
    if not isinstance(ts, str) or not ts.strip():
        return False
    try:
        datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return True
    except Exception:
        return False


def validate_pretrain_document(
    record: Dict[str, Any],
    require_approved: bool = True,
    expected_split: Optional[str] = None,
    min_chars: int = 50,
) -> Tuple[bool, List[str]]:
    """
    Fail-closed validator for Moon AI sovereign raw-text pretraining records.
    Returns (is_valid, list_of_errors).
    """
    errors: List[str] = []
    if not isinstance(record, dict):
        return False, ["Document record must be a JSON object."]

    required_non_empty_str = (
        "doc_id",
        "document_group_id",
        "source_id",
        "revision_or_version",
        "publisher_or_author",
        "license_id",
        "language",
        "domain",
    )
    for field in required_non_empty_str:
        val = record.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Missing or empty mandatory field: '{field}'.")

    # Reject synthetic / template / teacher / quarantine flags or sources
    if record.get("is_dev_fixture") is True or record.get("is_synthetic") is True:
        errors.append("Contamination violation: synthetic or dev_fixture flag is True.")
    if record.get("auto_approved") is True:
        errors.append("Governance violation: auto-approval from URL or registry is forbidden.")

    provenance_blob = " ".join(
        str(record.get(k, ""))
        for k in ("provenance_type", "source_id", "domain", "publisher_or_author", "reviewer")
    ).lower()
    for bad in DISALLOWED_PRETRAIN_MARKERS:
        if bad in provenance_blob:
            errors.append(f"Contamination violation: disallowed marker '{bad}' found in metadata.")

    # URL & License URI checks
    orig_url = record.get("original_url", "")
    if not _is_valid_uri(orig_url):
        errors.append(f"Invalid or missing 'original_url': {orig_url!r}.")

    lic_url = record.get("license_url", "")
    if not _is_valid_uri(lic_url):
        errors.append(f"Invalid or missing 'license_url': {lic_url!r}.")

    # License policy enforcement
    lic_id = str(record.get("license_id", "")).strip()
    if lic_id in PRETRAIN_PROHIBITED_LICENSES or "NC" in lic_id.upper() or "ND" in lic_id.upper():
        errors.append(f"Prohibited license '{lic_id}': NC/ND/proprietary/unknown licenses cannot be used.")
    elif lic_id not in PRETRAIN_APPROVED_LICENSES:
        errors.append(f"Unapproved license '{lic_id}'. Allowed: {sorted(PRETRAIN_APPROVED_LICENSES.keys())}.")
    else:
        lic_meta = PRETRAIN_APPROVED_LICENSES[lic_id]
        if not isinstance(record.get("attribution_required"), bool):
            errors.append("Mandatory boolean field 'attribution_required' must be bool.")
        if not isinstance(record.get("share_alike_required"), bool):
            errors.append("Mandatory boolean field 'share_alike_required' must be bool.")
        if lic_meta["share_alike"] and record.get("share_alike_required") is not True:
            errors.append(f"License '{lic_id}' requires 'share_alike_required=True'.")
        if record.get("attribution_required") and not str(record.get("attribution_text", "")).strip():
            errors.append("Missing 'attribution_text' while 'attribution_required=True'.")

    # Retrieval timestamp
    if not _is_valid_iso8601_utc(str(record.get("retrieval_timestamp_utc", ""))):
        errors.append("Invalid or missing ISO-8601 'retrieval_timestamp_utc'.")

    # Processing history
    proc_hist = record.get("processing_history")
    if not isinstance(proc_hist, list) or len(proc_hist) == 0:
        errors.append("Missing or empty 'processing_history' audit list.")

    # Raw & normalized SHA-256 verification
    norm_text = record.get("text")
    if not isinstance(norm_text, str) or len(norm_text.strip()) < min_chars:
        errors.append(f"Pretraining 'text' must be >= {min_chars} characters of genuine raw text.")
    else:
        for marker in TEMPLATE_TEXT_MARKERS:
            if marker in norm_text:
                errors.append(f"Text contamination violation: contains ChatML or template marker {marker!r}.")

    raw_sha = str(record.get("raw_source_sha256", "")).lower()
    norm_sha = str(record.get("normalized_content_sha256", "")).lower()
    if not SHA256_HEX_RE.match(raw_sha):
        errors.append("Invalid 'raw_source_sha256' (expected 64-char hex digest).")
    if not SHA256_HEX_RE.match(norm_sha):
        errors.append("Invalid 'normalized_content_sha256' (expected 64-char hex digest).")
    elif isinstance(norm_text, str):
        recomputed = compute_normalized_sha256(norm_text)
        if norm_sha != recomputed:
            errors.append(
                f"SHA-256 integrity mismatch: stored '{norm_sha}' != computed '{recomputed}'."
            )

    # Human approval status & split assignment
    approval = record.get("approval_status")
    if approval not in VALID_APPROVAL_STATUSES:
        errors.append(f"Invalid 'approval_status': {approval!r}.")
    if require_approved:
        if approval != APPROVAL_STATUS_APPROVED:
            errors.append(f"Fail-closed gate: approval_status={approval!r} (must be '{APPROVAL_STATUS_APPROVED}').")
        reviewer = str(record.get("reviewer", "")).strip()
        if not reviewer:
            errors.append("Approved document requires explicit human 'reviewer' attribution.")
        if not _is_valid_iso8601_utc(str(record.get("reviewed_at_utc", ""))):
            errors.append("Approved document requires valid ISO-8601 'reviewed_at_utc'.")
        split = record.get("assigned_split")
        if split not in VALID_SPLITS:
            errors.append(f"Approved document must have assigned_split in {VALID_SPLITS}, got {split!r}.")
        elif expected_split and split != expected_split:
            errors.append(f"Split mismatch: document assigned_split={split!r} in '{expected_split}' manifest.")

    return len(errors) == 0, errors
