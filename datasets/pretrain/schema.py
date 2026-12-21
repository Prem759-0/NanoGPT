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
import os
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

VALID_LICENSE_VERIFICATION_METHODS = frozenset({
    "owner_original_copyright",
    "official_api_metadata",
    "spdx_header",
    "repo_license_file",
    "publisher_terms_page",
    "human_manual_inspection",
})

VALID_LICENSE_COMPONENT_SCOPES: FrozenSet[str] = frozenset({
    "instructional_material",
    "example_programs_and_code",
    "prose_and_documentation",
    "source_code",
    "reference_data",
    "excluded_embedded_asset",
})

NOTICE_REQUIRED_LICENSES: FrozenSet[str] = frozenset({
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "Apache-2.0",
    "ISC",
    "PSF-2.0",
})

COMPONENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

_ALLOWED_LICENSE_COMPONENT_KEYS: FrozenSet[str] = frozenset({
    "component_id",
    "scope",
    "license_id",
    "license_url",
    "source_evidence_url",
    "attribution_required",
    "attribution_text",
    "notice_text",
    "included_in_training_text",
    "share_alike_required",
})

_ALLOWED_EXCLUDED_ASSET_KEYS: FrozenSet[str] = frozenset({
    "reference",
    "asset_type",
    "included_in_dataset",
    "markdown_reference_and_alt_text_retained",
    "license_verified",
    "note",
})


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


def _verify_snapshot_on_disk(
    record: Dict[str, Any],
    raw_sha: str,
    base_dir: str,
) -> Optional[str]:
    """Verifies that the content-addressed raw snapshot blob exists and matches raw_source_sha256."""
    rel = record.get("raw_snapshot_relpath")
    if not isinstance(rel, str) or not rel.strip():
        return "Missing 'raw_snapshot_relpath' pointer to immutable raw-source snapshot."
    snap_sha = str(record.get("raw_snapshot_sha256", raw_sha)).lower()
    if snap_sha != raw_sha:
        return f"Snapshot SHA mismatch: raw_snapshot_sha256={snap_sha} != raw_source_sha256={raw_sha}."
    abs_path = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(base_dir, rel))
    # Prevent path traversal outside base_dir when relative
    if not os.path.isabs(rel):
        real_base = os.path.realpath(os.path.abspath(base_dir))
        real_snap = os.path.realpath(os.path.abspath(abs_path))
        if os.path.commonpath([real_base, real_snap]) != real_base:
            return f"Security violation: raw_snapshot_relpath '{rel}' escapes base_dir."
    if not os.path.isfile(abs_path):
        return f"Immutable raw snapshot missing on disk: '{rel}'."
    h = hashlib.sha256()
    with open(abs_path, "rb") as sf:
        while chunk := sf.read(65536):
            h.update(chunk)
    actual_sha = h.hexdigest().lower()
    if actual_sha != raw_sha:
        return f"Immutable raw snapshot tampered: disk SHA-256 '{actual_sha}' != expected '{raw_sha}'."
    return None


def validate_license_components(components: Any) -> List[str]:
    """
    Validates optional structured `license_components` for mixed-license documents.
    Fail-closed: rejects empty lists, malformed dicts, unknown keys, duplicate IDs,
    prohibited/NC/ND/unknown licenses, invalid URIs, and missing required attribution/notice text.
    """
    errors: List[str] = []
    if not isinstance(components, list) or len(components) == 0:
        return ["'license_components' must be a non-empty list of component objects when provided."]

    seen_ids: Set[str] = set()
    for idx, comp in enumerate(components):
        tag = f"license_components[{idx}]"
        if not isinstance(comp, dict):
            errors.append(f"{tag} must be a JSON object.")
            continue

        unknown_keys = sorted(set(comp.keys()) - _ALLOWED_LICENSE_COMPONENT_KEYS)
        if unknown_keys:
            errors.append(f"{tag} contains unknown key(s): {unknown_keys}.")

        cid = comp.get("component_id")
        if not isinstance(cid, str) or not COMPONENT_ID_RE.match(cid):
            errors.append(f"{tag}.component_id must match {COMPONENT_ID_RE.pattern!r}, got {cid!r}.")
        elif cid in seen_ids:
            errors.append(f"{tag}: duplicate component_id '{cid}'.")
        else:
            seen_ids.add(cid)

        scope = comp.get("scope")
        if not isinstance(scope, str) or scope not in VALID_LICENSE_COMPONENT_SCOPES:
            errors.append(f"{tag}.scope invalid: {scope!r}. Allowed: {sorted(VALID_LICENSE_COMPONENT_SCOPES)}.")

        lic_id = str(comp.get("license_id", "")).strip()
        if not lic_id:
            errors.append(f"{tag}.license_id is required.")
        elif lic_id in PRETRAIN_PROHIBITED_LICENSES or "NC" in lic_id.upper() or "ND" in lic_id.upper():
            errors.append(f"{tag}.license_id '{lic_id}' is prohibited (NC/ND/proprietary/unknown).")
        elif lic_id not in PRETRAIN_APPROVED_LICENSES:
            errors.append(f"{tag}.license_id '{lic_id}' is not in approved licenses.")
        else:
            lic_meta = PRETRAIN_APPROVED_LICENSES[lic_id]
            if "share_alike_required" not in comp or not isinstance(comp["share_alike_required"], bool):
                errors.append(f"{tag}.share_alike_required must be an explicit bool.")
            elif lic_meta["share_alike"] and comp["share_alike_required"] is not True:
                errors.append(f"{tag}.license_id '{lic_id}' requires share_alike_required=True.")
            elif not lic_meta["share_alike"] and comp["share_alike_required"] is True:
                errors.append(
                    f"{tag}.license_id '{lic_id}' does not require share-alike; share_alike_required must be False."
                )

        lic_url = comp.get("license_url")
        if not isinstance(lic_url, str) or not _is_valid_uri(lic_url):
            errors.append(f"{tag}.license_url must be a valid URI string.")
        ev_url = comp.get("source_evidence_url")
        if not isinstance(ev_url, str) or not _is_valid_uri(ev_url):
            errors.append(f"{tag}.source_evidence_url must be a valid URI string.")

        attr_req = comp.get("attribution_required")
        if not isinstance(attr_req, bool):
            errors.append(f"{tag}.attribution_required must be bool.")
        inc_train = comp.get("included_in_training_text")
        if not isinstance(inc_train, bool):
            errors.append(f"{tag}.included_in_training_text must be bool.")

        attr_txt = comp.get("attribution_text")
        if not isinstance(attr_txt, str):
            errors.append(f"{tag}.attribution_text must be a string.")
        elif attr_req is True and not attr_txt.strip():
            errors.append(f"{tag}.attribution_text is required when attribution_required=True.")

        notice_txt = comp.get("notice_text")
        if not isinstance(notice_txt, str):
            errors.append(f"{tag}.notice_text must be a string.")
        elif (
            lic_id in NOTICE_REQUIRED_LICENSES
            and inc_train is True
            and not notice_txt.strip()
        ):
            errors.append(f"{tag}.notice_text is required for '{lic_id}' component included in training text.")

    return errors


def validate_excluded_assets(excluded_assets: Any) -> List[str]:
    """
    Validates optional `excluded_assets` metadata documenting assets referenced in text
    that are excluded from the staged dataset (e.g., SVG diagrams not ingested/verified).
    Fail-closed: rejects empty lists, non-dicts, unknown keys, missing reference paths,
    and invalid boolean flags.
    """
    errors: List[str] = []
    if not isinstance(excluded_assets, list) or len(excluded_assets) == 0:
        return ["'excluded_assets' must be a non-empty list of asset objects when provided."]

    for idx, asset in enumerate(excluded_assets):
        tag = f"excluded_assets[{idx}]"
        if not isinstance(asset, dict):
            errors.append(f"{tag} must be a JSON object.")
            continue

        unknown_keys = sorted(set(asset.keys()) - _ALLOWED_EXCLUDED_ASSET_KEYS)
        if unknown_keys:
            errors.append(f"{tag} contains unknown key(s): {unknown_keys}.")

        ref = asset.get("reference")
        if not isinstance(ref, str) or not ref.strip():
            errors.append(f"{tag}.reference must be a non-empty string path or identifier.")

        inc = asset.get("included_in_dataset")
        if not isinstance(inc, bool):
            errors.append(f"{tag}.included_in_dataset must be bool.")
        elif inc is True:
            errors.append(f"{tag}.included_in_dataset must be False for excluded_assets entries.")

        lic_ver = asset.get("license_verified")
        if not isinstance(lic_ver, bool):
            errors.append(f"{tag}.license_verified must be bool.")

        if "asset_type" in asset and (not isinstance(asset["asset_type"], str) or not asset["asset_type"].strip()):
            errors.append(f"{tag}.asset_type must be a non-empty string when provided.")
        if "markdown_reference_and_alt_text_retained" in asset and not isinstance(
            asset["markdown_reference_and_alt_text_retained"], bool
        ):
            errors.append(f"{tag}.markdown_reference_and_alt_text_retained must be bool when provided.")
        if "note" in asset and not isinstance(asset["note"], str):
            errors.append(f"{tag}.note must be a string when provided.")

    return errors


def build_document_license_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Produces a self-contained license/attribution metadata object suitable for sidecar
    files such as `doc_offsets.jsonl`, preserving mixed-license provenance independently
    of the manifest JSONL. Fails closed rather than silently dropping malformed entries.
    """
    ev = record.get("license_evidence") if isinstance(record.get("license_evidence"), dict) else {}
    meta: Dict[str, Any] = {
        "license_id": record.get("license_id"),
        "license_url": record.get("license_url"),
        "attribution_required": bool(record.get("attribution_required", False)),
        "attribution_text": record.get("attribution_text", ""),
        "share_alike_required": bool(record.get("share_alike_required", False)),
        "evidence_url": ev.get("evidence_url"),
        "verification_method": ev.get("verification_method"),
        "human_verified": bool(ev.get("human_verified", False)),
    }
    if "license_components" in record:
        comp_errs = validate_license_components(record.get("license_components"))
        if comp_errs:
            raise ValueError(f"Invalid license_components metadata: {'; '.join(comp_errs)}")
        meta["license_components"] = [dict(c) for c in record["license_components"]]
    if "excluded_assets" in record:
        asset_errs = validate_excluded_assets(record.get("excluded_assets"))
        if asset_errs:
            raise ValueError(f"Invalid excluded_assets metadata: {'; '.join(asset_errs)}")
        meta["excluded_assets"] = [dict(a) for a in record["excluded_assets"]]
    return meta


def validate_pretrain_document(
    record: Dict[str, Any],
    require_approved: bool = True,
    expected_split: Optional[str] = None,
    min_chars: int = 50,
    base_dir: Optional[str] = None,
    require_snapshot: bool = False,
) -> Tuple[bool, List[str]]:
    """
    Fail-closed validator for Moon AI sovereign raw-text pretraining records.
    Validates provenance, license-specific evidence, immutable raw-source snapshot,
    human review attribution, and normalized content SHA-256 integrity.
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

    # License policy + source-specific license evidence enforcement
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

    lic_ev = record.get("license_evidence")
    if lic_ev is not None:
        if not isinstance(lic_ev, dict):
            errors.append("'license_evidence' must be a JSON object.")
        else:
            v_method = lic_ev.get("verification_method")
            if v_method not in VALID_LICENSE_VERIFICATION_METHODS:
                errors.append(f"Invalid license_evidence.verification_method: {v_method!r}.")
            if not _is_valid_uri(str(lic_ev.get("evidence_url", ""))):
                errors.append("license_evidence.evidence_url must be a valid URI.")
            if not str(lic_ev.get("evidence_excerpt", "")).strip():
                errors.append("license_evidence.evidence_excerpt must record source-specific license text or ref.")
            if lic_ev.get("redistribution_permitted") is not True:
                errors.append("license_evidence.redistribution_permitted must be explicitly True.")
            if lic_ev.get("training_permitted") is not True:
                errors.append("license_evidence.training_permitted must be explicitly True.")
            if require_approved and lic_ev.get("human_verified") is not True:
                errors.append("Approved documents require license_evidence.human_verified=True after manual review.")
    elif require_approved or require_snapshot:
        errors.append("Missing structured 'license_evidence' object proving source-specific licensing.")

    # Optional structured mixed-license components (backward-compatible when omitted).
    # Top-level `share_alike_required` represents the aggregate requirement across the
    # primary license AND every component where `included_in_training_text is True`.
    if "license_components" in record:
        comp_errs = validate_license_components(record.get("license_components"))
        errors.extend(comp_errs)
        comps = record.get("license_components")
        if (
            isinstance(comps, list)
            and comps
            and all(isinstance(c, dict) for c in comps)
        ):
            if lic_id in PRETRAIN_APPROVED_LICENSES:
                comp_lic_ids = {str(c.get("license_id", "")).strip() for c in comps}
                if lic_id not in comp_lic_ids:
                    errors.append(
                        f"Primary license_id '{lic_id}' is not represented in license_components {sorted(comp_lic_ids)}."
                    )
            included_sa_ids = [
                str(c.get("component_id", f"index_{i}"))
                for i, c in enumerate(comps)
                if c.get("included_in_training_text") is True
                and c.get("share_alike_required") is True
            ]
            if included_sa_ids and record.get("share_alike_required") is not True:
                errors.append(
                    "Document-level 'share_alike_required' must be True because included "
                    f"license_components require share-alike: {included_sa_ids}."
                )

    # Optional excluded assets metadata (backward-compatible when omitted)
    if "excluded_assets" in record:
        errors.extend(validate_excluded_assets(record.get("excluded_assets")))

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

    if require_snapshot or (base_dir is not None and record.get("raw_snapshot_relpath")):
        if base_dir is None:
            errors.append("Internal validation configuration error: base_dir required for snapshot verification.")
        else:
            snap_err = _verify_snapshot_on_disk(record, raw_sha, base_dir)
            if snap_err:
                errors.append(snap_err)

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
