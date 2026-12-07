"""
datasets/pretrain/pipeline.py
Fail-Closed Sovereign Raw-Text Corpus Intake, Human Review Gate,
Document-Level Splitting, Near-Duplicate Screening & Streaming Loader.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from datasets.pretrain.schema import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_PENDING,
    APPROVAL_STATUS_REJECTED,
    NEAR_DUPLICATE_JACCARD_THRESHOLD,
    STAGING_SPLIT,
    VALID_SPLITS,
    compute_normalized_sha256,
    compute_raw_sha256,
    compute_word_shingles,
    normalize_pretrain_text,
    shingle_jaccard_similarity,
    validate_pretrain_document,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_PRETRAIN_STAGING_DIR = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "staging")
DEFAULT_PRETRAIN_MANIFESTS_DIR = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "manifests")


def assign_document_group_split(document_group_id: str, seed: int = 42) -> str:
    """
    Deterministically assigns a document group (book, documentation site, repo, article group)
    to train (80%), val (10%), or test (10%) using SHA-256.
    Grouping guarantees chunks or sibling sections of one work NEVER split across train/val/test.
    """
    key = f"{seed}:{document_group_id.strip().lower()}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not os.path.isfile(path):
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL line {line_num} in {path}: {exc}") from exc
    return records


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def iter_pretrain_manifest(
    manifest_path: str,
    verify_approved: bool = True,
    expected_split: Optional[str] = None,
    min_chars: int = 50,
) -> Iterator[Dict[str, Any]]:
    """
    Memory-bounded streaming iterator over a pretraining JSONL manifest.
    Performs fail-closed schema, SHA-256, and approval validation per record.
    """
    if not os.path.isfile(manifest_path):
        return
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL in {manifest_path} line {line_num}: {exc}") from exc
            if verify_approved:
                ok, errs = validate_pretrain_document(
                    rec,
                    require_approved=True,
                    expected_split=expected_split,
                    min_chars=min_chars,
                )
                if not ok:
                    raise ValueError(
                        f"Fail-closed rejection reading {manifest_path} line {line_num}: {'; '.join(errs)}"
                    )
            yield rec


class PretrainCorpusPipeline:
    """
    Manages candidate raw-text staging, human review approvals/rejections,
    exact + near-duplicate blocking, document-level split isolation, and provenance manifests.
    """

    def __init__(
        self,
        staging_dir: str = DEFAULT_PRETRAIN_STAGING_DIR,
        manifests_dir: str = DEFAULT_PRETRAIN_MANIFESTS_DIR,
        split_seed: int = 42,
        near_dup_threshold: float = NEAR_DUPLICATE_JACCARD_THRESHOLD,
        min_chars: int = 50,
    ):
        self.staging_dir = staging_dir
        self.manifests_dir = manifests_dir
        self.split_seed = split_seed
        self.near_dup_threshold = near_dup_threshold
        self.min_chars = min_chars

        self.candidates_path = os.path.join(self.staging_dir, "candidates.jsonl")
        self.rejected_path = os.path.join(self.staging_dir, "rejected.jsonl")
        self.provenance_path = os.path.join(self.manifests_dir, "pretrain_provenance.json")

        os.makedirs(self.staging_dir, exist_ok=True)
        os.makedirs(self.manifests_dir, exist_ok=True)

    def manifest_path(self, split: str) -> str:
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported pretraining split: {split!r}")
        return os.path.join(self.manifests_dir, f"pretrain_{split}.jsonl")

    def submit_candidate(
        self,
        doc_id: str,
        raw_text: str,
        source_id: str,
        original_url: str,
        revision_or_version: str,
        publisher_or_author: str,
        license_id: str,
        license_url: str,
        attribution_required: bool,
        attribution_text: str,
        share_alike_required: bool,
        language: str,
        domain: str,
        document_group_id: Optional[str] = None,
        retrieval_timestamp_utc: Optional[str] = None,
        extra_processing_steps: Optional[List[Dict[str, str]]] = None,
        is_synthetic: bool = False,
        is_dev_fixture: bool = False,
    ) -> Dict[str, Any]:
        """
        Normalizes a raw source text and stages it ONLY into candidates.jsonl as PENDING_REVIEW.
        Never writes candidates directly into approved manifests and never auto-approves.
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        retrieval_ts = retrieval_timestamp_utc or now_utc
        raw_sha = compute_raw_sha256(raw_text)
        norm_text = normalize_pretrain_text(raw_text)
        norm_sha = compute_normalized_sha256(norm_text)

        history = [
            {
                "step": "raw_intake_and_nfc_normalization",
                "timestamp_utc": now_utc,
                "note": "Unicode NFC normalization, CRLF->LF, indent-safe line cleanup.",
            }
        ]
        if extra_processing_steps:
            history.extend(extra_processing_steps)

        candidate = {
            "doc_id": doc_id,
            "document_group_id": document_group_id or source_id,
            "source_id": source_id,
            "original_url": original_url,
            "revision_or_version": revision_or_version,
            "publisher_or_author": publisher_or_author,
            "license_id": license_id,
            "license_url": license_url,
            "attribution_required": bool(attribution_required),
            "attribution_text": attribution_text,
            "share_alike_required": bool(share_alike_required),
            "retrieval_timestamp_utc": retrieval_ts,
            "raw_source_sha256": raw_sha,
            "normalized_content_sha256": norm_sha,
            "processing_history": history,
            "approval_status": APPROVAL_STATUS_PENDING,
            "assigned_split": STAGING_SPLIT,
            "reviewer": None,
            "reviewed_at_utc": None,
            "review_notes": "",
            "language": language,
            "domain": domain,
            "char_count": len(norm_text),
            "utf8_bytes": len(norm_text.encode("utf-8")),
            "is_synthetic": bool(is_synthetic),
            "is_dev_fixture": bool(is_dev_fixture),
            "text": norm_text,
        }

        ok, errs = validate_pretrain_document(
            candidate, require_approved=False, min_chars=self.min_chars
        )
        if not ok:
            raise ValueError(f"Candidate '{doc_id}' failed intake schema validation: {'; '.join(errs)}")

        existing = _read_jsonl(self.candidates_path)
        if any(c.get("doc_id") == doc_id for c in existing):
            raise ValueError(f"Duplicate candidate doc_id '{doc_id}' already in staging.")

        existing.append(candidate)
        _write_jsonl(self.candidates_path, existing)
        return candidate

    def _load_all_approved(self) -> Dict[str, List[Dict[str, Any]]]:
        return {split: _read_jsonl(self.manifest_path(split)) for split in VALID_SPLITS}

    def _resolve_split_for_group(
        self,
        group_id: str,
        approved_by_split: Dict[str, List[Dict[str, Any]]],
        requested_split: Optional[str] = None,
    ) -> str:
        """
        Ensures every document sharing `document_group_id` maps consistently to ONE split.
        """
        bound_splits: Set[str] = set()
        for sp, recs in approved_by_split.items():
            for rec in recs:
                if rec.get("document_group_id") == group_id:
                    bound_splits.add(sp)
        if len(bound_splits) > 1:
            raise RuntimeError(f"Existing cross-split group contamination for '{group_id}': {bound_splits}")
        if bound_splits:
            existing_split = next(iter(bound_splits))
            if requested_split and requested_split != existing_split:
                raise ValueError(
                    f"Cannot place doc in split '{requested_split}': group '{group_id}' "
                    f"is already locked to split '{existing_split}' (anti-leakage guard)."
                )
            return existing_split
        if requested_split:
            if requested_split not in VALID_SPLITS:
                raise ValueError(f"Invalid split: {requested_split!r}")
            return requested_split
        return assign_document_group_split(group_id, seed=self.split_seed)

    def approve_candidate(
        self,
        doc_id: str,
        reviewer: str,
        review_notes: str = "",
        split_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Promotes a staged candidate to an approved pretraining split manifest AFTER:
        1. Explicit human reviewer check (rejects empty/automated reviewer names).
        2. Full schema, license, attribution, and SHA-256 verification.
        3. Exact SHA-256 and near-duplicate shingle overlap blocking across all splits.
        4. Document-group split integrity check.
        """
        clean_reviewer = (reviewer or "").strip()
        if not clean_reviewer or "auto" in clean_reviewer.lower():
            raise ValueError("Human reviewer attribution is required; automated approvers are blocked.")

        candidates = _read_jsonl(self.candidates_path)
        target_idx = next((i for i, c in enumerate(candidates) if c.get("doc_id") == doc_id), None)
        if target_idx is None:
            raise KeyError(f"Candidate '{doc_id}' not found in {self.candidates_path}")

        cand = dict(candidates[target_idx])
        approved_by_split = self._load_all_approved()

        # Check exact and near duplicates across ALL approved documents
        cand_norm_sha = cand.get("normalized_content_sha256")
        cand_shingles = compute_word_shingles(cand.get("text", ""))

        for sp, recs in approved_by_split.items():
            for existing in recs:
                if existing.get("doc_id") == doc_id:
                    raise ValueError(f"Document '{doc_id}' is already approved in split '{sp}'.")
                if existing.get("normalized_content_sha256") == cand_norm_sha:
                    raise ValueError(
                        f"Exact content duplicate of approved doc '{existing.get('doc_id')}' in split '{sp}'."
                    )
                sim = shingle_jaccard_similarity(cand_shingles, compute_word_shingles(existing.get("text", "")))
                if sim >= self.near_dup_threshold:
                    raise ValueError(
                        f"Near-duplicate detected (Jaccard={sim:.3f} >= {self.near_dup_threshold:.2f}) "
                        f"against '{existing.get('doc_id')}' in split '{sp}'."
                    )

        target_split = self._resolve_split_for_group(
            cand["document_group_id"], approved_by_split, requested_split=split_override
        )
        now_utc = datetime.now(timezone.utc).isoformat()
        cand["approval_status"] = APPROVAL_STATUS_APPROVED
        cand["assigned_split"] = target_split
        cand["reviewer"] = clean_reviewer
        cand["reviewed_at_utc"] = now_utc
        cand["review_notes"] = review_notes
        cand["processing_history"] = list(cand.get("processing_history", [])) + [
            {
                "step": "human_approval_gate",
                "timestamp_utc": now_utc,
                "note": f"Approved for split '{target_split}' by reviewer '{clean_reviewer}'.",
            }
        ]

        ok, errs = validate_pretrain_document(
            cand,
            require_approved=True,
            expected_split=target_split,
            min_chars=self.min_chars,
        )
        if not ok:
            raise ValueError(f"Candidate '{doc_id}' rejected by approval validator: {'; '.join(errs)}")

        approved_by_split[target_split].append(cand)
        _write_jsonl(self.manifest_path(target_split), approved_by_split[target_split])

        # Remove promoted item from pending staging queue
        remaining = [c for i, c in enumerate(candidates) if i != target_idx]
        _write_jsonl(self.candidates_path, remaining)
        self.write_provenance_summary()
        return cand

    def reject_candidate(self, doc_id: str, reviewer: str, reason: str) -> Dict[str, Any]:
        """Moves a staged candidate to rejected.jsonl cleanly."""
        if not (reviewer or "").strip() or not (reason or "").strip():
            raise ValueError("Rejection requires non-empty 'reviewer' and 'reason'.")
        candidates = _read_jsonl(self.candidates_path)
        target_idx = next((i for i, c in enumerate(candidates) if c.get("doc_id") == doc_id), None)
        if target_idx is None:
            raise KeyError(f"Candidate '{doc_id}' not found in {self.candidates_path}")

        cand = dict(candidates[target_idx])
        now_utc = datetime.now(timezone.utc).isoformat()
        cand["approval_status"] = APPROVAL_STATUS_REJECTED
        cand["assigned_split"] = STAGING_SPLIT
        cand["reviewer"] = reviewer.strip()
        cand["reviewed_at_utc"] = now_utc
        cand["review_notes"] = reason.strip()

        rejected = _read_jsonl(self.rejected_path)
        rejected.append(cand)
        _write_jsonl(self.rejected_path, rejected)

        remaining = [c for i, c in enumerate(candidates) if i != target_idx]
        _write_jsonl(self.candidates_path, remaining)
        self.write_provenance_summary()
        return cand

    def write_provenance_summary(self) -> Dict[str, Any]:
        summary = audit_pretrain_corpus(
            manifests_dir=self.manifests_dir,
            staging_dir=self.staging_dir,
            min_chars=self.min_chars,
        )
        os.makedirs(self.manifests_dir, exist_ok=True)
        with open(self.provenance_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary


def audit_pretrain_corpus(
    manifests_dir: str = DEFAULT_PRETRAIN_MANIFESTS_DIR,
    staging_dir: str = DEFAULT_PRETRAIN_STAGING_DIR,
    tokenizer: Any = None,
    min_chars: int = 50,
    near_dup_threshold: float = NEAR_DUPLICATE_JACCARD_THRESHOLD,
) -> Dict[str, Any]:
    """
    Produces a complete, honest audit report of raw-text pretraining documents,
    separating approved vs pending vs rejected counts, tokens/bytes, licenses,
    provenance completeness, exact/near duplicates, and document-level cross-split leakage.
    """
    split_records: Dict[str, List[Dict[str, Any]]] = {}
    validation_errors: List[str] = []
    license_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    split_stats: Dict[str, Dict[str, Any]] = {}

    group_sets: Dict[str, Set[str]] = {}
    sha_sets: Dict[str, Set[str]] = {}
    url_sets: Dict[str, Set[str]] = {}
    all_shingles: List[Tuple[str, str, Set[int]]] = []

    total_approved_docs = 0
    total_utf8_bytes = 0
    total_tokens = 0
    complete_provenance_docs = 0

    for sp in VALID_SPLITS:
        path = os.path.join(manifests_dir, f"pretrain_{sp}.jsonl")
        recs = _read_jsonl(path)
        split_records[sp] = recs
        sp_bytes = 0
        sp_tokens = 0
        sp_groups: Set[str] = set()
        sp_shas: Set[str] = set()
        sp_urls: Set[str] = set()

        for rec in recs:
            total_approved_docs += 1
            ok, errs = validate_pretrain_document(
                rec, require_approved=True, expected_split=sp, min_chars=min_chars
            )
            if not ok:
                validation_errors.extend([f"{sp}:{rec.get('doc_id', '?')}: {e}" for e in errs])
            else:
                complete_provenance_docs += 1

            txt = rec.get("text", "")
            b_len = len(txt.encode("utf-8"))
            sp_bytes += b_len
            total_utf8_bytes += b_len

            if tokenizer is not None:
                n_tok = len(tokenizer.encode_text(txt))
                sp_tokens += n_tok
                total_tokens += n_tok

            license_counts[str(rec.get("license_id", "UNKNOWN"))] += 1
            domain_counts[str(rec.get("domain", "unspecified"))] += 1
            language_counts[str(rec.get("language", "unspecified"))] += 1

            sp_groups.add(str(rec.get("document_group_id", "")))
            sp_shas.add(str(rec.get("normalized_content_sha256", "")))
            sp_urls.add(str(rec.get("original_url", "")))
            all_shingles.append((sp, str(rec.get("doc_id", "?")), compute_word_shingles(txt)))

        group_sets[sp] = sp_groups
        sha_sets[sp] = sp_shas
        url_sets[sp] = sp_urls
        split_stats[sp] = {
            "documents": len(recs),
            "utf8_bytes": sp_bytes,
            "tokens": sp_tokens if tokenizer is not None else None,
        }

    # Pending & rejected staging counts
    pending_recs = _read_jsonl(os.path.join(staging_dir, "candidates.jsonl"))
    rejected_recs = _read_jsonl(os.path.join(staging_dir, "rejected.jsonl"))

    # Cross-split leakage checks (doc_group, normalized SHA-256, original URL)
    def _pair_overlap(sets_by_split: Dict[str, Set[str]]) -> Dict[str, int]:
        return {
            "train_val": len(sets_by_split["train"] & sets_by_split["val"]),
            "train_test": len(sets_by_split["train"] & sets_by_split["test"]),
            "val_test": len(sets_by_split["val"] & sets_by_split["test"]),
        }

    group_overlap = _pair_overlap(group_sets)
    sha_overlap = _pair_overlap(sha_sets)
    url_overlap = _pair_overlap(url_sets)

    # Shingle near-duplicate scan across approved docs
    near_dup_pairs: List[Dict[str, Any]] = []
    n_docs = len(all_shingles)
    for i in range(n_docs):
        sp_i, id_i, sh_i = all_shingles[i]
        for j in range(i + 1, n_docs):
            sp_j, id_j, sh_j = all_shingles[j]
            sim = shingle_jaccard_similarity(sh_i, sh_j)
            if sim >= near_dup_threshold:
                near_dup_pairs.append(
                    {"doc_a": f"{sp_i}:{id_i}", "doc_b": f"{sp_j}:{id_j}", "jaccard": round(sim, 3)}
                )

    total_leakage = sum(group_overlap.values()) + sum(sha_overlap.values()) + sum(url_overlap.values())

    return {
        "schema_version": "moon_pretrain_corpus_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ownership_policy": "STRICT_SOVEREIGN_RANDOM_INIT_ONLY",
        "approved_documents": total_approved_docs,
        "pending_review_documents": len(pending_recs),
        "rejected_documents": len(rejected_recs),
        "total_utf8_bytes": total_utf8_bytes,
        "total_tokens": total_tokens if tokenizer is not None else None,
        "provenance_completeness_pct": round((complete_provenance_docs / max(1, total_approved_docs)) * 100.0, 2)
        if total_approved_docs > 0
        else 0.0,
        "split_breakdown": split_stats,
        "license_distribution": dict(license_counts),
        "domain_distribution": dict(domain_counts),
        "language_distribution": dict(language_counts),
        "leakage": {
            "document_group_overlap": group_overlap,
            "normalized_sha256_overlap": sha_overlap,
            "original_url_overlap": url_overlap,
            "total_cross_split_leakage": total_leakage,
        },
        "near_duplicates": {
            "threshold": near_dup_threshold,
            "detected_count": len(near_dup_pairs),
            "pairs": near_dup_pairs,
        },
        "validation_errors": validation_errors,
        "clean_zero_leakage": (total_leakage == 0 and len(validation_errors) == 0 and len(near_dup_pairs) == 0),
    }
