"""
datasets/pretrain/pipeline.py
Fail-Closed Sovereign Raw-Text Corpus Intake, Immutable Snapshot Store, Human Review Gate,
Document-Level Splitting, Scalable MinHash LSH Audit & Streaming Loader.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from datasets.pretrain.dedup import MinHashLSHIndex
from datasets.pretrain.schema import (
    APPROVAL_STATUS_APPROVED,
    APPROVAL_STATUS_PENDING,
    APPROVAL_STATUS_REJECTED,
    NEAR_DUPLICATE_JACCARD_THRESHOLD,
    PRETRAIN_APPROVED_LICENSES,
    STAGING_SPLIT,
    VALID_SPLITS,
    compute_normalized_sha256,
    compute_raw_sha256,
    normalize_pretrain_text,
    validate_license_components,
    validate_pretrain_document,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_PRETRAIN_STAGING_DIR = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "staging")
DEFAULT_PRETRAIN_MANIFESTS_DIR = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "manifests")
DEFAULT_PRETRAIN_SNAPSHOTS_DIR = os.path.join(PROJECT_ROOT, "datasets", "pretrain", "snapshots")


def assign_document_group_split(document_group_id: str, seed: int = 42) -> str:
    """
    Deterministically assigns a document group to train (80%), val (10%), or test (10%)
    so chunks or sibling sections of the same work never leak across splits.
    """
    key = f"{seed}:{document_group_id.strip().lower()}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _iter_jsonl_raw(path: str) -> Iterator[Dict[str, Any]]:
    """Streaming JSONL line reader avoiding loading full manifests into Python memory."""
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL line {line_num} in {path}: {exc}") from exc


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    return list(_iter_jsonl_raw(path))


def atomic_replace_file(
    tmp_path: str,
    target_path: str,
    *,
    retries: int = 5,
    base_delay_s: float = 0.02,
) -> None:
    """
    Atomically replaces target_path with tmp_path, retrying briefly on transient
    Windows PermissionError (e.g., AV/indexer holding a newly written temp file).
    """
    last_exc: Optional[OSError] = None
    for attempt in range(max(1, retries)):
        try:
            os.replace(tmp_path, target_path)
            return
        except PermissionError as exc:
            last_exc = exc
            if os.name != "nt" or attempt + 1 >= retries:
                raise
            time.sleep(base_delay_s * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def _atomic_write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp_{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        atomic_replace_file(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def iter_pretrain_manifest(
    manifest_path: str,
    verify_approved: bool = True,
    expected_split: Optional[str] = None,
    min_chars: int = 50,
    base_dir: Optional[str] = None,
    require_snapshot: bool = False,
) -> Iterator[Dict[str, Any]]:
    """
    Memory-bounded streaming iterator over a pretraining JSONL manifest.
    Performs fail-closed schema, license evidence, snapshot, and SHA-256 checks per record.
    """
    for line_num, rec in enumerate(_iter_jsonl_raw(manifest_path), start=1):
        if verify_approved:
            ok, errs = validate_pretrain_document(
                rec,
                require_approved=True,
                expected_split=expected_split,
                min_chars=min_chars,
                base_dir=base_dir,
                require_snapshot=require_snapshot,
            )
            if not ok:
                raise ValueError(
                    f"Fail-closed rejection reading {manifest_path} line {line_num}: {'; '.join(errs)}"
                )
        yield rec


def _lookup_doc_text(manifest_path: str, target_doc_id: str) -> Optional[str]:
    """Streams manifest to fetch only one matched candidate's text for two-stage LSH confirmation."""
    for rec in _iter_jsonl_raw(manifest_path):
        if rec.get("doc_id") == target_doc_id:
            return rec.get("text")
    return None


class PretrainCorpusPipeline:
    """
    Manages candidate raw-text staging, content-addressed immutable raw snapshots,
    human review approvals/rejections, MinHash LSH deduplication, and split integrity.
    """

    def __init__(
        self,
        staging_dir: str = DEFAULT_PRETRAIN_STAGING_DIR,
        manifests_dir: str = DEFAULT_PRETRAIN_MANIFESTS_DIR,
        snapshots_dir: Optional[str] = None,
        base_dir: Optional[str] = None,
        split_seed: int = 42,
        near_dup_threshold: float = NEAR_DUPLICATE_JACCARD_THRESHOLD,
        min_chars: int = 50,
    ):
        self.staging_dir = staging_dir
        self.manifests_dir = manifests_dir
        if snapshots_dir is not None:
            self.snapshots_dir = snapshots_dir
        elif os.path.normpath(manifests_dir) == os.path.normpath(DEFAULT_PRETRAIN_MANIFESTS_DIR):
            self.snapshots_dir = DEFAULT_PRETRAIN_SNAPSHOTS_DIR
        else:
            self.snapshots_dir = os.path.join(os.path.dirname(manifests_dir), "snapshots")

        if base_dir is not None:
            self.base_dir = base_dir
        elif os.path.normpath(manifests_dir) == os.path.normpath(DEFAULT_PRETRAIN_MANIFESTS_DIR):
            self.base_dir = PROJECT_ROOT
        else:
            self.base_dir = os.path.dirname(manifests_dir)

        self.split_seed = split_seed
        self.near_dup_threshold = near_dup_threshold
        self.min_chars = min_chars

        self.candidates_path = os.path.join(self.staging_dir, "candidates.jsonl")
        self.rejected_path = os.path.join(self.staging_dir, "rejected.jsonl")
        self.provenance_path = os.path.join(self.manifests_dir, "pretrain_provenance.json")

        os.makedirs(self.staging_dir, exist_ok=True)
        os.makedirs(self.manifests_dir, exist_ok=True)
        os.makedirs(os.path.join(self.snapshots_dir, "sha256"), exist_ok=True)

    def manifest_path(self, split: str) -> str:
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported pretraining split: {split!r}")
        return os.path.join(self.manifests_dir, f"pretrain_{split}.jsonl")

    def _store_immutable_raw_snapshot(self, raw_bytes: bytes) -> Tuple[str, str]:
        """Stores immutable content-addressed raw bytes and returns (relpath_to_base_dir, sha256)."""
        raw_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
        bucket_dir = os.path.join(self.snapshots_dir, "sha256", raw_sha[:2])
        os.makedirs(bucket_dir, exist_ok=True)
        snap_abs = os.path.join(bucket_dir, f"{raw_sha}.bin")
        if os.path.isfile(snap_abs):
            # Verify existing immutable snapshot matches SHA-256 bit-for-bit without overwriting
            h = hashlib.sha256()
            with open(snap_abs, "rb") as rf:
                while chunk := rf.read(65536):
                    h.update(chunk)
            if h.hexdigest().lower() != raw_sha:
                raise RuntimeError(f"Corrupt pre-existing snapshot blob at {snap_abs}")
        else:
            tmp_abs = f"{snap_abs}.tmp_{os.getpid()}"
            try:
                with open(tmp_abs, "wb") as wf:
                    wf.write(raw_bytes)
                    wf.flush()
                    os.fsync(wf.fileno())
                atomic_replace_file(tmp_abs, snap_abs)
            finally:
                if os.path.exists(tmp_abs):
                    try:
                        os.remove(tmp_abs)
                    except OSError:
                        pass
        try:
            relpath = os.path.relpath(snap_abs, self.base_dir).replace("\\", "/")
        except ValueError:
            relpath = snap_abs.replace("\\", "/")
        return relpath, raw_sha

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
        raw_bytes: Optional[bytes] = None,
        license_evidence: Optional[Dict[str, Any]] = None,
        license_components: Optional[List[Dict[str, Any]]] = None,
        excluded_assets: Optional[List[Dict[str, Any]]] = None,
        is_synthetic: bool = False,
        is_dev_fixture: bool = False,
    ) -> Dict[str, Any]:
        """
        Stores immutable raw-source bytes cleanly, normalizes text, and stages candidate into
        candidates.jsonl as PENDING_REVIEW (never writes approved manifests directly).
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        retrieval_ts = retrieval_timestamp_utc or now_utc
        raw_payload = raw_bytes if raw_bytes is not None else (raw_text or "").encode("utf-8")
        snap_relpath, raw_sha = self._store_immutable_raw_snapshot(raw_payload)

        norm_text = normalize_pretrain_text(raw_text)
        norm_sha = compute_normalized_sha256(norm_text)

        history = [
            {
                "step": "immutable_snapshot_and_nfc_normalization",
                "timestamp_utc": now_utc,
                "note": f"Persisted raw bytes at '{snap_relpath}' (sha256={raw_sha[:12]}...) and normalized text.",
            }
        ]
        if extra_processing_steps:
            history.extend(extra_processing_steps)

        if license_evidence is None:
            lic_ev = {
                "verification_method": "owner_original_copyright" if license_id == "CustomSovereign" else "publisher_terms_page",
                "evidence_url": license_url,
                "evidence_excerpt": attribution_text or f"Declared open license {license_id} on {original_url}",
                "redistribution_permitted": True,
                "training_permitted": True,
                "human_verified": False,
            }
        else:
            lic_ev = dict(license_evidence)
            lic_ev["human_verified"] = False  # Intake never pre-certifies human license verification

        candidate = {
            "doc_id": doc_id,
            "document_group_id": document_group_id or source_id,
            "source_id": source_id,
            "original_url": original_url,
            "revision_or_version": revision_or_version,
            "publisher_or_author": publisher_or_author,
            "license_id": license_id,
            "license_url": license_url,
            "license_evidence": lic_ev,
            "attribution_required": bool(attribution_required),
            "attribution_text": attribution_text,
            "share_alike_required": bool(share_alike_required),
            "retrieval_timestamp_utc": retrieval_ts,
            "raw_source_sha256": raw_sha,
            "raw_snapshot_relpath": snap_relpath,
            "raw_snapshot_sha256": raw_sha,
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
            "raw_bytes_count": len(raw_payload),
            "is_synthetic": bool(is_synthetic),
            "is_dev_fixture": bool(is_dev_fixture),
            "text": norm_text,
        }
        if license_components is not None:
            candidate["license_components"] = [dict(c) if isinstance(c, dict) else c for c in license_components]
        if excluded_assets is not None:
            candidate["excluded_assets"] = [dict(a) if isinstance(a, dict) else a for a in excluded_assets]

        ok, errs = validate_pretrain_document(
            candidate,
            require_approved=False,
            min_chars=self.min_chars,
            base_dir=self.base_dir,
            require_snapshot=True,
        )
        if not ok:
            raise ValueError(f"Candidate '{doc_id}' failed intake schema validation: {'; '.join(errs)}")

        for existing in _iter_jsonl_raw(self.candidates_path):
            if existing.get("doc_id") == doc_id:
                raise ValueError(f"Duplicate candidate doc_id '{doc_id}' already in staging.")

        candidates = _read_jsonl(self.candidates_path)
        candidates.append(candidate)
        _atomic_write_jsonl(self.candidates_path, candidates)
        return candidate

    def approve_candidate(
        self,
        doc_id: str,
        reviewer: str,
        review_notes: str = "",
        split_override: Optional[str] = None,
        verify_human_license: bool = True,
    ) -> Dict[str, Any]:
        """
        Promotes a staged candidate after explicit human reviewer license verification,
        immutable raw-snapshot SHA-256 verification, exact-SHA & LSH MinHash duplicate screening,
        and document-group split isolation.
        """
        clean_reviewer = (reviewer or "").strip()
        if not clean_reviewer or "auto" in clean_reviewer.lower():
            raise ValueError("Human reviewer attribution is required; automated approvers are blocked.")
        if not verify_human_license:
            raise ValueError("Human license verification sign-off cannot be disabled for approval.")

        candidates = _read_jsonl(self.candidates_path)
        target_idx = next((i for i, c in enumerate(candidates) if c.get("doc_id") == doc_id), None)
        if target_idx is None:
            raise KeyError(f"Candidate '{doc_id}' not found in {self.candidates_path}")

        cand = dict(candidates[target_idx])
        cand_norm_sha = cand.get("normalized_content_sha256")
        cand_group = cand.get("document_group_id")

        # Streaming scan across existing approved manifests (zero full-corpus text accumulation)
        bound_splits: Set[str] = set()
        lsh = MinHashLSHIndex(jaccard_threshold=self.near_dup_threshold)
        doc_split_lookup: Dict[str, str] = {}

        for sp in VALID_SPLITS:
            mp = self.manifest_path(sp)
            for existing in _iter_jsonl_raw(mp):
                ex_id = str(existing.get("doc_id", "?"))
                if ex_id == doc_id:
                    raise ValueError(f"Document '{doc_id}' is already approved in split '{sp}'.")
                if existing.get("normalized_content_sha256") == cand_norm_sha:
                    raise ValueError(
                        f"Exact content duplicate of approved doc '{ex_id}' in split '{sp}'."
                    )
                if existing.get("document_group_id") == cand_group:
                    bound_splits.add(sp)
                doc_key = f"{sp}:{ex_id}"
                doc_split_lookup[doc_key] = sp
                lsh.add_document(
                    doc_key=doc_key,
                    text=existing.get("text", ""),
                    metadata={"split": sp, "doc_id": ex_id},
                )

        if len(bound_splits) > 1:
            raise RuntimeError(f"Existing cross-split group contamination for '{cand_group}': {bound_splits}")

        if bound_splits:
            existing_split = next(iter(bound_splits))
            if split_override and split_override != existing_split:
                raise ValueError(
                    f"Cannot place doc in split '{split_override}': group '{cand_group}' "
                    f"is already locked to split '{existing_split}' (anti-leakage guard)."
                )
            target_split = existing_split
        elif split_override:
            if split_override not in VALID_SPLITS:
                raise ValueError(f"Invalid split: {split_override!r}")
            target_split = split_override
        else:
            target_split = assign_document_group_split(cand_group, seed=self.split_seed)

        # Two-stage LSH candidate lookup + lazy text confirmation
        def _lazy_loader(doc_key: str) -> Optional[str]:
            sp_name, _, d_id = doc_key.partition(":")
            return _lookup_doc_text(self.manifest_path(sp_name), d_id)

        near_match = lsh.find_near_duplicate(cand.get("text", ""), load_text_fn=_lazy_loader)
        if near_match is not None:
            meta = near_match["metadata"]
            raise ValueError(
                f"Near-duplicate detected (Jaccard={near_match['confirmed_jaccard']:.3f} >= "
                f"{self.near_dup_threshold:.2f}) against '{meta.get('doc_id')}' in split '{meta.get('split')}'."
            )

        now_utc = datetime.now(timezone.utc).isoformat()
        cand["approval_status"] = APPROVAL_STATUS_APPROVED
        cand["assigned_split"] = target_split
        cand["reviewer"] = clean_reviewer
        cand["reviewed_at_utc"] = now_utc
        cand["review_notes"] = review_notes
        ev = dict(cand.get("license_evidence") or {})
        ev["human_verified"] = True
        ev["verified_by"] = clean_reviewer
        ev["verified_at_utc"] = now_utc
        cand["license_evidence"] = ev
        cand["processing_history"] = list(cand.get("processing_history", [])) + [
            {
                "step": "human_approval_and_license_verification_gate",
                "timestamp_utc": now_utc,
                "note": f"Approved for split '{target_split}' after license & snapshot check by '{clean_reviewer}'.",
            }
        ]

        ok, errs = validate_pretrain_document(
            cand,
            require_approved=True,
            expected_split=target_split,
            min_chars=self.min_chars,
            base_dir=self.base_dir,
            require_snapshot=True,
        )
        if not ok:
            raise ValueError(f"Candidate '{doc_id}' rejected by approval validator: {'; '.join(errs)}")

        split_recs = _read_jsonl(self.manifest_path(target_split))
        split_recs.append(cand)
        _atomic_write_jsonl(self.manifest_path(target_split), split_recs)

        remaining = [c for i, c in enumerate(candidates) if i != target_idx]
        _atomic_write_jsonl(self.candidates_path, remaining)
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
        _atomic_write_jsonl(self.rejected_path, rejected)

        remaining = [c for i, c in enumerate(candidates) if i != target_idx]
        _atomic_write_jsonl(self.candidates_path, remaining)
        self.write_provenance_summary()
        return cand

    def write_provenance_summary(self) -> Dict[str, Any]:
        summary = audit_pretrain_corpus(
            manifests_dir=self.manifests_dir,
            staging_dir=self.staging_dir,
            base_dir=self.base_dir,
            min_chars=self.min_chars,
        )
        os.makedirs(self.manifests_dir, exist_ok=True)
        tmp_p = f"{self.provenance_path}.tmp_{os.getpid()}"
        try:
            with open(tmp_p, "w", encoding="utf-8", newline="\n") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            atomic_replace_file(tmp_p, self.provenance_path)
        finally:
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass
        return summary


def audit_pretrain_corpus(
    manifests_dir: str = DEFAULT_PRETRAIN_MANIFESTS_DIR,
    staging_dir: str = DEFAULT_PRETRAIN_STAGING_DIR,
    tokenizer: Any = None,
    min_chars: int = 50,
    near_dup_threshold: float = NEAR_DUPLICATE_JACCARD_THRESHOLD,
    base_dir: Optional[str] = None,
    require_snapshots: bool = False,
) -> Dict[str, Any]:
    """
    Streaming, memory-bounded audit report for raw-text pretraining documents using
    exact SHA-256 tracking and MinHash LSH near-duplicate detection.
    """
    validation_errors: List[str] = []
    license_counts: Counter[str] = Counter()
    license_component_counts: Counter[str] = Counter()
    docs_with_multi_components = 0
    domain_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    split_stats: Dict[str, Dict[str, Any]] = {}

    group_sets: Dict[str, Set[str]] = {}
    sha_sets: Dict[str, Set[str]] = {}
    url_sets: Dict[str, Set[str]] = {}
    lsh = MinHashLSHIndex(jaccard_threshold=near_dup_threshold)

    total_approved_docs = 0
    total_utf8_bytes = 0
    total_tokens = 0
    complete_provenance_docs = 0
    approved_human_verified_license_docs = 0
    snapshots_verified = 0
    snapshots_expected = 0
    exact_duplicates_in_approved = 0
    seen_all_norm_shas: Set[str] = set()

    effective_base = base_dir or (
        PROJECT_ROOT
        if os.path.normpath(manifests_dir) == os.path.normpath(DEFAULT_PRETRAIN_MANIFESTS_DIR)
        else os.path.dirname(manifests_dir)
    )

    for sp in VALID_SPLITS:
        path = os.path.join(manifests_dir, f"pretrain_{sp}.jsonl")
        sp_docs = 0
        sp_bytes = 0
        sp_tokens = 0
        sp_groups: Set[str] = set()
        sp_shas: Set[str] = set()
        sp_urls: Set[str] = set()

        for rec in _iter_jsonl_raw(path):
            sp_docs += 1
            total_approved_docs += 1
            has_snap = bool(rec.get("raw_snapshot_relpath"))
            if has_snap:
                snapshots_expected += 1
            ok, errs = validate_pretrain_document(
                rec,
                require_approved=True,
                expected_split=sp,
                min_chars=min_chars,
                base_dir=effective_base,
                require_snapshot=require_snapshots,
            )
            if not ok:
                validation_errors.extend([f"{sp}:{rec.get('doc_id', '?')}: {e}" for e in errs])
            else:
                complete_provenance_docs += 1
                if has_snap:
                    snapshots_verified += 1
                rec_ev = rec.get("license_evidence")
                if (
                    isinstance(rec_ev, dict)
                    and rec_ev.get("evidence_url")
                    and rec_ev.get("evidence_excerpt")
                    and rec_ev.get("human_verified") is True
                ):
                    approved_human_verified_license_docs += 1

            txt = rec.get("text", "")
            b_len = len(txt.encode("utf-8"))
            sp_bytes += b_len
            total_utf8_bytes += b_len

            if tokenizer is not None:
                n_tok = len(tokenizer.encode_text(txt))
                sp_tokens += n_tok
                total_tokens += n_tok

            norm_sha = str(rec.get("normalized_content_sha256", ""))
            if norm_sha in seen_all_norm_shas:
                exact_duplicates_in_approved += 1
            else:
                seen_all_norm_shas.add(norm_sha)

            license_counts[str(rec.get("license_id", "UNKNOWN"))] += 1
            comps = rec.get("license_components")
            if isinstance(comps, list) and comps:
                if len(comps) > 1:
                    docs_with_multi_components += 1
                for comp in comps:
                    if isinstance(comp, dict):
                        license_component_counts[str(comp.get("license_id", "UNKNOWN"))] += 1
            domain_counts[str(rec.get("domain", "unspecified"))] += 1
            language_counts[str(rec.get("language", "unspecified"))] += 1

            sp_groups.add(str(rec.get("document_group_id", "")))
            sp_shas.add(norm_sha)
            sp_urls.add(str(rec.get("original_url", "")))

            # Index ONLY fixed MinHash signature (960 B/doc) cleanly in streaming pass
            lsh.add_document(doc_key=f"{sp}:{rec.get('doc_id', '?')}", text=txt)

        group_sets[sp] = sp_groups
        sha_sets[sp] = sp_shas
        url_sets[sp] = sp_urls
        split_stats[sp] = {
            "documents": sp_docs,
            "utf8_bytes": sp_bytes,
            "tokens": sp_tokens if tokenizer is not None else None,
        }

    # Streaming scan of staging & rejected counts:
    # Distinguish metadata merely attached at intake from human-verified license evidence
    # and track share-alike items needing additional legal review.
    pending_count = 0
    pending_component_counts: Counter[str] = Counter()
    pending_docs_with_multi_components = 0
    pending_license_component_warnings: List[Dict[str, Any]] = []
    candidates_with_attached_license_evidence = 0
    candidates_with_human_verified_license_evidence = 0
    candidates_requiring_share_alike_review = 0
    pending_lang_counts: Counter[str] = Counter()
    pending_domain_counts: Counter[str] = Counter()
    for cand in _iter_jsonl_raw(os.path.join(staging_dir, "candidates.jsonl")):
        pending_count += 1
        cand_id = str(cand.get("doc_id", "?"))
        component_sa_required = False
        if "license_components" in cand:
            pending_comps = cand.get("license_components")
            if not isinstance(pending_comps, list) or len(pending_comps) == 0:
                pending_license_component_warnings.append(
                    {
                        "doc_id": cand_id,
                        "component_index": None,
                        "message": "Invalid 'license_components': expected a non-empty list of component objects.",
                    }
                )
            else:
                if len(pending_comps) > 1:
                    pending_docs_with_multi_components += 1
                for comp_idx, comp in enumerate(pending_comps):
                    if not isinstance(comp, dict):
                        pending_license_component_warnings.append(
                            {
                                "doc_id": cand_id,
                                "component_index": comp_idx,
                                "message": f"Malformed license_components[{comp_idx}]: expected a JSON object, got {type(comp).__name__}.",
                            }
                        )
                        continue
                    comp_lic = str(comp.get("license_id", "UNKNOWN"))
                    pending_component_counts[comp_lic] += 1
                    lic_meta = PRETRAIN_APPROVED_LICENSES.get(comp_lic)
                    if comp.get("included_in_training_text") is True and (
                        comp.get("share_alike_required") is True
                        or (lic_meta is not None and bool(lic_meta.get("share_alike")))
                    ):
                        component_sa_required = True
                comp_errs = validate_license_components(pending_comps)
                for err in comp_errs:
                    if "expected a JSON object" in err or "must be a JSON object" in err:
                        continue
                    idx_match = None
                    if err.startswith("license_components["):
                        bracket_end = err.find("]")
                        if bracket_end > 19 and err[19:bracket_end].isdigit():
                            idx_match = int(err[19:bracket_end])
                    pending_license_component_warnings.append(
                        {
                            "doc_id": cand_id,
                            "component_index": idx_match,
                            "message": err,
                        }
                    )
        pending_lang_counts[str(cand.get("language", "unspecified"))] += 1
        pending_domain_counts[str(cand.get("domain", "unspecified"))] += 1
        ev = cand.get("license_evidence")
        has_attached = isinstance(ev, dict) and bool(ev.get("evidence_url")) and bool(ev.get("evidence_excerpt"))
        if has_attached:
            candidates_with_attached_license_evidence += 1
            if ev.get("human_verified") is True:
                candidates_with_human_verified_license_evidence += 1
        if (
            cand.get("share_alike_required") is True
            or (isinstance(ev, dict) and ev.get("share_alike_review_required") is True)
            or component_sa_required
        ):
            candidates_requiring_share_alike_review += 1

    rejected_count = sum(1 for _ in _iter_jsonl_raw(os.path.join(staging_dir, "rejected.jsonl")))

    def _pair_overlap(sets_by_split: Dict[str, Set[str]]) -> Dict[str, int]:
        return {
            "train_val": len(sets_by_split["train"] & sets_by_split["val"]),
            "train_test": len(sets_by_split["train"] & sets_by_split["test"]),
            "val_test": len(sets_by_split["val"] & sets_by_split["test"]),
        }

    group_overlap = _pair_overlap(group_sets)
    sha_overlap = _pair_overlap(sha_sets)
    url_overlap = _pair_overlap(url_sets)
    total_leakage = sum(group_overlap.values()) + sum(sha_overlap.values()) + sum(url_overlap.values())

    near_dup_report = lsh.audit_all_indexed_pairs()
    near_dup_count = int(near_dup_report["detected_count"])

    if total_approved_docs == 0:
        snapshot_status = "NOT_APPLICABLE_NO_APPROVED_DOCS"
        snapshot_verified_pct: Optional[float] = None
    elif snapshots_expected == 0:
        snapshot_status = "NOT_APPLICABLE_NO_SNAPSHOT_REFS"
        snapshot_verified_pct = None
    elif snapshots_verified == snapshots_expected:
        snapshot_status = "VERIFIED"
        snapshot_verified_pct = 100.0
    else:
        snapshot_status = "PARTIAL_OR_FAILED"
        snapshot_verified_pct = round((snapshots_verified / snapshots_expected) * 100.0, 2)

    return {
        "schema_version": "moon_pretrain_corpus_audit_v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ownership_policy": "STRICT_SOVEREIGN_RANDOM_INIT_ONLY",
        "approved_documents": total_approved_docs,
        "pending_review_documents": pending_count,
        "candidates_with_attached_license_evidence": candidates_with_attached_license_evidence,
        "candidates_with_human_verified_license_evidence": candidates_with_human_verified_license_evidence,
        "candidates_requiring_share_alike_review": candidates_requiring_share_alike_review,
        "pending_language_distribution": dict(pending_lang_counts),
        "pending_domain_distribution": dict(pending_domain_counts),
        "approved_docs_with_human_verified_license_evidence": approved_human_verified_license_docs,
        "rejected_documents": rejected_count,
        "total_utf8_bytes": total_utf8_bytes,
        "total_tokens": total_tokens if tokenizer is not None else None,
        "provenance_completeness_pct": round((complete_provenance_docs / max(1, total_approved_docs)) * 100.0, 2)
        if total_approved_docs > 0
        else None,
        "immutable_snapshots_verification_status": snapshot_status,
        "immutable_snapshots_expected": snapshots_expected,
        "immutable_snapshots_verified_count": snapshots_verified,
        "immutable_snapshots_verified_pct": snapshot_verified_pct,
        "split_breakdown": split_stats,
        "license_distribution": dict(license_counts),
        "license_component_distribution": dict(license_component_counts),
        "documents_with_multiple_license_components": docs_with_multi_components,
        "pending_license_component_distribution": dict(pending_component_counts),
        "pending_documents_with_multiple_license_components": pending_docs_with_multi_components,
        "pending_license_component_warnings": pending_license_component_warnings,
        "pending_license_component_warning_count": len(pending_license_component_warnings),
        "domain_distribution": dict(domain_counts),
        "language_distribution": dict(language_counts),
        "exact_duplicates": {
            "detected_count": exact_duplicates_in_approved,
        },
        "leakage": {
            "document_group_overlap": group_overlap,
            "normalized_sha256_overlap": sha_overlap,
            "original_url_overlap": url_overlap,
            "total_cross_split_leakage": total_leakage,
        },
        "near_duplicates": near_dup_report,
        "validation_errors": validation_errors,
        "clean_zero_leakage": (
            total_leakage == 0
            and len(validation_errors) == 0
            and near_dup_count == 0
            and exact_duplicates_in_approved == 0
        ),
    }
