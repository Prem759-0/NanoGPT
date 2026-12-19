"""
datasets/readiness/honest_readiness.py
Honest, Machine-Readable Multi-Stage Training & Corpus Supply Readiness Reporter for Moon AI.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.policy import AUTHORIZED_BY_PREM, POLICY_STRICT_SOVEREIGN_RANDOM_INIT
from datasets.chat.tokenizer import SovereignTokenizer
from datasets.chat.truth_audit import PRODUCTION_PILOT_TARGETS, build_live_dataset_progress_payload
from datasets.pretrain.pipeline import atomic_replace_file, audit_pretrain_corpus
from training.pretrain.config_validator import (
    estimate_pretrain_compute_and_vram,
    load_pretrain_config,
    validate_pretrain_config,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_HONEST_READINESS_REPORT_PATH = os.path.join(
    PROJECT_ROOT, "data", "reports", "moon_phase3_readiness_report.json"
)


def _count_jsonl_genuine_vs_synthetic(path: str) -> Dict[str, int]:
    genuine = 0
    synthetic_or_template = 0
    total = 0
    if not os.path.isfile(path):
        return {"total": 0, "genuine": 0, "synthetic_or_template": 0}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            total += 1
            if obj.get("is_dev_fixture") is True or obj.get("is_synthetic") is True:
                synthetic_or_template += 1
            else:
                genuine += 1
    return {
        "total": total,
        "genuine": genuine,
        "synthetic_or_template": synthetic_or_template,
    }


def _count_immutable_snapshots(snapshots_dir: str) -> int:
    sha_dir = os.path.join(snapshots_dir, "sha256")
    if not os.path.isdir(sha_dir):
        return 0
    cnt = 0
    for _root, _dirs, files in os.walk(sha_dir):
        cnt += sum(1 for fn in files if fn.endswith(".bin"))
    return cnt


def _inspect_pretrain_shards(shards_root: str) -> Dict[str, Any]:
    splits: Dict[str, Any] = {}
    any_built = False
    for split in ("train", "val", "test"):
        meta_path = os.path.join(shards_root, split, "shard_manifest.json")
        if os.path.isfile(meta_path):
            any_built = True
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            splits[split] = {
                "built": True,
                "shard_count": int(meta.get("shard_count", 0)),
                "documents_count": int(meta.get("documents_count", 0)),
                "raw_tokens_count": int(meta.get("raw_tokens_count", 0)),
                "windows_count": int(meta.get("windows_count", 0)),
                "manifest_sha256": meta.get("manifest_sha256"),
                "tokenizer_config_hash": meta.get("tokenizer_config_hash"),
            }
        else:
            splits[split] = {"built": False, "shard_count": 0, "windows_count": 0}
    return {
        "status": "SHARDS_BUILT" if any_built else "NOT_BUILT",
        "splits": splits,
    }


def generate_honest_readiness_report(
    base_dir: str = PROJECT_ROOT,
    pretrain_manifests_dir: Optional[str] = None,
    pretrain_staging_dir: Optional[str] = None,
    pretrain_snapshots_dir: Optional[str] = None,
    pretrain_shards_dir: Optional[str] = None,
    pretrain_tokenizer_path: Optional[str] = None,
    output_path: Optional[str] = DEFAULT_HONEST_READINESS_REPORT_PATH,
) -> Dict[str, Any]:
    """
    Builds a transparent, un-inflated multi-stage readiness and corpus supply report.
    """
    chat_prog = build_live_dataset_progress_payload(
        base_dir=base_dir,
        strict=False,
        use_cache=False,
    )

    pt_manifests = pretrain_manifests_dir or os.path.join(base_dir, "datasets", "pretrain", "manifests")
    pt_staging = pretrain_staging_dir or os.path.join(base_dir, "datasets", "pretrain", "staging")
    pt_snapshots = pretrain_snapshots_dir or os.path.join(base_dir, "datasets", "pretrain", "snapshots")
    pt_shards = pretrain_shards_dir or os.path.join(base_dir, "datasets", "pretrain", "shards")

    pt_cfg_path = os.path.join(base_dir, "training", "pretrain", "config.yaml")
    pt_cfg = load_pretrain_config(pt_cfg_path) if os.path.isfile(pt_cfg_path) else {}
    pt_targets = pt_cfg.get("targets", {})
    pt_tok_rel = pt_cfg.get("tokenizer", {}).get("tokenizer_path", "models/pretrain/tokenizer.json")
    pt_tok_path = pretrain_tokenizer_path or os.path.join(base_dir, pt_tok_rel)
    pt_tok_present = os.path.isfile(pt_tok_path)
    pt_tok = SovereignTokenizer.load(pt_tok_path) if pt_tok_present else None

    pretrain_audit = audit_pretrain_corpus(
        manifests_dir=pt_manifests,
        staging_dir=pt_staging,
        tokenizer=pt_tok,
        base_dir=base_dir,
    )
    shard_status = _inspect_pretrain_shards(pt_shards)
    snapshots_on_disk = _count_immutable_snapshots(pt_snapshots)

    train_manifest_p = os.path.join(pt_manifests, "pretrain_train.jsonl")
    cfg_ok, cfg_errs, _ = (
        validate_pretrain_config(
            pt_cfg,
            tokenizer=pt_tok,
            train_manifest_path=train_manifest_p,
            require_tokenizer_binding=bool(pt_tok_present and os.path.isfile(train_manifest_p)),
        )
        if pt_cfg
        else (False, ["Missing training/pretrain/config.yaml"], {})
    )

    if not pt_tok_present:
        tok_build_status = "MISSING"
    elif not cfg_ok:
        tok_build_status = "MISMATCH_OR_UNBOUND"
    else:
        tok_build_status = "READY_SYMMETRY_VERIFIED"

    chat_tok_path = os.path.join(base_dir, "models", "chat", "tokenizer.json")
    chat_tok = SovereignTokenizer.load(chat_tok_path) if os.path.isfile(chat_tok_path) else None

    code_train = _count_jsonl_genuine_vs_synthetic(os.path.join(base_dir, "datasets", "manifests", "code_train.jsonl"))
    code_val = _count_jsonl_genuine_vs_synthetic(os.path.join(base_dir, "datasets", "manifests", "code_val.jsonl"))
    code_synth = _count_jsonl_genuine_vs_synthetic(os.path.join(base_dir, "datasets", "manifests", "synthetic_code_dev.jsonl"))

    # Separate downloaded source cache items from source registry
    raw_cache_dir = os.path.join(base_dir, "datasets", "sources", "raw_cache")
    downloaded_raw_cache_files = (
        sum(1 for fn in os.listdir(raw_cache_dir) if fn.endswith(".json"))
        if os.path.isdir(raw_cache_dir)
        else 0
    )

    catalog_path = os.path.join(base_dir, "datasets", "pretrain", "sources", "pretrain_source_catalog.json")
    catalog_entries_total = 0
    source_urls_discovered = 0
    deferred_catalog_entries = 0
    if os.path.isfile(catalog_path):
        try:
            with open(catalog_path, "r", encoding="utf-8") as cf:
                cat = json.load(cf)
            c_sources = cat.get("sources", [])
            catalog_entries_total = len(c_sources)
            source_urls_discovered = sum(1 for e in c_sources if str(e.get("status", "ENABLED")).upper() != "DEFERRED")
            deferred_catalog_entries = sum(1 for e in c_sources if str(e.get("status", "ENABLED")).upper() == "DEFERRED")
        except Exception:
            pass

    acq_report_path = os.path.join(base_dir, "data", "reports", "phase_3_1_acquisition_report.json")
    acq_summary: Dict[str, Any] = {
        "report_present": False,
        "download_attempts": 0,
        "successfully_downloaded_new": 0,
        "skipped_idempotent": 0,
        "failed_downloads": 0,
        "staged_candidates_total": 0,
        "staged_candidates_requiring_share_alike_review": 0,
        "staged_exact_duplicates": 0,
        "staged_near_duplicates_detected": 0,
        "errors_count": 0,
    }
    if os.path.isfile(acq_report_path):
        try:
            with open(acq_report_path, "r", encoding="utf-8") as af:
                ar = json.load(af)
            acq_summary = {
                "report_present": True,
                "report_path": "data/reports/phase_3_1_acquisition_report.json",
                "generated_at_utc": ar.get("generated_at_utc"),
                "download_attempts": int(ar.get("download_attempts", 0)),
                "successfully_downloaded_new": int(ar.get("successfully_downloaded_new", 0)),
                "skipped_idempotent": int(ar.get("skipped_idempotent", 0)),
                "failed_downloads": int(ar.get("failed_downloads", 0)),
                "staged_candidates_total": int(ar.get("staged_candidates_total", 0)),
                "staged_utf8_bytes": int(ar.get("staged_utf8_bytes", 0)),
                "staged_candidates_with_attached_license_evidence": int(ar.get("staged_candidates_with_attached_license_evidence", 0)),
                "staged_candidates_with_human_verified_license_evidence": int(ar.get("staged_candidates_with_human_verified_license_evidence", 0)),
                "staged_candidates_requiring_share_alike_review": int(ar.get("staged_candidates_requiring_share_alike_review", 0)),
                "staged_language_distribution": ar.get("staged_language_distribution", {}),
                "staged_domain_distribution": ar.get("staged_domain_distribution", {}),
                "staged_license_distribution": ar.get("staged_license_distribution", {}),
                "staged_exact_duplicates": int(ar.get("staged_exact_duplicates", 0)),
                "staged_near_duplicates_detected": int((ar.get("staged_near_duplicates") or {}).get("detected_count", 0)),
                "errors_count": len(ar.get("errors", [])),
                "note": "Reflects last recorded acquisition ledger; live approved manifests remain separate.",
            }
        except Exception:
            pass

    pt_approved = pretrain_audit["approved_documents"]
    pt_tokens = pretrain_audit["total_tokens"] if (pt_tok_present and pretrain_audit["total_tokens"] is not None) else 0
    pt_min_docs = int(pt_targets.get("pilot_min_docs", 1000))
    pt_min_toks = int(pt_targets.get("pilot_min_tokens", 5000000))
    pt_meaningful_toks = int(pt_targets.get("meaningful_base_min_tokens", 500000000))

    if pt_approved == 0:
        stage_a_status = "PRETRAIN_DATA_INSUFFICIENT"
    elif pt_approved < pt_min_docs or pt_tokens < pt_min_toks:
        stage_a_status = "PRETRAIN_SMOKE_ONLY"
    else:
        stage_a_status = "PRETRAIN_PILOT_READY"

    pt_compute = estimate_pretrain_compute_and_vram(pt_cfg) if pt_cfg else {}
    cur_chat = chat_prog["current_approved_production"]
    chat_shortfall = chat_prog["shortfall"]

    tok_bench_path = os.path.join(base_dir, "data", "reports", "tokenizer_benchmark_report.json")
    tok_bench_summary = None
    if os.path.isfile(tok_bench_path):
        try:
            with open(tok_bench_path, "r", encoding="utf-8") as bf:
                tb = json.load(bf)
            tok_bench_summary = {
                "report_path": "data/reports/tokenizer_benchmark_report.json",
                "scales_evaluated": tb.get("vocab_scales_evaluated", []),
                "findings": tb.get("engineering_findings", []),
            }
        except Exception:
            tok_bench_summary = None

    sp_dist = pretrain_audit["split_breakdown"]
    blockers: List[str] = [
        f"Stage A raw-text pretraining approved corpus: {pt_approved} docs ({pretrain_audit['total_utf8_bytes']:,} bytes) vs pilot target {pt_min_docs} docs / {pt_min_toks:,} tokens.",
        f"Stage A tokenizer build status: {tok_build_status} ({pt_tok_rel}).",
        f"Stage A tokenized binary shards: {shard_status['status']}.",
        f"Stage B genuine SFT chat corpus: {cur_chat['total_records']} records / {cur_chat['supervised_assistant_tokens']:,} supervised tokens vs pilot floor {PRODUCTION_PILOT_TARGETS['min_total_records']} records / {PRODUCTION_PILOT_TARGETS['min_supervised_tokens']:,} supervised tokens.",
        f"Stage C coding genuine corpus: {code_train['genuine'] + code_val['genuine']} genuine records (synthetic dev fixtures {code_synth['total']} quarantined from production).",
        f"Authorization lock: core.policy.AUTHORIZED_BY_PREM is {AUTHORIZED_BY_PREM}; live optimization & production checkpointing locked.",
    ]

    report = {
        "schema_version": "moon_phase3_honest_readiness_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ownership_policy": POLICY_STRICT_SOVEREIGN_RANDOM_INIT,
        "owner_authorization": {
            "authorized_by_prem": AUTHORIZED_BY_PREM,
            "production_training_locked": not AUTHORIZED_BY_PREM,
        },
        "capability_assessment": {
            "current_model_capability": "UNTRAINED_NOT_READY",
            "infrastructure_status": "ENGINEERING_FOUNDATION_READY",
            "production_models_ready": False,
            "pilot_vs_frontier_distinction": (
                "Passing Stage B pilot minimums (500 records / 100,000 supervised tokens) or Stage A pilot minimums "
                "(1,000 docs / 5,000,000 tokens) validates pipeline engineering only. Competent base-model language "
                f"capability requires ~{pt_meaningful_toks:,}+ curated Stage A tokens before instruction SFT."
            ),
        },
        "corpus_supply_chain": {
            "source_catalog_entries": catalog_entries_total,
            "source_urls_discovered": source_urls_discovered,
            "deferred_catalog_entries": deferred_catalog_entries,
            "downloaded_raw_source_cache_files": downloaded_raw_cache_files,
            "raw_source_candidates_in_staging": pretrain_audit["pending_review_documents"],
            "candidates_with_attached_license_evidence": pretrain_audit["candidates_with_attached_license_evidence"],
            "candidates_with_human_verified_license_evidence": pretrain_audit["candidates_with_human_verified_license_evidence"],
            "candidates_requiring_share_alike_review": pretrain_audit["candidates_requiring_share_alike_review"],
            "approved_docs_with_human_verified_license_evidence": pretrain_audit["approved_docs_with_human_verified_license_evidence"],
            "immutable_raw_snapshots_on_disk": snapshots_on_disk,
            "pending_human_review": pretrain_audit["pending_review_documents"] + chat_prog["review_queue"]["pending_review_count"],
            "approved_train_documents": sp_dist["train"]["documents"],
            "approved_val_documents": sp_dist["val"]["documents"],
            "approved_test_documents": sp_dist["test"]["documents"],
            "rejected_documents": pretrain_audit["rejected_documents"],
            "last_recorded_acquisition_run": acq_summary,
        },
        "stage_a_pretraining": {
            "status": stage_a_status,
            "approved_documents": pretrain_audit["approved_documents"],
            "approved_train_documents": sp_dist["train"]["documents"],
            "approved_val_documents": sp_dist["val"]["documents"],
            "approved_test_documents": sp_dist["test"]["documents"],
            "pending_review_documents": pretrain_audit["pending_review_documents"],
            "candidates_with_attached_license_evidence": pretrain_audit["candidates_with_attached_license_evidence"],
            "candidates_with_human_verified_license_evidence": pretrain_audit["candidates_with_human_verified_license_evidence"],
            "candidates_requiring_share_alike_review": pretrain_audit["candidates_requiring_share_alike_review"],
            "pending_language_distribution": pretrain_audit["pending_language_distribution"],
            "pending_domain_distribution": pretrain_audit["pending_domain_distribution"],
            "approved_docs_with_human_verified_license_evidence": pretrain_audit["approved_docs_with_human_verified_license_evidence"],
            "rejected_documents": pretrain_audit["rejected_documents"],
            "approved_utf8_bytes": pretrain_audit["total_utf8_bytes"],
            "actual_tokenizer_derived_tokens": pretrain_audit["total_tokens"] if pt_tok_present else None,
            "split_distribution": sp_dist,
            "domain_distribution": pretrain_audit["domain_distribution"],
            "language_distribution": pretrain_audit["language_distribution"],
            "license_distribution": pretrain_audit["license_distribution"],
            "exact_duplicates_detected": pretrain_audit["exact_duplicates"]["detected_count"],
            "near_duplicates": pretrain_audit["near_duplicates"],
            "near_duplicates_detected": pretrain_audit["near_duplicates"]["detected_count"],
            "document_level_cross_split_leakage": pretrain_audit["leakage"]["total_cross_split_leakage"],
            "provenance_completeness_pct": pretrain_audit["provenance_completeness_pct"],
            "immutable_snapshots_verification_status": pretrain_audit["immutable_snapshots_verification_status"],
            "immutable_snapshots_expected": pretrain_audit["immutable_snapshots_expected"],
            "immutable_snapshots_verified_count": pretrain_audit["immutable_snapshots_verified_count"],
            "immutable_snapshots_verified_pct": pretrain_audit["immutable_snapshots_verified_pct"],
            "targets": {
                "pilot_min_docs": pt_min_docs,
                "pilot_min_tokens": pt_min_toks,
                "meaningful_base_chinchilla_tokens": pt_meaningful_toks,
            },
        },
        "stage_b_chat_sft": {
            "status": chat_prog["dataset_status"],
            "approved_genuine_records": cur_chat["total_records"],
            "pending_review_records": chat_prog["review_queue"]["pending_review_count"],
            "rejected_records": chat_prog["review_queue"]["rejected_count"],
            "total_chatml_tokens": cur_chat["total_chatml_tokens"],
            "assistant_supervised_tokens": cur_chat["supervised_assistant_tokens"],
            "split_distribution": {
                "train": cur_chat["train_records"],
                "val": cur_chat["val_records"],
                "test": cur_chat["test_records"],
            },
            "excluded_deterministic_templates": chat_prog["integrity"]["deterministic_template_quarantined_records"],
            "cross_split_leakage_events": chat_prog["integrity"]["cross_split_leakage_events"],
            "pilot_targets_preserved": dict(PRODUCTION_PILOT_TARGETS),
            "shortfall": chat_shortfall,
        },
        "stage_c_coding": {
            "status": "CODE_DATA_INSUFFICIENT" if (code_train["genuine"] + code_val["genuine"]) == 0 else "CODE_PARTIAL",
            "genuine_train_records": code_train["genuine"],
            "genuine_val_records": code_val["genuine"],
            "quarantined_synthetic_dev_records": code_synth["total"],
        },
        "tokenizer_status": {
            "build_chat_dataset_leakage_fixed": True,
            "train_only_fit_enforced": True,
            "stage_a_tokenizer_build_status": tok_build_status,
            "stage_a_tokenizer_path": pt_tok_rel,
            "stage_a_tokenizer_achieved_vocab": pt_tok.vocab_size if pt_tok else 0,
            "stage_a_tokenizer_metadata": pt_tok.training_metadata if pt_tok else {},
            "legacy_chat_tokenizer_artifact": {
                "path": "models/chat/tokenizer.json",
                "vocab_size": chat_tok.vocab_size if chat_tok else 0,
                "status": "FROZEN_PHASE2_COMPAT_ARTIFACT_DO_NOT_USE_FOR_FRONTIER_SCALE",
            },
            "pretrain_tokenizer_config": pt_cfg.get("tokenizer", {}),
            "pretrain_tokenizer_artifact_present": pt_tok_present,
            "benchmark_summary": tok_bench_summary,
        },
        "tokenized_shard_status": shard_status,
        "training_engine_readiness": {
            "stage_a_config_valid": cfg_ok,
            "stage_a_config_errors": cfg_errs,
            "scheduler_eval_save_atomic_resume": True,
            "mmap_binary_shards_supported": True,
            "production_training_authorized": AUTHORIZED_BY_PREM,
            "ready_to_execute_production_training": bool(
                AUTHORIZED_BY_PREM and cfg_ok and stage_a_status == "PRETRAIN_PILOT_READY" and tok_build_status == "READY_SYMMETRY_VERIFIED"
            ),
        },
        "model_and_compute_estimates": {
            "stage_a_pilot_model": pt_cfg.get("model", {}),
            "compute_and_vram": pt_compute,
        },
        "blockers": blockers,
    }

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        tmp_out = f"{output_path}.tmp_{os.getpid()}"
        try:
            with open(tmp_out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            atomic_replace_file(tmp_out, output_path)
        finally:
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass

    return report
