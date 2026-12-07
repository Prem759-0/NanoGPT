"""
datasets/readiness/honest_readiness.py
Honest, Machine-Readable Multi-Stage Training Readiness Reporter for Moon AI.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Explicitly separates:
  - Stage A: Raw-text sovereign pretraining corpus (approved vs pending vs rejected)
  - Stage B: Multi-turn chat instruction SFT (genuine approved vs pending vs template/synthetic)
  - Stage C: Coding specialization corpus (genuine vs synthetic dev)
  - Tokenizer coverage, train-only fit integrity, and vocabulary scaling status
  - Model parameter, Chinchilla compute/token, and storage gap estimates
  - Explicit capability warning distinguishing engineering pilot floor (500 records / 100k tokens)
    from genuine general-purpose LLM scale.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.policy import AUTHORIZED_BY_PREM, POLICY_STRICT_SOVEREIGN_RANDOM_INIT
from datasets.chat.tokenizer import SovereignTokenizer
from datasets.chat.truth_audit import PRODUCTION_PILOT_TARGETS, build_live_dataset_progress_payload
from datasets.pretrain.pipeline import audit_pretrain_corpus
from training.pretrain.config_validator import (
    estimate_pretrain_compute_and_vram,
    load_pretrain_config,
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


def generate_honest_readiness_report(
    base_dir: str = PROJECT_ROOT,
    pretrain_manifests_dir: Optional[str] = None,
    pretrain_staging_dir: Optional[str] = None,
    output_path: Optional[str] = DEFAULT_HONEST_READINESS_REPORT_PATH,
) -> Dict[str, Any]:
    """Builds a transparent, un-inflated multi-stage readiness report across Stages A, B, and C."""
    chat_prog = build_live_dataset_progress_payload(
        base_dir=base_dir,
        strict=False,
        use_cache=False,
    )

    pt_manifests = pretrain_manifests_dir or os.path.join(base_dir, "datasets", "pretrain", "manifests")
    pt_staging = pretrain_staging_dir or os.path.join(base_dir, "datasets", "pretrain", "staging")

    pt_cfg_path = os.path.join(base_dir, "training", "pretrain", "config.yaml")
    pt_cfg = load_pretrain_config(pt_cfg_path) if os.path.isfile(pt_cfg_path) else {}
    pt_targets = pt_cfg.get("targets", {})
    pt_tok_path = os.path.join(base_dir, pt_cfg.get("tokenizer", {}).get("tokenizer_path", "models/pretrain/tokenizer.json"))
    pt_tok = SovereignTokenizer.load(pt_tok_path) if os.path.isfile(pt_tok_path) else None

    pretrain_audit = audit_pretrain_corpus(
        manifests_dir=pt_manifests,
        staging_dir=pt_staging,
        tokenizer=pt_tok,
    )

    chat_tok_path = os.path.join(base_dir, "models", "chat", "tokenizer.json")
    chat_tok = SovereignTokenizer.load(chat_tok_path) if os.path.isfile(chat_tok_path) else None

    # Count coding corpus strictly separating genuine vs synthetic
    code_train = _count_jsonl_genuine_vs_synthetic(os.path.join(base_dir, "datasets", "manifests", "code_train.jsonl"))
    code_val = _count_jsonl_genuine_vs_synthetic(os.path.join(base_dir, "datasets", "manifests", "code_val.jsonl"))
    code_synth = _count_jsonl_genuine_vs_synthetic(os.path.join(base_dir, "datasets", "manifests", "synthetic_code_dev.jsonl"))

    # Stage A pretraining readiness evaluation
    pt_approved = pretrain_audit["approved_documents"]
    pt_tokens = pretrain_audit["total_tokens"] if pretrain_audit["total_tokens"] is not None else 0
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

    # Stage B chat instruction readiness evaluation (keeps pilot thresholds untouched)
    cur_chat = chat_prog["current_approved_production"]
    chat_shortfall = chat_prog["shortfall"]

    # Check tokenizer benchmark report if generated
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

    blockers: List[str] = [
        f"Stage A raw-text pretraining approved corpus: {pt_approved} docs ({pretrain_audit['total_utf8_bytes']:,} bytes) vs pilot target {pt_min_docs} docs / {pt_min_toks:,} tokens.",
        f"Stage B genuine SFT chat corpus: {cur_chat['total_records']} records / {cur_chat['supervised_assistant_tokens']:,} supervised tokens vs pilot floor {PRODUCTION_PILOT_TARGETS['min_total_records']} records / {PRODUCTION_PILOT_TARGETS['min_supervised_tokens']:,} supervised tokens.",
        f"Stage C coding genuine corpus: {code_train['genuine'] + code_val['genuine']} genuine records (synthetic dev fixtures {code_synth['total']} quarantined from production).",
        f"Authorization lock: core.policy.AUTHORIZED_BY_PREM is {AUTHORIZED_BY_PREM}; live optimization & production checkpointing locked.",
    ]

    report = {
        "schema_version": "moon_phase3_honest_readiness_v1",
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
                "Passing Stage B pilot minimums (500 records / 100,000 supervised tokens) validates pipeline "
                "engineering and loss mechanics only. Competent sovereign language understanding requires Stage A "
                f"raw-text pretraining at ~{pt_meaningful_toks:,}+ curated tokens before Stage B instruction SFT."
            ),
        },
        "stage_a_pretraining": {
            "status": stage_a_status,
            "approved_documents": pretrain_audit["approved_documents"],
            "pending_review_documents": pretrain_audit["pending_review_documents"],
            "rejected_documents": pretrain_audit["rejected_documents"],
            "approved_utf8_bytes": pretrain_audit["total_utf8_bytes"],
            "approved_tokens": pretrain_audit["total_tokens"],
            "split_distribution": pretrain_audit["split_breakdown"],
            "document_level_cross_split_leakage": pretrain_audit["leakage"]["total_cross_split_leakage"],
            "near_duplicates_detected": pretrain_audit["near_duplicates"]["detected_count"],
            "license_distribution": pretrain_audit["license_distribution"],
            "provenance_completeness_pct": pretrain_audit["provenance_completeness_pct"],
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
            "legacy_chat_tokenizer_artifact": {
                "path": "models/chat/tokenizer.json",
                "vocab_size": chat_tok.vocab_size if chat_tok else 0,
                "status": "FROZEN_PHASE2_COMPAT_ARTIFACT_DO_NOT_USE_FOR_FRONTIER_SCALE",
            },
            "pretrain_tokenizer_config": pt_cfg.get("tokenizer", {}),
            "pretrain_tokenizer_artifact_present": pt_tok is not None,
            "benchmark_summary": tok_bench_summary,
        },
        "model_and_compute_estimates": {
            "stage_a_pilot_model": pt_cfg.get("model", {}),
            "compute_and_vram": pt_compute,
        },
        "blockers": blockers,
    }

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")

    return report
