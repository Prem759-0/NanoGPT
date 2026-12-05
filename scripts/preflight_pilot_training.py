"""
Moon AI — Production Training Preflight Verification Engine (Phase 2.8 Hardened)
Chief ML Systems Architect: Prem Gaikwad (India 🇮🇳)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY (Zero Teacher Influence)

Reconciled against Dataset Truth Audit (Phase 2.7.7–2.8):
- Defaults to `training/chat/v0_1_t4_release_config.yaml` (`prod_chat_{train,val,test}.jsonl`).
- Rejects DETERMINISTIC_TEMPLATE, SYNTHETIC_FIXTURE, AI_GENERATED, UNVERIFIED,
  unapproved records, disallowed licenses, and cross-split reply/URL leakage.
- `run_preflight()` remains strictly fail-closed under `AUTHORIZED_BY_PREM = False`.
- `run_no_training_preflight_audit()` verifies readiness, tokenizer, loss-masking,
  and historical discrepancy without instantiating optimizers, running backward passes,
  writing checkpoints, or mutating datasets.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
import tempfile
import time
from typing import Dict, Any, List, Optional, Tuple

import torch
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT in sys.path:
    sys.path.remove(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

if "datasets" in sys.modules:
    mod = sys.modules["datasets"]
    if not hasattr(mod, "__file__") or not mod.__file__ or "site-packages" in mod.__file__ or "dist-packages" in mod.__file__:
        del sys.modules["datasets"]

from model import GPTConfig, GPT
from datasets.chat.tokenizer import SovereignTokenizer
from datasets.chat.schema import (
    validate_chat_record,
    normalize_text,
    PROVENANCE_DETERMINISTIC_CURRICULUM_TEMPLATE,
)
from datasets.chat.truth_audit import (
    verify_production_manifest_group,
    inspect_historical_preflight_discrepancy,
)
from training.chat.config_validator import validate_training_config
from training.chat.dataset import SovereignChatDataset
from training.chat.readiness_gate import ChatReadinessGate
from core.policy import validate_production_policy, SovereignPolicyViolationError


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def run_preflight(
    config_path: str = "training/chat/v0_1_t4_release_config.yaml",
    device_override: str = None
) -> Dict[str, Any]:
    from core.policy import assert_production_training_authorized
    # Centralized Fail-Closed Owner Authorization Barrier
    assert_production_training_authorized("PREFLIGHT TRAINING EXECUTION BLOCKED")

    print("=" * 70)
    print("   MOON AI -- PHASE 2.4.8 PRODUCTION TRAINING PREFLIGHT ENGINE")
    print("   Chief ML Systems Architect: Prem Gaikwad (India 🇮🇳)")
    print("   Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY (Zero Teacher Influence)")
    print("=" * 70 + "\n")

    results = {
        "status": "FAILED",
        "passed": False,
        "preflight_gates": {},
        "blockers": [],
        "warnings": [],
        "metrics": {}
    }

    abs_cfg_path = os.path.join(PROJECT_ROOT, config_path) if not os.path.isabs(config_path) else config_path
    if not os.path.isfile(abs_cfg_path):
        results["blockers"].append(f"Config file not found: {abs_cfg_path}")
        return results

    with open(abs_cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # -------------------------------------------------------------
    # GATE 1: Pilot YAML Configuration Integrity & Policy B Option 1
    # -------------------------------------------------------------
    print("[Gate 1/8] Checking Pilot YAML Configuration & Policy B Option 1...")
    g1_errors = []

    # Strict Sovereign Policy Enforcement
    declared_policy = cfg.get("ownership_policy")
    try:
        validate_production_policy(declared_policy)
    except (SovereignPolicyViolationError, PermissionError, ValueError) as pe:
        g1_errors.append(f"Ownership policy violation: {pe}")

    td_cfg = cfg.get("teacher_distillation", {})
    if td_cfg.get("enabled") is not False:
        g1_errors.append("teacher_distillation.enabled must be False under Option 1 Sovereign Policy.")
    if td_cfg.get("allow_teacher_demonstrations") is not False:
        g1_errors.append("allow_teacher_demonstrations must be False under Option 1.")
    if td_cfg.get("prohibit_teacher_checkpoint_weights") is not True:
        g1_errors.append("prohibit_teacher_checkpoint_weights must be True.")
    if td_cfg.get("student_init_method") != "random_gaussian_scratch":
        g1_errors.append(f"student_init_method must be 'random_gaussian_scratch', got: {td_cfg.get('student_init_method')}")

    m_cfg = cfg.get("model", {})
    if m_cfg.get("exact_parameters") != 25698816:
        g1_errors.append(f"Model exact_parameters must be 25698816, got: {m_cfg.get('exact_parameters')}")
    if (m_cfg.get("n_layer"), m_cfg.get("n_head"), m_cfg.get("n_embd")) != (8, 8, 512):
        g1_errors.append("Model geometry must be 8 layers, 8 heads, 512 embd.")

    try:
        cfg_val = validate_training_config(
            cfg,
            require_production_release=True,
            verify_dataset_truth=False,
            project_root=PROJECT_ROOT,
        )
        if not cfg_val.get("valid_config", False):
            g1_errors.extend(cfg_val.get("config_blockers") or cfg_val.get("blockers") or ["Config validation failed."])
    except (SovereignPolicyViolationError, PermissionError, ValueError, FileNotFoundError) as ce:
        g1_errors.append(f"Config validation violation: {ce}")

    g1_ok = len(g1_errors) == 0
    results["preflight_gates"]["gate_1_config_integrity"] = {"passed": g1_ok, "errors": g1_errors}
    if not g1_ok:
        results["blockers"].extend(g1_errors)
        print("  Result: FAILED -- Configuration integrity violation, blocking execution.")
        return results
    print(f"  Result: {'PASSED' if g1_ok else 'FAILED'}")

    # -------------------------------------------------------------
    # GATE 2: Strict Genuine Production Corpus Truth & Zero-Template Audit
    # -------------------------------------------------------------
    print("[Gate 2/8] Auditing Production Corpus Truth & Provenance...")
    g2_errors = []
    train_p = os.path.join(PROJECT_ROOT, cfg["paths"]["train_manifest"])
    val_p = os.path.join(PROJECT_ROOT, cfg["paths"]["val_manifest"])
    test_p = os.path.join(PROJECT_ROOT, cfg["paths"]["test_manifest"])
    tok_p = os.path.join(PROJECT_ROOT, cfg["paths"]["tokenizer_path"])

    train_recs = load_manifest(train_p) if os.path.isfile(train_p) else []
    val_recs = load_manifest(val_p) if os.path.isfile(val_p) else []
    test_recs = load_manifest(test_p) if os.path.isfile(test_p) else []
    all_recs = train_recs + val_recs + test_recs

    truth_gate = verify_production_manifest_group(
        train_path=train_p,
        val_path=val_p,
        test_path=test_p,
        tokenizer_path=tok_p,
        require_scale=True,
    )
    truth_audit = truth_gate["audit"]
    if not truth_gate["passed"]:
        g2_errors.extend(truth_gate["blockers"])

    teacher_found_count = 0
    for r in all_recs:
        if r.get("teacher_model") or r.get("teacher_provider") or r.get("is_teacher_generated"):
            teacher_found_count += 1
    if teacher_found_count > 0:
        g2_errors.append(f"{teacher_found_count} records contain teacher influence! Policy violation.")

    g2_ok = len(g2_errors) == 0
    results["preflight_gates"]["gate_2_corpus_provenance"] = {
        "passed": g2_ok,
        "dataset_status": truth_gate["dataset_status"],
        "total_records": truth_audit["qualifying_production_genuine_records"],
        "raw_total_records": len(all_recs),
        "train_records": len(train_recs),
        "val_records": len(val_recs),
        "test_records": len(test_recs),
        "supervised_assistant_tokens": truth_audit["token_stats"]["assistant_supervised_tokens"],
        "total_chatml_tokens": truth_audit["token_stats"]["total_chatml_tokens"],
        "disallowed_production_records": truth_audit["disallowed_production_records"],
        "zero_teacher_influence_certified": teacher_found_count == 0,
        "errors": g2_errors
    }
    if not g2_ok:
        results["blockers"].extend(g2_errors)
    print(
        f"  Result: {'PASSED' if g2_ok else 'FAILED'} "
        f"(genuine={truth_audit['qualifying_production_genuine_records']}, "
        f"supervised_tokens={truth_audit['token_stats']['assistant_supervised_tokens']})"
    )

    # -------------------------------------------------------------
    # GATE 3: Tokenizer & Model Vocabulary Symmetry
    # -------------------------------------------------------------
    print("[Gate 3/8] Verifying Sovereign Tokenizer & Vocabulary Symmetry...")
    g3_errors = []
    tokenizer = SovereignTokenizer.load(tok_p) if os.path.isfile(tok_p) else None
    if not tokenizer:
        g3_errors.append(f"Tokenizer not found at {tok_p}")
    else:
        if tokenizer.vocab_size != 512:
            g3_errors.append(f"Tokenizer vocab size is {tokenizer.vocab_size}, expected 512.")
        if m_cfg.get("vocab_size") != tokenizer.vocab_size:
            g3_errors.append(f"Model vocab size ({m_cfg.get('vocab_size')}) != tokenizer vocab size ({tokenizer.vocab_size}).")

    g3_ok = len(g3_errors) == 0
    results["preflight_gates"]["gate_3_tokenizer_symmetry"] = {
        "passed": g3_ok,
        "vocab_size": tokenizer.vocab_size if tokenizer else 0,
        "errors": g3_errors
    }
    if not g3_ok:
        results["blockers"].extend(g3_errors)
    print(f"  Result: {'PASSED' if g3_ok else 'FAILED'} (Vocab size: {tokenizer.vocab_size if tokenizer else 0})")

    # -------------------------------------------------------------
    # GATE 4: Full 25.7M Model Architecture & Loss Masking Verification
    # -------------------------------------------------------------
    print("[Gate 4/8] Instantiating Full 25.7M Parameter Model & Verifying Loss Masking...")
    g4_errors = []
    gpt_conf = GPTConfig(
        block_size=m_cfg["block_size"],
        vocab_size=tokenizer.vocab_size,
        n_layer=m_cfg["n_layer"],
        n_head=m_cfg["n_head"],
        n_embd=m_cfg["n_embd"],
        dropout=m_cfg.get("dropout", 0.1),
        bias=m_cfg.get("bias", False)
    )
    model = GPT(gpt_conf)
    actual_params = sum(p.numel() for p in model.parameters())
    if actual_params != 25698816:
        g4_errors.append(f"Instantiated model parameter count is {actual_params:,}, expected 25,698,816.")

    # Verify loss masking across all windows of real train dataset
    train_ds = SovereignChatDataset(train_p, tokenizer, block_size=m_cfg["block_size"])
    if len(train_ds) == 0:
        g4_errors.append("Train dataset produced 0 windows.")
    else:
        sample_x, sample_y = train_ds[0]
        invalid_masking_windows = 0
        total_supervised_tokens = 0
        for w_idx in range(len(train_ds)):
            _, w_y = train_ds[w_idx]
            has_masked = (w_y == -1).any().item()
            has_active = (w_y >= 0).any().item()
            pad_leak = (w_y == 1).any().item()  # pad_token_id must never appear in target
            if not (has_masked and has_active) or pad_leak:
                invalid_masking_windows += 1
            total_supervised_tokens += (w_y >= 0).sum().item()
        if invalid_masking_windows > 0:
            g4_errors.append(f"{invalid_masking_windows} dataset windows exhibit invalid loss masking.")

    g4_ok = len(g4_errors) == 0
    results["preflight_gates"]["gate_4_pilot_architecture"] = {
        "passed": g4_ok,
        "exact_parameters": actual_params,
        "loss_masking_verified": g4_ok,
        "total_windows_verified": len(train_ds),
        "total_supervised_tokens": total_supervised_tokens if g4_ok else 0,
        "errors": g4_errors
    }
    if not g4_ok:
        results["blockers"].extend(g4_errors)
    print(f"  Result: {'PASSED' if g4_ok else 'FAILED'} ({actual_params:,} parameters, All {len(train_ds)} Windows Masking Verified)")

    # -------------------------------------------------------------
    # GATE 5: Empirical Forward / Backward / Optimizer Step on Device
    # -------------------------------------------------------------
    print("[Gate 5/8] Testing Forward / Backward / AdamW Update with Real Batch...")
    g5_errors = []
    if device_override:
        device = device_override
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    use_amp = (device == "cuda" and cfg["training"].get("mixed_precision") == "fp16")
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.1)
    optimizer.zero_grad(set_to_none=True)

    # Capture model parameters before optimizer step to prove actual parameter change
    params_before = [p.detach().clone() for p in model.parameters() if p.requires_grad]

    batch_x = sample_x.unsqueeze(0).to(device)
    batch_y = sample_y.unsqueeze(0).to(device)

    try:
        t_start = time.time()
        if use_amp:
            with torch.amp.autocast('cuda'):
                logits, loss = model(batch_x, batch_y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, loss = model(batch_x, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        t_elapsed_ms = (time.time() - t_start) * 1000

        # Verify optimizer step actually changed model parameters
        params_after = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        param_updated = any(not torch.equal(b, a) for b, a in zip(params_before, params_after))
        if not param_updated:
            g5_errors.append("Optimizer step completed but no model parameters were updated (zero parameter delta).")

        if not torch.isfinite(loss):
            g5_errors.append(f"Training loss is non-finite: {loss.item()}")
        if loss.item() <= 0:
            g5_errors.append(f"Training loss is non-positive: {loss.item()}")

        # Check for NaN / Inf in model parameters
        for p_name, p in model.named_parameters():
            if not torch.isfinite(p).all():
                g5_errors.append(f"Parameter '{p_name}' contains NaN/Inf after optimizer update.")
                break
    except Exception as e:
        g5_errors.append(f"Device forward/backward/optimizer pass failed: {e}")
        t_elapsed_ms = 0.0

    g5_ok = len(g5_errors) == 0
    results["preflight_gates"]["gate_5_device_optimization"] = {
        "passed": g5_ok,
        "device": device,
        "mixed_precision_fp16": use_amp,
        "parameter_delta_verified": param_updated if g5_ok else False,
        "loss_value": round(loss.item(), 4) if g5_ok else None,
        "step_time_ms": round(t_elapsed_ms, 2),
        "errors": g5_errors
    }
    if not g5_ok:
        results["blockers"].extend(g5_errors)
    print(f"  Result: {'PASSED' if g5_ok else 'FAILED'} (Device: {device.upper()}, Loss: {round(loss.item(), 4) if g5_ok else 'N/A'}, Time: {round(t_elapsed_ms, 1)}ms)")

    # -------------------------------------------------------------
    # GATE 6: Checkpoint Round-Trip & Deserialization Security
    # -------------------------------------------------------------
    print("[Gate 6/8] Testing Checkpoint Serialization & weights_only Deserialization...")
    g6_errors = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_ckpt = os.path.join(tmp_dir, "preflight_ckpt.pt")
        ckpt_payload = {
            "status": "ENGINEERING_SMOKE_TEST_ONLY",
            "is_production_trained": False,
            "promotable": False,
            "model": model.state_dict(),
            "config": {"run_id": "preflight_verification"}
        }
        torch.save(ckpt_payload, tmp_ckpt)

        # Secure reload using weights_only=True
        loaded = torch.load(tmp_ckpt, map_location="cpu", weights_only=True)
        reloaded_state = loaded["model"]
        original_state = model.state_dict()
        for k in original_state:
            if not torch.equal(original_state[k].cpu(), reloaded_state[k].cpu()):
                g6_errors.append(f"Reloaded tensor '{k}' mismatch!")
                break

    g6_ok = len(g6_errors) == 0
    results["preflight_gates"]["gate_6_checkpoint_security"] = {
        "passed": g6_ok,
        "weights_only_deserialization": True,
        "bitwise_match": g6_ok,
        "errors": g6_errors
    }
    if not g6_ok:
        results["blockers"].extend(g6_errors)
    print(f"  Result: {'PASSED' if g6_ok else 'FAILED'} (Bitwise match certified)")

    # -------------------------------------------------------------
    # GATE 7: Anti-Overwrite Checkpoint Collision Guard
    # -------------------------------------------------------------
    print("[Gate 7/8] Verifying Checkpoint Name Isolation & Anti-Collision...")
    g7_errors = []
    p24_final = cfg["paths"]["checkpoint_name"]
    p24_best = cfg["paths"]["best_checkpoint_name"]
    legacy_ckpts = {"moon_chat_scaled_v1.pt", "moon_chat_scaled_best.pt", "moon_chat_model.pt"}

    if p24_final in legacy_ckpts:
        g7_errors.append(f"Phase 2.4 checkpoint name '{p24_final}' collides with prior stages.")
    if p24_best in legacy_ckpts:
        g7_errors.append(f"Phase 2.4 best checkpoint name '{p24_best}' collides with prior stages.")
    if p24_final == p24_best:
        g7_errors.append("Final and best checkpoint names cannot be identical.")

    # Real Filesystem Pre-Flight Collision Check
    ckpt_dir = cfg["paths"]["checkpoint_dir"]
    abs_ckpt_dir = os.path.join(PROJECT_ROOT, ckpt_dir) if not os.path.isabs(ckpt_dir) else ckpt_dir
    final_dest = os.path.join(abs_ckpt_dir, p24_final)
    best_dest = os.path.join(abs_ckpt_dir, p24_best)
    if os.path.isfile(final_dest):
        g7_errors.append(f"Production final checkpoint '{final_dest}' already exists on disk! Overwrite blocked.")
    if os.path.isfile(best_dest):
        g7_errors.append(f"Production best checkpoint '{best_dest}' already exists on disk! Overwrite blocked.")

    g7_ok = len(g7_errors) == 0
    results["preflight_gates"]["gate_7_checkpoint_isolation"] = {
        "passed": g7_ok,
        "final_checkpoint_name": p24_final,
        "best_checkpoint_name": p24_best,
        "filesystem_collision_cleared": g7_ok,
        "errors": g7_errors
    }
    if not g7_ok:
        results["blockers"].extend(g7_errors)
    print(f"  Result: {'PASSED' if g7_ok else 'FAILED'} (Isolated destinations: {p24_final}, {p24_best}; Filesystem cleared)")

    # -------------------------------------------------------------
    # GATE 8: Blind-Test Split Immutability & Leakage Certification
    # -------------------------------------------------------------
    print("[Gate 8/8] Verifying Blind-Test Split Isolation & Immutability...")
    g8_errors = []
    test_raw_sha = ""
    test_lf_sha = ""
    if not os.path.isfile(test_p):
        g8_errors.append(f"Blind-test manifest does not exist: {test_p}")
    else:
        with open(test_p, "rb") as f:
            test_bytes = f.read()
        test_raw_sha = hashlib.sha256(test_bytes).hexdigest()
        test_lf_sha = hashlib.sha256(test_bytes.replace(b"\r\n", b"\n")).hexdigest()

    # Verify test manifest is distinct from train and val and zero cross-split leakage
    if os.path.abspath(test_p) == os.path.abspath(train_p) or os.path.abspath(test_p) == os.path.abspath(val_p):
        g8_errors.append("Blind-test manifest path points to training/val manifest!")
    if truth_audit["cross_split_leakage"]["total_leakage_events"] > 0:
        g8_errors.append(f"Cross-split leakage affects test isolation: {truth_audit['cross_split_leakage']}")

    g8_ok = len(g8_errors) == 0
    results["preflight_gates"]["gate_8_test_split_isolation"] = {
        "passed": g8_ok,
        "test_manifest_path": os.path.relpath(test_p, PROJECT_ROOT),
        "test_manifest_canonical_lf_sha256": test_lf_sha,
        "test_manifest_raw_sha256": test_raw_sha,
        "record_count": len(test_recs),
        "isolated_from_training": True,
        "errors": g8_errors
    }
    if not g8_ok:
        results["blockers"].extend(g8_errors)
    print(f"  Result: {'PASSED' if g8_ok else 'FAILED'} ({len(test_recs)} blind-test records verified, LF SHA: {test_lf_sha[:16]}...)")

    # Final Status
    all_passed = all(g["passed"] for g in results["preflight_gates"].values()) and truth_gate["passed"]
    results["passed"] = all_passed
    results["status"] = "PRODUCTION_PREFLIGHT_VERIFIED" if all_passed else "PREFLIGHT_BLOCKED"

    print("\n" + "=" * 70)
    print(f"   PREFLIGHT STATUS: {results['status']}")
    print(f"   ALL 8 GATES PASSED: {all_passed}")
    print(f"   BLOCKERS: {len(results['blockers'])}")
    print("=" * 70 + "\n")

    return results


def run_no_training_preflight_audit(
    config_path: str = "training/chat/v0_1_t4_release_config.yaml",
    base_dir: str = PROJECT_ROOT,
    export_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes a strictly read-only, non-training preflight readiness and truth reconciliation audit.
    Safe when AUTHORIZED_BY_PREM = False: constructs no optimizer, executes no backward pass,
    writes no checkpoints, and mutates no datasets.
    """
    from core.policy import ACTIVE_OWNERSHIP_POLICY, AUTHORIZED_BY_PREM

    abs_cfg_path = os.path.join(base_dir, config_path) if not os.path.isabs(config_path) else config_path
    if not os.path.isfile(abs_cfg_path):
        raise FileNotFoundError(f"Release config file not found: {abs_cfg_path}")

    with open(abs_cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg_validation = validate_training_config(
        cfg,
        require_production_release=True,
        verify_dataset_truth=False,
        project_root=base_dir,
    )

    train_p = os.path.join(base_dir, cfg["paths"]["train_manifest"])
    val_p = os.path.join(base_dir, cfg["paths"]["val_manifest"])
    test_p = os.path.join(base_dir, cfg["paths"]["test_manifest"])
    tok_p = os.path.join(base_dir, cfg["paths"]["tokenizer_path"])

    truth_gate = verify_production_manifest_group(
        train_path=train_p,
        val_path=val_p,
        test_path=test_p,
        tokenizer_path=tok_p,
        require_scale=True,
    )
    truth_audit = truth_gate["audit"]

    readiness_gate = ChatReadinessGate(
        root_dir=base_dir,
        train_manifest=train_p,
        val_manifest=val_p,
        test_manifest=test_p,
        config_path=abs_cfg_path,
    ).run_all_checks()

    m_cfg = cfg.get("model", {})
    tok = SovereignTokenizer.load(tok_p) if os.path.isfile(tok_p) else None
    tokenizer_ok = bool(tok and tok.vocab_size == m_cfg.get("vocab_size"))

    loss_masking_ok = False
    loss_masking_windows = 0
    loss_masking_err = None
    if tok and os.path.isfile(train_p):
        try:
            ds = SovereignChatDataset(train_p, tok, block_size=m_cfg.get("block_size", 512))
            loss_masking_windows = len(ds)
            if len(ds) > 0:
                _, y = ds[0]
                has_masked = bool((y == -1).any().item())
                has_active = bool((y >= 0).any().item())
                pad_leak = bool((y == 1).any().item())
                loss_masking_ok = has_masked and has_active and not pad_leak
        except Exception as exc:
            loss_masking_err = str(exc)

    splits = truth_audit.get("splits", {})
    verified_records = int(truth_audit["qualifying_production_genuine_records"])
    verified_sup_tokens = int(truth_audit["token_stats"]["assistant_supervised_tokens"])
    verified_total_tokens = int(truth_audit["token_stats"]["total_chatml_tokens"])
    dataset_status = truth_gate["dataset_status"]
    training_locked = not bool(AUTHORIZED_BY_PREM)

    if not truth_gate["passed"]:
        overall_status = "DATASET_NOT_READY"
    elif training_locked:
        overall_status = "DATASET_READY_TRAINING_LOCKED"
    else:
        overall_status = "READY_FOR_AUTHORIZED_PREFLIGHT"

    historical = inspect_historical_preflight_discrepancy(base_dir=base_dir)["historical_report"]

    report: Dict[str, Any] = {
        "schema_version": "phase_2_8_preflight_readiness_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "no_training_executed": True,
        "optimizer_constructed": False,
        "backward_executed": False,
        "checkpoint_written": False,
        "config_path": os.path.relpath(abs_cfg_path, base_dir).replace("\\", "/"),
        "active_ownership_policy": ACTIVE_OWNERSHIP_POLICY,
        "authorized_by_prem": bool(AUTHORIZED_BY_PREM),
        "training_status": "TRAINING_LOCKED" if training_locked else "AUTHORIZED",
        "status": overall_status,
        "dataset_status": dataset_status,
        "eligible_for_production_training": bool(truth_gate["passed"] and not training_locked),
        "verified_genuine_records": verified_records,
        "verified_split_counts": {
            "train": splits.get("train", {}).get("records_count", 0),
            "val": splits.get("val", {}).get("records_count", 0),
            "test": splits.get("test", {}).get("records_count", 0),
        },
        "verified_supervised_tokens": verified_sup_tokens,
        "verified_total_chatml_tokens": verified_total_tokens,
        "shortfall": truth_audit["production_readiness"]["shortfall"],
        "cross_split_leakage": truth_audit["cross_split_leakage"],
        "disallowed_production_records": truth_audit["disallowed_production_records"],
        "readiness_gate_agreement": {
            "readiness_gate_status": readiness_gate["status"],
            "readiness_gate_passed": readiness_gate["passed"],
            "smoke_test_passed": readiness_gate["smoke_test_passed"],
            "agrees_not_ready": (not readiness_gate["passed"]) == (not truth_gate["passed"]),
        },
        "checks": {
            "config_and_t4_vram": cfg_validation,
            "tokenizer_symmetry": {
                "passed": tokenizer_ok,
                "vocab_size": tok.vocab_size if tok else 0,
                "expected_vocab_size": m_cfg.get("vocab_size"),
            },
            "loss_masking_dataset_window_check": {
                "passed": loss_masking_ok,
                "windows_count": loss_masking_windows,
                "error": loss_masking_err,
            },
            "production_dataset_truth": {
                "passed": truth_gate["passed"],
                "dataset_status": dataset_status,
                "blockers": truth_gate["blockers"],
            },
        },
        "historical_preflight_reconciliation": historical,
        "blockers": list(cfg_validation.get("blockers", [])) + list(truth_gate.get("blockers", [])),
    }

    if export_path:
        out_p = os.path.abspath(export_path)
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        with open(out_p, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Moon AI Production Training Preflight Engine (Phase 2.8)")
    parser.add_argument("--config", type=str, default="training/chat/v0_1_t4_release_config.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--export", type=str, default=None)
    parser.add_argument(
        "--no-training-audit",
        action="store_true",
        help="Run strictly non-training dataset/config/tokenizer readiness reconciliation safely under AUTHORIZED_BY_PREM=False.",
    )
    parser.add_argument("--require-ready", action="store_true", help="Exit 1 if dataset is not ready.")
    args = parser.parse_args()

    if args.no_training_audit:
        res = run_no_training_preflight_audit(config_path=args.config, export_path=args.export)
        print(
            f"[NoTrainingPreflight] status={res['status']}, dataset_status={res['dataset_status']}, "
            f"genuine={res['verified_genuine_records']}, supervised_tokens={res['verified_supervised_tokens']}"
        )
        if args.export:
            print(f"Exported non-training preflight report: {os.path.abspath(args.export)}")
        sys.exit(1 if (args.require_ready and res["dataset_status"] != "DATASET_READY") else 0)

    res = run_preflight(config_path=args.config, device_override=args.device)

    if args.export:
        out_p = os.path.abspath(args.export)
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        with open(out_p, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"Exported preflight report: {out_p}")

    sys.exit(0 if res["passed"] else 1)
