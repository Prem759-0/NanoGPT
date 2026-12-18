"""
training/pretrain/trainer.py
Stage A Sovereign Scratch-Only Causal Language Model Pretraining Engine.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Key Guarantees:
1. Random Gaussian initialization N(0, 0.02^2) exclusively from scratch.
2. Production training strictly gated by core.policy.assert_production_training_authorized.
3. Honors eval_interval, eval_iters, save_interval, and best_checkpoint_name improvements.
4. Atomic writes (temp file -> flush/fsync -> os.replace) for latest & best checkpoints.
5. Full recoverable state: model, optimizer, GradScaler, step, tokens_seen, best_val_loss,
   Python/NumPy/Torch CPU/CUDA RNG states, batch sampler RNG, and SHA-256 metadata seals.
6. Verifies tokenizer manifest binding, manifest hashes, architecture, and policy on resume.
7. Fails closed on non-finite loss/gradients, invalid overrides/schedules, or missing artifacts.
8. Keeps validation & test data strictly separated from gradient optimization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import torch

from core.policy import (
    AUTHORIZED_BY_PREM,
    POLICY_STRICT_SOVEREIGN_RANDOM_INIT,
    assert_production_training_authorized,
)
from datasets.chat.tokenizer import SovereignTokenizer
from datasets.pretrain.pipeline import atomic_replace_file, audit_pretrain_corpus
from model import GPT, GPTConfig
from training.common.checkpoint import (
    compute_file_sha256,
    get_current_rng_state,
    get_git_commit,
    restore_rng_state,
)
from training.common.seed import set_seed
from training.pretrain.config_validator import (
    DEFAULT_PRETRAIN_CONFIG_PATH,
    PROJECT_ROOT,
    load_pretrain_config,
    resolve_repo_path,
    validate_pretrain_config,
)
from training.pretrain.dataset import SovereignPretrainDataset, collate_pretrain_batch


def get_cosine_lr(
    step: int, warmup_iters: int, lr_decay_iters: int, learning_rate: float, min_lr: float
) -> float:
    """Linear warmup + cosine decay learning rate schedule."""
    if step < warmup_iters:
        return learning_rate * (step + 1) / max(1, warmup_iters)
    if step > lr_decay_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / max(1, lr_decay_iters - warmup_iters)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def _atomic_torch_save(payload: Dict[str, Any], target_path: str) -> None:
    """Writes a checkpoint payload to a temp file, flushes + fsyncs, and atomically replaces target."""
    abs_target = os.path.abspath(target_path)
    out_dir = os.path.dirname(abs_target)
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = os.path.join(out_dir, f".tmp_{os.getpid()}_{os.path.basename(abs_target)}")
    try:
        with open(tmp_path, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        atomic_replace_file(tmp_path, abs_target)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _compute_metadata_seal(meta: Dict[str, Any]) -> str:
    clean = {k: v for k, v in meta.items() if k != "metadata_sha256"}
    payload = json.dumps(clean, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_pretrain_checkpoint_metadata(
    config: Dict[str, Any],
    tokenizer: SovereignTokenizer,
    step: int,
    tokens_seen: int,
    train_loss: float,
    val_loss: Optional[float],
    train_manifest_path: str,
    val_manifest_path: str,
    best_val_loss: Optional[float] = None,
    last_lr: Optional[float] = None,
    eval_tokens_evaluated: int = 0,
) -> Dict[str, Any]:
    """Constructs tamper-evident metadata for Stage A pretraining checkpoints."""
    finite_val = val_loss is not None and math.isfinite(float(val_loss))
    meta: Dict[str, Any] = {
        "schema_version": "moon_pretrain_checkpoint_meta_v2",
        "learning_stage": "STAGE_A_RAW_TEXT_CAUSAL_PRETRAINING",
        "ownership_policy": POLICY_STRICT_SOVEREIGN_RANDOM_INIT,
        "initialization": "random_gaussian_scratch",
        "teacher_checkpoint_weights_transferred": False,
        "model_args": {
            "n_layer": int(config["model"]["n_layer"]),
            "n_head": int(config["model"]["n_head"]),
            "n_embd": int(config["model"]["n_embd"]),
            "block_size": int(config["model"]["block_size"]),
            "vocab_size": int(config["model"]["vocab_size"]),
            "dropout": float(config["model"].get("dropout", 0.0)),
            "bias": bool(config["model"].get("bias", False)),
        },
        "tokenizer_vocab_size": int(tokenizer.vocab_size),
        "tokenizer_config_hash": tokenizer.config_hash(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "train_loss": round(float(train_loss), 6),
        "val_loss": round(float(val_loss), 6) if finite_val else None,
        "best_val_loss": round(float(best_val_loss), 6)
        if (best_val_loss is not None and math.isfinite(float(best_val_loss)))
        else (round(float(val_loss), 6) if finite_val else None),
        "val_perplexity": round(math.exp(min(20.0, float(val_loss))), 4) if finite_val else None,
        "last_lr": float(last_lr) if last_lr is not None else None,
        "eval_tokens_evaluated": int(eval_tokens_evaluated),
        "train_manifest_sha256": compute_file_sha256(train_manifest_path),
        "val_manifest_sha256": compute_file_sha256(val_manifest_path),
        "seed": int(config.get("training", {}).get("seed", 1337)),
        "git_commit": get_git_commit(),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta["metadata_sha256"] = _compute_metadata_seal(meta)
    return meta


def verify_pretrain_checkpoint_metadata(
    ckpt_payload: Dict[str, Any],
    expected_config: Dict[str, Any],
    tokenizer: SovereignTokenizer,
    train_manifest_path: Optional[str] = None,
    val_manifest_path: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """Fail-closed verification of seal, policy, tokenizer, architecture & manifest hashes before resume."""
    errors: List[str] = []
    meta = ckpt_payload.get("metadata")
    if not isinstance(meta, dict):
        return False, ["Checkpoint missing 'metadata' dictionary."]

    expected_seal = meta.get("metadata_sha256")
    actual_seal = _compute_metadata_seal(meta)
    if not expected_seal or expected_seal != actual_seal:
        errors.append("Checkpoint metadata SHA-256 integrity seal mismatch (possible tampering).")

    if meta.get("ownership_policy") != POLICY_STRICT_SOVEREIGN_RANDOM_INIT:
        errors.append(f"Invalid ownership_policy={meta.get('ownership_policy')!r} on resume checkpoint.")
    if meta.get("learning_stage") != "STAGE_A_RAW_TEXT_CAUSAL_PRETRAINING":
        errors.append("Stage mismatch: resume checkpoint is not Stage A pretraining.")
    if meta.get("initialization") != "random_gaussian_scratch":
        errors.append("Initialization policy violation on checkpoint.")
    if meta.get("teacher_checkpoint_weights_transferred") is not False:
        errors.append("teacher_checkpoint_weights_transferred must be False.")

    if int(meta.get("tokenizer_vocab_size", -1)) != int(tokenizer.vocab_size):
        errors.append("Tokenizer vocab_size mismatch between checkpoint and active tokenizer.")
    if meta.get("tokenizer_config_hash") != tokenizer.config_hash():
        errors.append("Tokenizer config hash mismatch between checkpoint and active tokenizer.")

    if train_manifest_path and os.path.isfile(train_manifest_path):
        actual_train_sha = compute_file_sha256(train_manifest_path)
        if meta.get("train_manifest_sha256") != actual_train_sha:
            errors.append(
                f"Train manifest drift detected: checkpoint SHA {str(meta.get('train_manifest_sha256'))[:12]}... "
                f"!= current train manifest SHA {actual_train_sha[:12]}..."
            )
    if val_manifest_path and os.path.isfile(val_manifest_path):
        actual_val_sha = compute_file_sha256(val_manifest_path)
        if meta.get("val_manifest_sha256") != actual_val_sha:
            errors.append(
                f"Validation manifest drift detected: checkpoint SHA {str(meta.get('val_manifest_sha256'))[:12]}... "
                f"!= current val manifest SHA {actual_val_sha[:12]}..."
            )

    m_cfg = expected_config.get("model", {})
    c_args = meta.get("model_args", {})
    for key in ("n_layer", "n_head", "n_embd", "block_size", "vocab_size", "bias"):
        if c_args.get(key) != m_cfg.get(key):
            errors.append(f"Architecture mismatch on '{key}': ckpt={c_args.get(key)} vs cfg={m_cfg.get(key)}.")

    return len(errors) == 0, errors


def evaluate_pretrain_loss(
    model: GPT,
    dataset: SovereignPretrainDataset,
    device: str = "cpu",
    batch_size: int = 2,
    max_windows: Optional[int] = None,
    max_batches: Optional[int] = None,
) -> Tuple[float, float, int]:
    """
    Computes validation loss and perplexity with strict document-boundary attention isolation.
    Respects both explicit `max_batches` (from `eval_iters`) and `max_windows`.
    """
    if len(dataset) == 0:
        return float("inf"), float("inf"), 0

    eff_batch = max(1, int(batch_size))
    limit = len(dataset)
    if max_windows is not None:
        limit = min(limit, max(1, int(max_windows)))
    if max_batches is not None:
        limit = min(limit, max(1, int(max_batches)) * eff_batch)

    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_valid_tokens = 0

    with torch.no_grad():
        for start in range(0, limit, eff_batch):
            end = min(limit, start + eff_batch)
            x, y, doc_ids = collate_pretrain_batch([dataset[i] for i in range(start, end)])
            x = x.to(device)
            y = y.to(device)
            doc_ids = doc_ids.to(device)

            _, loss = model(x, targets=y, doc_ids=doc_ids)
            valid_cnt = int((y >= 0).sum().item())
            if valid_cnt > 0:
                if loss is None or not torch.isfinite(loss):
                    if was_training:
                        model.train()
                    raise RuntimeError("Non-finite validation loss encountered during Stage A evaluation.")
                total_loss += float(loss.item()) * valid_cnt
                total_valid_tokens += valid_cnt

    if was_training:
        model.train()

    if total_valid_tokens == 0:
        return float("inf"), float("inf"), 0
    mean_loss = total_loss / total_valid_tokens
    if not math.isfinite(mean_loss):
        raise RuntimeError(f"Non-finite mean validation loss computed: {mean_loss}")
    ppl = math.exp(min(20.0, mean_loss))
    return round(mean_loss, 6), round(ppl, 4), total_valid_tokens


def verify_random_gaussian_scratch_init(model: GPT) -> Dict[str, Any]:
    """Checks initial parameter statistics to verify clean scratch Gaussian initialization."""
    wte = model.transformer.wte.weight.detach()
    mean_val = float(wte.mean().item())
    std_val = float(wte.std().item())
    return {
        "wte_mean": round(mean_val, 5),
        "wte_std": round(std_val, 5),
        "within_scratch_bounds": abs(mean_val) < 0.01 and 0.005 <= std_val <= 0.04,
    }


def run_pretrain_dry_run(
    config_path: str = DEFAULT_PRETRAIN_CONFIG_PATH,
    tokenizer: Optional[SovereignTokenizer] = None,
) -> Dict[str, Any]:
    """Pure read-only pretraining readiness check (0 model weights allocated, 0 checkpoints written)."""
    cfg = load_pretrain_config(resolve_repo_path(config_path))
    paths = cfg.get("paths", {})
    train_p = resolve_repo_path(paths.get("train_manifest", "datasets/pretrain/manifests/pretrain_train.jsonl"))
    tok_p = resolve_repo_path(cfg.get("tokenizer", {}).get("tokenizer_path", "models/pretrain/tokenizer.json"))

    loaded_tok = tokenizer
    if loaded_tok is None and os.path.isfile(tok_p):
        loaded_tok = SovereignTokenizer.load(tok_p)

    ok, errs, details = validate_pretrain_config(
        cfg,
        tokenizer=loaded_tok,
        train_manifest_path=train_p,
        require_tokenizer_binding=bool(loaded_tok is not None and os.path.isfile(train_p)),
    )
    manifests_dir = os.path.dirname(train_p)
    staging_dir = os.path.join(os.path.dirname(manifests_dir), "staging")
    corpus_audit = audit_pretrain_corpus(manifests_dir=manifests_dir, staging_dir=staging_dir, tokenizer=loaded_tok)

    return {
        "mode": "PRETRAIN_DRY_RUN_ONLY",
        "config_valid": ok,
        "config_errors": errs,
        "tokenizer_present": loaded_tok is not None,
        "tokenizer_path": tok_p,
        "authorized_by_prem": AUTHORIZED_BY_PREM,
        "training_locked": not AUTHORIZED_BY_PREM,
        "checkpoints_written": 0,
        "corpus_audit": corpus_audit,
        **details,
    }


def run_pretrain_smoke_test(
    config: Dict[str, Any],
    manifest_path: str,
    tokenizer: SovereignTokenizer,
    device: str = "cpu",
    max_windows: int = 2,
) -> Dict[str, Any]:
    """
    Gradient-free mechanical smoke test for Stage A pretraining:
      - Uses mmap sharded SovereignPretrainDataset cleanly
      - Instantiates scratch random-init GPT model with fixed seed
      - Verifies Gaussian scratch stats & document-isolated forward loss/perplexity
      - ZERO optimizer updates and ZERO production checkpoints saved
    """
    ok, errs, details = validate_pretrain_config(config, tokenizer=tokenizer)
    if not ok:
        raise ValueError(f"Smoke test rejected invalid pretraining config: {'; '.join(errs)}")

    set_seed(int(config.get("training", {}).get("seed", 1337)))
    m_cfg = config["model"]
    gpt_conf = GPTConfig(
        block_size=int(m_cfg["block_size"]),
        vocab_size=int(m_cfg["vocab_size"]),
        n_layer=int(m_cfg["n_layer"]),
        n_head=int(m_cfg["n_head"]),
        n_embd=int(m_cfg["n_embd"]),
        dropout=float(m_cfg.get("dropout", 0.0)),
        bias=bool(m_cfg.get("bias", False)),
    )
    model = GPT(gpt_conf).to(device)
    init_stats = verify_random_gaussian_scratch_init(model)

    ds = SovereignPretrainDataset(
        manifest_path=manifest_path,
        tokenizer=tokenizer,
        block_size=gpt_conf.block_size,
        pack_sequences=bool(config.get("training", {}).get("sequence_packing", True)),
    )
    try:
        ds_stats = ds.stats()
        loss, ppl, tok_eval = evaluate_pretrain_loss(model, ds, device=device, batch_size=2, max_windows=max_windows)
    finally:
        ds.close()

    return {
        "mode": "PRETRAIN_GRADIENT_FREE_SMOKE_TEST",
        "parameters": sum(p.numel() for p in model.parameters()),
        "init_verification": init_stats,
        "dataset_stats": ds_stats,
        "forward_loss": loss,
        "forward_perplexity": ppl,
        "tokens_evaluated": tok_eval,
        "optimizer_steps_executed": 0,
        "checkpoints_written": 0,
        "compute_and_vram": details.get("compute_and_vram", {}),
    }


def _verify_all_gradients_finite(model: GPT) -> None:
    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Non-finite gradient (NaN/Inf) detected in parameter '{name}'. Training halted.")


def train_sovereign_pretrain(
    config_path: str = DEFAULT_PRETRAIN_CONFIG_PATH,
    tokenizer_path: Optional[str] = None,
    resume_from: Optional[str] = None,
    device: str = "cpu",
    max_iters_override: Optional[int] = None,
    train_shard_dir: Optional[str] = None,
    val_shard_dir: Optional[str] = None,
    require_tokenizer_binding: bool = True,
) -> Dict[str, Any]:
    """
    Production Stage A Scratch-Only Pretraining Loop.
    FAIL-CLOSED GUARD: Enforces assert_production_training_authorized FIRST.
    While core.policy.AUTHORIZED_BY_PREM is False, raises PermissionError before any model
    weights, shards, optimizer states, or checkpoints are touched.
    """
    assert_production_training_authorized("Stage A Sovereign Pretraining")

    resolved_cfg_path = resolve_repo_path(config_path)
    cfg = load_pretrain_config(resolved_cfg_path)

    paths = cfg.get("paths", {})
    train_manifest = resolve_repo_path(paths["train_manifest"])
    val_manifest = resolve_repo_path(paths["val_manifest"])
    ckpt_dir = resolve_repo_path(paths["checkpoint_dir"])
    latest_ckpt_name = str(paths["checkpoint_name"])
    best_ckpt_name = str(paths.get("best_checkpoint_name") or "moon_pretrain_v0_best.pt")

    tok_p = resolve_repo_path(tokenizer_path or cfg.get("tokenizer", {}).get("tokenizer_path", ""))
    if not os.path.isfile(tok_p):
        raise FileNotFoundError(f"Stage A tokenizer not found at '{tok_p}'. Build it cleanly first.")
    tokenizer = SovereignTokenizer.load(tok_p)

    ok, errs, _details = validate_pretrain_config(
        cfg,
        tokenizer=tokenizer,
        train_manifest_path=train_manifest,
        require_tokenizer_binding=require_tokenizer_binding,
    )
    if not ok:
        raise ValueError(f"Invalid pretraining configuration: {'; '.join(errs)}")

    tr = cfg["training"]
    m_cfg = cfg["model"]

    if max_iters_override is not None:
        if isinstance(max_iters_override, bool) or int(max_iters_override) <= 0:
            raise ValueError(f"max_iters_override must be a positive integer, got {max_iters_override!r}.")
    max_iters = int(max_iters_override if max_iters_override is not None else tr["max_iters"])
    eval_interval = int(tr["eval_interval"])
    eval_iters = int(tr["eval_iters"])
    save_interval = int(tr["save_interval"])
    warmup_iters = int(tr.get("warmup_iters", 100))
    lr_decay_iters = int(tr.get("lr_decay_iters", max_iters))
    batch_size = int(tr["batch_size"])
    grad_accum = int(tr["gradient_accumulation_steps"])
    seed = int(tr.get("seed", 1337))
    learning_rate = float(tr["learning_rate"])
    min_lr = float(tr["min_lr"])
    grad_clip = float(tr.get("grad_clip", 1.0))

    set_seed(seed)

    gpt_conf = GPTConfig(
        block_size=int(m_cfg["block_size"]),
        vocab_size=int(m_cfg["vocab_size"]),
        n_layer=int(m_cfg["n_layer"]),
        n_head=int(m_cfg["n_head"]),
        n_embd=int(m_cfg["n_embd"]),
        dropout=float(m_cfg.get("dropout", 0.0)),
        bias=bool(m_cfg.get("bias", False)),
    )
    model = GPT(gpt_conf).to(device)
    optimizer = model.configure_optimizers(
        weight_decay=float(tr.get("weight_decay", 0.1)),
        learning_rate=learning_rate,
        betas=(float(tr.get("beta1", 0.9)), float(tr.get("beta2", 0.95))),
        device_type="cuda" if str(device).startswith("cuda") else "cpu",
    )

    use_amp = str(device).startswith("cuda") and tr.get("mixed_precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()

    # Open ONLY train & val manifests cleanly as memory-mapped shards (NEVER read test manifest)
    train_ds = SovereignPretrainDataset(
        manifest_path=train_manifest,
        tokenizer=tokenizer,
        block_size=gpt_conf.block_size,
        expected_split="train",
        shard_dir=resolve_repo_path(train_shard_dir) if train_shard_dir else None,
    )
    val_ds = SovereignPretrainDataset(
        manifest_path=val_manifest,
        tokenizer=tokenizer,
        block_size=gpt_conf.block_size,
        expected_split="val",
        shard_dir=resolve_repo_path(val_shard_dir) if val_shard_dir else None,
    )

    try:
        if len(train_ds) == 0:
            raise RuntimeError("Stage A train dataset has 0 windows. Add and approve raw-text docs first.")

        start_step = 0
        tokens_seen = 0
        best_val_loss = float("inf")
        last_val_loss: Optional[float] = None
        last_val_ppl: Optional[float] = None
        last_eval_tokens = 0
        batch_rng = random.Random(seed)
        last_lr = learning_rate
        last_loss = float("nan")

        if resume_from:
            res_path = resolve_repo_path(resume_from)
            if not os.path.isfile(res_path):
                raise FileNotFoundError(f"Resume checkpoint not found: '{res_path}'")
            ckpt = torch.load(res_path, map_location=device, weights_only=True)
            res_ok, res_errs = verify_pretrain_checkpoint_metadata(
                ckpt,
                cfg,
                tokenizer,
                train_manifest_path=train_manifest,
                val_manifest_path=val_manifest,
            )
            if not res_ok:
                raise ValueError(f"Resume checkpoint integrity check failed: {'; '.join(res_errs)}")

            model.load_state_dict(ckpt["model"])
            if "optimizer" not in ckpt:
                raise ValueError("Resume checkpoint missing optimizer state.")
            optimizer.load_state_dict(ckpt["optimizer"])
            if scaler is not None and ckpt.get("scaler") is not None:
                scaler.load_state_dict(ckpt["scaler"])
            if ckpt.get("rng_states"):
                restore_rng_state(ckpt["rng_states"])
            if ckpt.get("batch_rng_state") is not None:
                batch_rng.setstate(ckpt["batch_rng_state"])

            start_step = int(ckpt["metadata"]["step"])
            tokens_seen = int(ckpt["metadata"]["tokens_seen"])
            if ckpt["metadata"].get("train_loss") is not None:
                last_loss = float(ckpt["metadata"]["train_loss"])
            if ckpt["metadata"].get("val_loss") is not None:
                last_val_loss = float(ckpt["metadata"]["val_loss"])
                last_val_ppl = ckpt["metadata"].get("val_perplexity")
            if ckpt["metadata"].get("best_val_loss") is not None:
                best_val_loss = float(ckpt["metadata"]["best_val_loss"])
            elif last_val_loss is not None:
                best_val_loss = last_val_loss

            if start_step > max_iters:
                raise ValueError(
                    f"Resume checkpoint step ({start_step}) exceeds configured max_iters ({max_iters})."
                )

        latest_ckpt_path = os.path.join(ckpt_dir, latest_ckpt_name)
        best_ckpt_path = os.path.join(ckpt_dir, best_ckpt_name)
        best_saved = False
        latest_saves = 0
        eval_history: List[Dict[str, Any]] = []
        optimizer_steps_executed = 0
        last_meta: Dict[str, Any] = {}

        def _build_full_payload(step_done: int, tr_l: float, v_l: Optional[float], cur_lr: float, ev_tok: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            meta = build_pretrain_checkpoint_metadata(
                config=cfg,
                tokenizer=tokenizer,
                step=step_done,
                tokens_seen=tokens_seen,
                train_loss=tr_l,
                val_loss=v_l,
                train_manifest_path=train_manifest,
                val_manifest_path=val_manifest,
                best_val_loss=best_val_loss,
                last_lr=cur_lr,
                eval_tokens_evaluated=ev_tok,
            )
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "rng_states": get_current_rng_state(),
                "batch_rng_state": batch_rng.getstate(),
                "model_args": meta["model_args"],
                "metadata": meta,
            }
            return payload, meta

        for step in range(start_step, max_iters):
            lr = get_cosine_lr(
                step,
                warmup_iters=warmup_iters,
                lr_decay_iters=lr_decay_iters,
                learning_rate=learning_rate,
                min_lr=min_lr,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            last_lr = lr

            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum):
                indices = [batch_rng.randrange(len(train_ds)) for _ in range(batch_size)]
                xb, yb, db = collate_pretrain_batch([train_ds[idx] for idx in indices])
                xb = xb.to(device)
                yb = yb.to(device)
                db = db.to(device)

                with autocast_ctx:
                    _, loss = model(xb, targets=yb, doc_ids=db)

                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss encountered at step {step + 1}: {loss!r}")

                scaled_loss = loss / grad_accum
                if scaler is not None and use_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                accum_loss += float(loss.item()) / grad_accum
                tokens_seen += int((yb >= 0).sum().item())

            if not math.isfinite(accum_loss):
                raise RuntimeError(f"Non-finite accumulated loss at step {step + 1}: {accum_loss}")

            if scaler is not None and use_amp:
                scaler.unscale_(optimizer)
            _verify_all_gradients_finite(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler is not None and use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer_steps_executed += 1
            step_completed = step + 1
            last_loss = accum_loss

            # Scheduled validation evaluation at eval_interval
            if step_completed % eval_interval == 0:
                if len(val_ds) > 0:
                    v_loss, v_ppl, ev_toks = evaluate_pretrain_loss(
                        model, val_ds, device=device, batch_size=batch_size, max_batches=eval_iters
                    )
                    last_val_loss = v_loss
                    last_val_ppl = v_ppl
                    last_eval_tokens = ev_toks
                    improved = v_loss < best_val_loss
                    if improved:
                        best_val_loss = v_loss
                    eval_history.append(
                        {
                            "step": step_completed,
                            "train_loss": round(last_loss, 6),
                            "val_loss": v_loss,
                            "val_perplexity": v_ppl,
                            "eval_tokens": ev_toks,
                            "lr": lr,
                            "improved_best": improved,
                        }
                    )
                    if improved:
                        best_payload, _ = _build_full_payload(
                            step_completed, last_loss, v_loss, lr, ev_toks
                        )
                        _atomic_torch_save(best_payload, best_ckpt_path)
                        best_saved = True

            # Scheduled latest recoverable checkpoint at save_interval
            if step_completed % save_interval == 0:
                latest_payload, last_meta = _build_full_payload(
                    step_completed, last_loss, last_val_loss, lr, last_eval_tokens
                )
                _atomic_torch_save(latest_payload, latest_ckpt_path)
                latest_saves += 1

        # Final evaluation & checkpoint reconciliation when loop reaches max_iters
        if optimizer_steps_executed > 0 and max_iters % eval_interval != 0 and len(val_ds) > 0:
            v_loss, v_ppl, ev_toks = evaluate_pretrain_loss(
                model, val_ds, device=device, batch_size=batch_size, max_batches=eval_iters
            )
            last_val_loss = v_loss
            last_val_ppl = v_ppl
            last_eval_tokens = ev_toks
            improved = v_loss < best_val_loss
            if improved:
                best_val_loss = v_loss
            eval_history.append(
                {
                    "step": max_iters,
                    "train_loss": round(last_loss, 6),
                    "val_loss": v_loss,
                    "val_perplexity": v_ppl,
                    "eval_tokens": ev_toks,
                    "lr": last_lr,
                    "improved_best": improved,
                }
            )
            if improved:
                best_payload, _ = _build_full_payload(
                    max_iters, last_loss, v_loss, last_lr, ev_toks
                )
                _atomic_torch_save(best_payload, best_ckpt_path)
                best_saved = True

        if optimizer_steps_executed > 0 and (max_iters % save_interval != 0 or latest_saves == 0):
            latest_payload, last_meta = _build_full_payload(
                max_iters, last_loss, last_val_loss, last_lr, last_eval_tokens
            )
            _atomic_torch_save(latest_payload, latest_ckpt_path)
            latest_saves += 1
        elif not last_meta:
            _, last_meta = _build_full_payload(
                max_iters, last_loss, last_val_loss, last_lr, last_eval_tokens
            )

        return {
            "status": "COMPLETED",
            "checkpoint_path": latest_ckpt_path,
            "latest_checkpoint_path": latest_ckpt_path,
            "best_checkpoint_path": best_ckpt_path if (best_saved or os.path.isfile(best_ckpt_path)) else None,
            "step": max_iters,
            "start_step": start_step,
            "optimizer_steps_executed": optimizer_steps_executed,
            "tokens_seen": tokens_seen,
            "eval_tokens_evaluated": last_eval_tokens,
            "train_loss": round(last_loss, 6) if math.isfinite(last_loss) else None,
            "val_loss": last_val_loss,
            "val_perplexity": last_val_ppl,
            "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
            "final_lr": last_lr,
            "latest_saves_count": latest_saves,
            "best_checkpoint_saved": best_saved,
            "eval_history": eval_history,
            "metadata_sha256": last_meta.get("metadata_sha256"),
        }
    finally:
        train_ds.close()
        val_ds.close()


def main():
    parser = argparse.ArgumentParser(description="Moon AI Stage A Sovereign Pretraining CLI")
    parser.add_argument("--config", type=str, default=DEFAULT_PRETRAIN_CONFIG_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Pure read-only config, VRAM & corpus audit")
    args = parser.parse_args()

    if args.dry_run:
        res = run_pretrain_dry_run(config_path=args.config)
        print(json.dumps(res, indent=2))
        return

    try:
        res = train_sovereign_pretrain(config_path=args.config)
        print(json.dumps(res, indent=2))
    except PermissionError as exc:
        print(f"LOCKED: {exc}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
