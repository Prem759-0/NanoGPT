"""
training/pretrain/trainer.py
Stage A Sovereign Scratch-Only Causal Language Model Pretraining Engine.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Key Guarantees:
1. Random Gaussian initialization N(0, 0.02^2) exclusively from scratch;
   GPT.from_pretrained and third-party weights are unconditionally rejected.
2. Production optimization and production checkpoint writing strictly gated behind
   core.policy.assert_production_training_authorized("Stage A Sovereign Pretraining").
3. Packed document boundary isolation via GPT.build_document_causal_mask(doc_ids).
4. Dry-run and mechanical smoke-test modes NEVER write production checkpoints or
   mutate production model weights when AUTHORIZED_BY_PREM is False.
5. Cryptographic checkpoint metadata seal & architecture/tokenizer symmetry checks
   before resume.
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
from datasets.pretrain.pipeline import audit_pretrain_corpus
from model import GPT, GPTConfig
from training.common.checkpoint import compute_file_sha256, get_git_commit
from training.common.seed import set_seed
from training.pretrain.config_validator import (
    DEFAULT_PRETRAIN_CONFIG_PATH,
    load_pretrain_config,
    validate_pretrain_config,
)
from training.pretrain.dataset import SovereignPretrainDataset


def get_cosine_lr(step: int, warmup_iters: int, lr_decay_iters: int, learning_rate: float, min_lr: float) -> float:
    """Linear warmup + cosine decay schedule for scratch LLM pretraining."""
    if step < warmup_iters:
        return learning_rate * (step + 1) / max(1, warmup_iters)
    if step > lr_decay_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / max(1, lr_decay_iters - warmup_iters)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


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
) -> Dict[str, Any]:
    """Constructs tamper-evident metadata for Stage A pretraining checkpoints."""
    meta: Dict[str, Any] = {
        "schema_version": "moon_pretrain_checkpoint_meta_v1",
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
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_config_hash": tokenizer.config_hash(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "train_loss": round(float(train_loss), 6),
        "val_loss": round(float(val_loss), 6) if val_loss is not None else None,
        "val_perplexity": round(math.exp(min(20.0, float(val_loss))), 4) if val_loss is not None else None,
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
) -> Tuple[bool, List[str]]:
    """Fail-closed verification before resuming a Stage A pretraining checkpoint."""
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
) -> Tuple[float, float, int]:
    """Computes validation/test cross-entropy loss and perplexity with document-boundary attention isolation."""
    if len(dataset) == 0:
        return float("inf"), float("inf"), 0

    model.eval()
    limit = len(dataset) if max_windows is None else min(len(dataset), int(max_windows))
    total_loss = 0.0
    total_valid_tokens = 0

    with torch.no_grad():
        for start in range(0, limit, max(1, batch_size)):
            end = min(limit, start + max(1, batch_size))
            xs, ys, ds = zip(*(dataset[i] for i in range(start, end)))
            x = torch.stack(xs, dim=0).to(device)
            y = torch.stack(ys, dim=0).to(device)
            doc_ids = torch.stack(ds, dim=0).to(device)

            _, loss = model(x, targets=y, doc_ids=doc_ids)
            valid_cnt = int((y >= 0).sum().item())
            if loss is not None and torch.isfinite(loss) and valid_cnt > 0:
                total_loss += float(loss.item()) * valid_cnt
                total_valid_tokens += valid_cnt

    if total_valid_tokens == 0:
        return float("inf"), float("inf"), 0
    mean_loss = total_loss / total_valid_tokens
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
    cfg = load_pretrain_config(config_path)
    ok, errs, details = validate_pretrain_config(cfg, tokenizer=tokenizer)
    paths = cfg.get("paths", {})
    train_p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), paths.get("train_manifest", ""))
    manifests_dir = os.path.dirname(train_p)
    staging_dir = os.path.join(os.path.dirname(manifests_dir), "staging")
    corpus_audit = audit_pretrain_corpus(manifests_dir=manifests_dir, staging_dir=staging_dir, tokenizer=tokenizer)

    return {
        "mode": "PRETRAIN_DRY_RUN_ONLY",
        "config_valid": ok,
        "config_errors": errs,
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
      - Instantiates a scratch random-init GPT model with the exact seed
      - Verifies Gaussian scratch stats, packed doc-boundary mask forward loss & perplexity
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
    loss, ppl, tok_eval = evaluate_pretrain_loss(model, ds, device=device, batch_size=2, max_windows=max_windows)

    return {
        "mode": "PRETRAIN_GRADIENT_FREE_SMOKE_TEST",
        "parameters": sum(p.numel() for p in model.parameters()),
        "init_verification": init_stats,
        "dataset_stats": ds.stats(),
        "forward_loss": loss,
        "forward_perplexity": ppl,
        "tokens_evaluated": tok_eval,
        "optimizer_steps_executed": 0,
        "checkpoints_written": 0,
        "compute_and_vram": details.get("compute_and_vram", {}),
    }


def train_sovereign_pretrain(
    config_path: str = DEFAULT_PRETRAIN_CONFIG_PATH,
    tokenizer_path: Optional[str] = None,
    resume_from: Optional[str] = None,
    device: str = "cpu",
    max_iters_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Production Stage A Scratch-Only Pretraining Loop.
    FAIL-CLOSED GUARD: Always enforces assert_production_training_authorized FIRST.
    While core.policy.AUTHORIZED_BY_PREM is False, execution stops immediately with zero
    optimizer steps or checkpoint writes.
    """
    assert_production_training_authorized("Stage A Sovereign Pretraining")

    cfg = load_pretrain_config(config_path)
    tok_p = tokenizer_path or cfg.get("tokenizer", {}).get("tokenizer_path", "")
    tokenizer = SovereignTokenizer.load(tok_p)
    ok, errs, details = validate_pretrain_config(cfg, tokenizer=tokenizer)
    if not ok:
        raise ValueError(f"Invalid pretraining configuration: {'; '.join(errs)}")

    tr = cfg["training"]
    m_cfg = cfg["model"]
    paths = cfg["paths"]

    seed = int(tr.get("seed", 1337))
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
        learning_rate=float(tr.get("learning_rate", 6e-4)),
        betas=(float(tr.get("beta1", 0.9)), float(tr.get("beta2", 0.95))),
        device_type="cuda" if str(device).startswith("cuda") else "cpu",
    )

    use_amp = str(device).startswith("cuda") and tr.get("mixed_precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()
    )

    train_manifest = paths["train_manifest"]
    val_manifest = paths["val_manifest"]
    train_ds = SovereignPretrainDataset(train_manifest, tokenizer, block_size=gpt_conf.block_size, expected_split="train")
    val_ds = SovereignPretrainDataset(val_manifest, tokenizer, block_size=gpt_conf.block_size, expected_split="val")

    if len(train_ds) == 0:
        raise RuntimeError("Stage A train dataset has 0 windows. Add and approve raw-text docs first.")

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")

    if resume_from:
        ckpt = torch.load(resume_from, map_location=device, weights_only=True)
        res_ok, res_errs = verify_pretrain_checkpoint_metadata(ckpt, cfg, tokenizer)
        if not res_ok:
            raise ValueError(f"Resume checkpoint integrity check failed: {'; '.join(res_errs)}")
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["metadata"]["step"])
        tokens_seen = int(ckpt["metadata"]["tokens_seen"])
        if ckpt["metadata"].get("val_loss") is not None:
            best_val_loss = float(ckpt["metadata"]["val_loss"])

    max_iters = int(max_iters_override or tr["max_iters"])
    batch_size = int(tr["batch_size"])
    grad_accum = int(tr["gradient_accumulation_steps"])
    rng = random.Random(seed + start_step)

    last_loss = float("nan")
    for step in range(start_step, max_iters):
        lr = get_cosine_lr(
            step,
            warmup_iters=int(tr.get("warmup_iters", 100)),
            lr_decay_iters=int(tr.get("lr_decay_iters", max_iters)),
            learning_rate=float(tr["learning_rate"]),
            min_lr=float(tr.get("min_lr", 6e-5)),
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            indices = [rng.randrange(len(train_ds)) for _ in range(batch_size)]
            xs, ys, ds = zip(*(train_ds[idx] for idx in indices))
            xb = torch.stack(xs, dim=0).to(device)
            yb = torch.stack(ys, dim=0).to(device)
            db = torch.stack(ds, dim=0).to(device)

            with autocast_ctx:
                _, loss = model(xb, targets=yb, doc_ids=db)
                scaled_loss = loss / grad_accum

            if scaler is not None and use_amp:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += float(loss.item()) / grad_accum
            tokens_seen += int((yb >= 0).sum().item())

        if scaler is not None and use_amp:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr.get("grad_clip", 1.0)))
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr.get("grad_clip", 1.0)))
            optimizer.step()
        last_loss = accum_loss

    val_loss, val_ppl, _ = evaluate_pretrain_loss(model, val_ds, device=device, batch_size=batch_size)
    ckpt_dir = paths["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    out_path = os.path.join(ckpt_dir, paths["checkpoint_name"])
    meta = build_pretrain_checkpoint_metadata(
        config=cfg,
        tokenizer=tokenizer,
        step=max_iters,
        tokens_seen=tokens_seen,
        train_loss=last_loss,
        val_loss=val_loss,
        train_manifest_path=train_manifest,
        val_manifest_path=val_manifest,
    )
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_args": meta["model_args"],
            "metadata": meta,
        },
        out_path,
    )
    return {
        "status": "COMPLETED",
        "checkpoint_path": out_path,
        "step": max_iters,
        "tokens_seen": tokens_seen,
        "train_loss": round(last_loss, 6),
        "val_loss": val_loss,
        "val_perplexity": val_ppl,
        "best_val_loss": min(best_val_loss, val_loss),
        "metadata_sha256": meta["metadata_sha256"],
    }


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
