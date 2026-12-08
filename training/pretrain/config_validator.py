"""
training/pretrain/config_validator.py
Stage A Sovereign Raw-Text Pretraining Configuration Validator & Compute Estimator.
Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import yaml

from core.policy import (
    AUTHORIZED_BY_PREM,
    POLICY_STRICT_SOVEREIGN_RANDOM_INIT,
    validate_production_policy,
)
from model import GPT, GPTConfig
from training.common.checkpoint import compute_file_sha256

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_PRETRAIN_CONFIG_PATH = os.path.join(PROJECT_ROOT, "training", "pretrain", "config.yaml")


def resolve_repo_path(path: str, base_dir: str = PROJECT_ROOT) -> str:
    """Resolves relative paths against repository root (not caller CWD) while preserving absolute paths."""
    if not path:
        return ""
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(base_dir, path))


def validate_tokenizer_manifest_binding(
    tokenizer: Any,
    train_manifest_path: Optional[str] = None,
    require_binding: bool = False,
) -> List[str]:
    """
    Ensures a Stage A tokenizer cannot silently be paired with the wrong manifest or split.
    """
    errs: List[str] = []
    meta = getattr(tokenizer, "training_metadata", {}) or {}
    trained_split = meta.get("trained_on_split")
    if trained_split in ("val", "test", "all", "eval"):
        errs.append(f"Tokenizer leakage violation: trained_on_split={trained_split!r} is forbidden.")

    tok_manifest_sha = meta.get("train_manifest_sha256")
    if require_binding:
        if trained_split not in ("train", "train_only"):
            errs.append(f"Tokenizer requires train-only provenance; found trained_on_split={trained_split!r}.")
        if not tok_manifest_sha:
            errs.append("Tokenizer metadata missing 'train_manifest_sha256' binding.")

    if tok_manifest_sha and train_manifest_path and os.path.isfile(train_manifest_path):
        actual_sha = compute_file_sha256(train_manifest_path)
        if tok_manifest_sha.lower() != actual_sha.lower():
            errs.append(
                f"Tokenizer/manifest mismatch: tokenizer trained on manifest SHA {tok_manifest_sha[:12]}... "
                f"!= target train manifest SHA {actual_sha[:12]}..."
            )
    return errs


def load_pretrain_config(config_path: str = DEFAULT_PRETRAIN_CONFIG_PATH) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid pretraining YAML config at {config_path}")
    return data


def _compute_exact_gpt_params(model_cfg: Dict[str, Any]) -> Tuple[int, int]:
    """Computes exact total and non-positional-embedding GPT parameters via GPTConfig."""
    gpt_cfg = GPTConfig(
        block_size=int(model_cfg["block_size"]),
        vocab_size=int(model_cfg["vocab_size"]),
        n_layer=int(model_cfg["n_layer"]),
        n_head=int(model_cfg["n_head"]),
        n_embd=int(model_cfg["n_embd"]),
        dropout=float(model_cfg.get("dropout", 0.0)),
        bias=bool(model_cfg.get("bias", False)),
    )
    # Analytical formula matching model.py exactly without allocating full tensors unless needed:
    v = gpt_cfg.vocab_size
    b = gpt_cfg.block_size
    l = gpt_cfg.n_layer
    d = gpt_cfg.n_embd
    bias = gpt_cfg.bias
    # wte: v*d (weight-tied with lm_head!), wpe: b*d, ln_f: d (+d if bias)
    wte = v * d
    wpe = b * d
    ln_f = d + (d if bias else 0)
    # per Block: ln_1(d [+d]), c_attn(d*3d [+3d]), c_proj(d*d [+d]), ln_2(d [+d]), c_fc(d*4d [+4d]), c_proj(4d*d [+d])
    per_block = (
        d + (d if bias else 0)
        + 3 * d * d + (3 * d if bias else 0)
        + d * d + (d if bias else 0)
        + d + (d if bias else 0)
        + 4 * d * d + (4 * d if bias else 0)
        + 4 * d * d + (d if bias else 0)
    )
    total_params = wte + wpe + ln_f + l * per_block
    non_emb_params = total_params - wpe
    return total_params, non_emb_params


def estimate_pretrain_compute_and_vram(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculates exact model parameter breakdown, analytical VRAM footprint, FLOPs/token,
    Chinchilla compute-optimal token requirements, and hardware runtime guidance.
    """
    m = config.get("model", {})
    t = config.get("training", {})
    exact_params, non_pos_params = _compute_exact_gpt_params(m)
    vocab_size = int(m["vocab_size"])
    n_embd = int(m["n_embd"])
    block_size = int(m["block_size"])
    n_layer = int(m["n_layer"])
    batch_size = int(t.get("batch_size", 4))
    grad_accum = int(t.get("gradient_accumulation_steps", 8))
    max_iters = int(t.get("max_iters", 1000))

    emb_params = vocab_size * n_embd
    weights_fp16_mb = (exact_params * 2) / (1024 ** 2)
    grads_fp16_mb = (exact_params * 2) / (1024 ** 2)
    adamw_fp32_mb = (exact_params * 12) / (1024 ** 2)  # master fp32 + m + v
    # Activation estimate: batch * seq * layers * ~10 * n_embd * 2 bytes + attn logits
    act_bytes = batch_size * block_size * n_layer * (12 * n_embd + int(m["n_head"]) * block_size) * 2
    activations_mb = act_bytes / (1024 ** 2)
    cuda_overhead_mb = 600.0
    total_vram_mb = weights_fp16_mb + grads_fp16_mb + adamw_fp32_mb + activations_mb + cuda_overhead_mb

    tokens_per_step = batch_size * grad_accum * block_size
    configured_tokens_seen = max_iters * tokens_per_step
    flops_per_token = 6 * non_pos_params
    chinchilla_tokens = 20 * exact_params

    # Conservative effective FLOP/s for throughput planning (~30% MFU on Colab T4 ~65 TFLOPS FP16 -> ~19.5 TF/s)
    t4_effective_flops = 19.5e12
    l4_effective_flops = 36.0e12
    a100_effective_flops = 95.0e12

    chinchilla_total_flops = flops_per_token * chinchilla_tokens
    return {
        "exact_parameters": exact_params,
        "non_positional_parameters": non_pos_params,
        "embedding_parameters": emb_params,
        "embedding_share_pct": round((emb_params / max(1, exact_params)) * 100.0, 2),
        "weights_fp16_mb": round(weights_fp16_mb, 2),
        "gradients_fp16_mb": round(grads_fp16_mb, 2),
        "adamw_fp32_mb": round(adamw_fp32_mb, 2),
        "activations_mb": round(activations_mb, 2),
        "estimated_peak_vram_mb": round(total_vram_mb, 2),
        "t4_16gb_fits": total_vram_mb < 14800.0,
        "tokens_per_optimizer_step": tokens_per_step,
        "configured_total_tokens_seen": configured_tokens_seen,
        "flops_per_token_6N": flops_per_token,
        "chinchilla_optimal_tokens_20N": chinchilla_tokens,
        "chinchilla_compute_hours_estimate": {
            "colab_t4_fp16": round(chinchilla_total_flops / t4_effective_flops / 3600.0, 2),
            "l4_24gb_fp16": round(chinchilla_total_flops / l4_effective_flops / 3600.0, 2),
            "a100_40gb_bf16": round(chinchilla_total_flops / a100_effective_flops / 3600.0, 2),
        },
        "configured_run_hours_estimate_t4": round(
            (flops_per_token * configured_tokens_seen) / t4_effective_flops / 3600.0, 3
        ),
    }


def validate_pretrain_config(
    config: Dict[str, Any],
    tokenizer: Any = None,
    train_manifest_path: Optional[str] = None,
    require_tokenizer_binding: bool = False,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Validates Stage A scratch-only pretraining configuration, schedule parameters,
    strict sovereign policy, zero teacher weights/distillation, and tokenizer symmetry.
    """
    errors: List[str] = []
    if not isinstance(config, dict):
        return False, ["Pretraining config must be a dictionary."], {}

    stage = config.get("learning_stage")
    if stage != "STAGE_A_RAW_TEXT_CAUSAL_PRETRAINING":
        errors.append(
            f"Invalid learning_stage={stage!r}; pretraining engine strictly requires "
            "'STAGE_A_RAW_TEXT_CAUSAL_PRETRAINING'."
        )

    pol = config.get("ownership_policy")
    try:
        validate_production_policy(pol)
    except Exception as exc:
        errors.append(f"Policy rejection: {exc}")

    td = config.get("teacher_distillation", {})
    if not isinstance(td, dict):
        errors.append("Missing 'teacher_distillation' section.")
    else:
        if td.get("enabled") is not False:
            errors.append("teacher_distillation.enabled must be strictly False.")
        if td.get("allow_teacher_demonstrations") is not False:
            errors.append("teacher_distillation.allow_teacher_demonstrations must be strictly False.")
        if td.get("prohibit_teacher_checkpoint_weights") is not True:
            errors.append("teacher_distillation.prohibit_teacher_checkpoint_weights must be True.")

    m = config.get("model", {})
    if m.get("init_from") != "scratch":
        errors.append(f"model.init_from={m.get('init_from')!r} rejected; must be 'scratch'.")
    if m.get("initialization") != "random_gaussian_scratch":
        errors.append("model.initialization must be 'random_gaussian_scratch'.")

    try:
        n_layer = int(m["n_layer"])
        n_head = int(m["n_head"])
        n_embd = int(m["n_embd"])
        block_size = int(m["block_size"])
        vocab_size = int(m["vocab_size"])
        if n_layer <= 0 or n_head <= 0 or n_embd <= 0 or block_size <= 0 or vocab_size < 263:
            errors.append("Model dimensions must be positive and vocab_size >= 263.")
        if n_embd % n_head != 0:
            errors.append(f"Invalid attention geometry: n_embd ({n_embd}) % n_head ({n_head}) != 0.")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"Incomplete or invalid model geometry: {exc}")

    tok_cfg = config.get("tokenizer", {})
    if tok_cfg and m.get("vocab_size") != tok_cfg.get("vocab_size"):
        errors.append(
            f"Tokenizer config vocab_size ({tok_cfg.get('vocab_size')}) != model.vocab_size ({m.get('vocab_size')})."
        )
    if tok_cfg.get("fit_split_only") != "train":
        errors.append("tokenizer.fit_split_only must be explicitly 'train' to prohibit val/test leakage.")

    if tokenizer is not None:
        if int(tokenizer.vocab_size) != int(m.get("vocab_size", -1)):
            errors.append(
                f"Loaded tokenizer vocab_size ({tokenizer.vocab_size}) != model.vocab_size ({m.get('vocab_size')})."
            )
        errors.extend(
            validate_tokenizer_manifest_binding(
                tokenizer,
                train_manifest_path=train_manifest_path,
                require_binding=require_tokenizer_binding,
            )
        )

    tr = config.get("training", {})
    if tr.get("loss_objective") != "causal_next_token_all_nonpad":
        errors.append("Stage A pretraining must use loss_objective='causal_next_token_all_nonpad'.")
    if float(tr.get("learning_rate", 0.0)) <= 0:
        errors.append("learning_rate must be > 0.")
    if float(tr.get("min_lr", 0.0)) < 0:
        errors.append("min_lr must be >= 0.")
    if int(tr.get("batch_size", 0)) <= 0 or int(tr.get("gradient_accumulation_steps", 0)) <= 0:
        errors.append("batch_size and gradient_accumulation_steps must be >= 1.")
    for sched_key in ("max_iters", "eval_interval", "eval_iters", "save_interval", "lr_decay_iters"):
        if int(tr.get(sched_key, 0)) <= 0:
            errors.append(f"training.{sched_key} must be >= 1.")
    if int(tr.get("warmup_iters", -1)) < 0:
        errors.append("training.warmup_iters must be >= 0.")

    compute_summary = estimate_pretrain_compute_and_vram(config) if not errors else {}
    return len(errors) == 0, errors, {
        "ownership_policy": POLICY_STRICT_SOVEREIGN_RANDOM_INIT,
        "authorized_by_prem": AUTHORIZED_BY_PREM,
        "compute_and_vram": compute_summary,
    }
