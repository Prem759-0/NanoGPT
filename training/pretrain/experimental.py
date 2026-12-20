"""
training/pretrain/experimental.py
Isolated Experimental First Model v0 Trainer & One-Shot Authorization Engine.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Key Isolation Guarantees:
1. Leaves `core.policy.AUTHORIZED_BY_PREM = False` and production training/verifiers untouched.
2. Uses distinct `learning_stage = "MOON_EXP_FIRST_MODEL_V0"`, `is_experimental = True`,
   and `production_eligible = False` across config, authorization, and checkpoint metadata.
3. Requires a local one-shot owner authorization JSON bound to exact SHA-256 hashes of
   config, train manifest, val manifest, and tokenizer (and exact checkpoint SHA-256 for resume).
   NOTE: A name inside JSON + SHA-256 verifies integrity only, NOT cryptographic identity.
4. Consumes `authorization_id` atomically BEFORE the first optimizer update to prevent replay.
5. Restricts all checkpoint writes strictly inside `models/checkpoints/experimental/`.
6. Never reads the test manifest during training or validation-based checkpoint selection.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import random
import re
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import torch

from core.policy import (
    POLICY_STRICT_SOVEREIGN_RANDOM_INIT,
    validate_production_policy,
)
from datasets.chat.tokenizer import SovereignTokenizer
from datasets.pretrain.pipeline import atomic_replace_file, iter_pretrain_manifest
from model import GPT, GPTConfig
from training.common.checkpoint import (
    compute_file_sha256,
    get_current_rng_state,
    get_git_commit,
    restore_rng_state,
)
from training.common.seed import set_seed
from training.pretrain.config_validator import (
    PROJECT_ROOT,
    _compute_exact_gpt_params,
    load_pretrain_config,
    resolve_repo_path,
    validate_tokenizer_manifest_binding,
)
from training.pretrain.dataset import SovereignPretrainDataset, collate_pretrain_batch
from training.pretrain.trainer import (
    _atomic_torch_save,
    _verify_all_gradients_finite,
    evaluate_pretrain_loss,
    get_cosine_lr,
)

EXP_LEARNING_STAGE = "MOON_EXP_FIRST_MODEL_V0"
EXP_MODEL_TRACK = "moon-exp-first-model-v0"
EXP_META_SCHEMA_VERSION = "moon_exp_first_model_checkpoint_meta_v1"
EXP_AUTH_SCHEMA_VERSION = "moon_exp_owner_authorization_v1"
EXP_PROMOTION_STATUS = "EXPERIMENTAL_NOT_ELIGIBLE_FOR_PRODUCTION"
DEFAULT_EXP_CONFIG_PATH = os.path.join(PROJECT_ROOT, "training", "pretrain", "config_exp_first_run.yaml")
DEFAULT_EXP_CHECKPOINT_ROOT = os.path.join(PROJECT_ROOT, "models", "checkpoints", "experimental")

MAX_EXP_PARAMETERS = 10_000_000
TIMING_PROBE_MAX_ITERS_CAP = 5
INITIAL_MAX_ITERS_CAP = 100
RESUME_MAX_ITERS_HARD_CAP = 200
_PURPOSE_STEP_CAPS: Dict[str, int] = {
    "timing_probe": TIMING_PROBE_MAX_ITERS_CAP,
    "initial_experimental_run": INITIAL_MAX_ITERS_CAP,
    "resume_experimental_run": RESUME_MAX_ITERS_HARD_CAP,
}
_AUTH_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,128}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _compute_exp_metadata_seal(meta: Dict[str, Any]) -> str:
    clean = {k: v for k, v in meta.items() if k != "metadata_sha256"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _ensure_strictly_inside_dir(target_path: str, allowed_root: str) -> str:
    real_root = os.path.realpath(os.path.abspath(allowed_root))
    real_target = os.path.realpath(os.path.abspath(target_path))
    if os.path.commonpath([real_root, real_target]) != real_root:
        raise PermissionError(
            f"Checkpoint directory escape rejected: '{target_path}' is outside '{allowed_root}'."
        )
    return real_target


def validate_experimental_config(
    config: Dict[str, Any],
    *,
    tokenizer: Optional[SovereignTokenizer] = None,
    train_manifest_path: Optional[str] = None,
    allowed_checkpoint_root: str = DEFAULT_EXP_CHECKPOINT_ROOT,
    require_tokenizer_binding: bool = False,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validates an isolated experimental first-model config (strictly distinct from production)."""
    errors: List[str] = []
    if not isinstance(config, dict):
        return False, ["Experimental config must be a dictionary."], {}

    if config.get("learning_stage") != EXP_LEARNING_STAGE:
        errors.append(f"Invalid learning_stage={config.get('learning_stage')!r}; expected {EXP_LEARNING_STAGE!r}.")
    if config.get("model_track") != EXP_MODEL_TRACK:
        errors.append(f"Invalid model_track={config.get('model_track')!r}; expected {EXP_MODEL_TRACK!r}.")
    if config.get("is_experimental") is not True:
        errors.append("Experimental config must explicitly set is_experimental: true.")
    if config.get("production_eligible") is not False:
        errors.append("Experimental config must explicitly set production_eligible: false.")

    try:
        validate_production_policy(config.get("ownership_policy"))
    except Exception as exc:
        errors.append(f"Ownership policy violation: {exc}")

    td = config.get("teacher_distillation", {})
    if not isinstance(td, dict) or td.get("enabled") is not False or td.get("allow_teacher_demonstrations") is not False or td.get("prohibit_teacher_checkpoint_weights") is not True:
        errors.append("teacher_distillation must strictly prohibit teacher data and weights.")

    m = config.get("model", {})
    if m.get("init_from") != "scratch" or m.get("initialization") != "random_gaussian_scratch":
        errors.append("Experimental model must strictly initialize from 'random_gaussian_scratch'.")

    exact_params = 0
    non_pos_params = 0
    try:
        exact_params, non_pos_params = _compute_exact_gpt_params(m)
        if exact_params <= 0 or exact_params > MAX_EXP_PARAMETERS:
            errors.append(
                f"Experimental parameter count ({exact_params:,}) exceeds limit ({MAX_EXP_PARAMETERS:,})."
            )
        if int(m["n_embd"]) % int(m["n_head"]) != 0:
            errors.append("n_embd must be divisible by n_head.")
        if int(m["vocab_size"]) < 263:
            errors.append("vocab_size must be >= 263.")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"Invalid model geometry: {exc}")

    tok_cfg = config.get("tokenizer", {})
    if tok_cfg.get("fit_split_only") != "train":
        errors.append("tokenizer.fit_split_only must be 'train'.")
    if tok_cfg and m.get("vocab_size") != tok_cfg.get("vocab_size"):
        errors.append(
            f"Tokenizer config vocab_size ({tok_cfg.get('vocab_size')}) != model.vocab_size ({m.get('vocab_size')})."
        )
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
    max_iters = int(tr.get("max_iters", 0))
    if max_iters <= 0 or max_iters > RESUME_MAX_ITERS_HARD_CAP:
        errors.append(f"training.max_iters ({max_iters}) must be in [1, {RESUME_MAX_ITERS_HARD_CAP}].")
    for k in ("batch_size", "gradient_accumulation_steps", "eval_interval", "eval_iters", "save_interval"):
        if int(tr.get(k, 0)) <= 0:
            errors.append(f"training.{k} must be >= 1.")

    ckpt_dir_raw = str((config.get("paths") or {}).get("checkpoint_dir") or "")
    try:
        _ensure_strictly_inside_dir(resolve_repo_path(ckpt_dir_raw), allowed_checkpoint_root)
    except PermissionError as exc:
        errors.append(str(exc))

    return len(errors) == 0, errors, {
        "exact_parameters": exact_params,
        "non_positional_parameters": non_pos_params,
        "learning_stage": EXP_LEARNING_STAGE,
        "is_experimental": True,
        "production_eligible": False,
    }


def _parse_iso_utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def verify_and_consume_experimental_authorization(
    *,
    auth_file_path: str,
    config_path: str,
    train_manifest_path: str,
    val_manifest_path: str,
    tokenizer_path: str,
    checkpoint_dir: str,
    requested_max_iters: int,
    exact_params: int,
    consumed_auth_dir: str,
    allowed_checkpoint_root: str = DEFAULT_EXP_CHECKPOINT_ROOT,
    expected_purpose: str = "initial_experimental_run",
    resume_checkpoint_path: Optional[str] = None,
    consume: bool = True,
) -> Dict[str, Any]:
    """
    Verifies a local one-shot experimental owner authorization record and atomically
    consumes its unique `authorization_id` before any optimizer update runs.

    NOTE: A name string + SHA-256 hash inside JSON proves file integrity only,
    NOT cryptographic identity of the author.
    """
    if not auth_file_path or not os.path.isfile(auth_file_path):
        raise PermissionError(
            f"Experimental authorization file missing: '{auth_file_path}'. Training remains locked."
        )

    auth_sha = compute_file_sha256(auth_file_path)
    try:
        with open(auth_file_path, "r", encoding="utf-8") as af:
            auth = json.load(af)
    except json.JSONDecodeError as exc:
        raise PermissionError(f"Malformed experimental authorization JSON: {exc}") from exc
    if not isinstance(auth, dict):
        raise PermissionError("Experimental authorization file must be a JSON object.")

    if auth.get("schema_version") != EXP_AUTH_SCHEMA_VERSION:
        raise PermissionError(f"Unsupported authorization schema_version: {auth.get('schema_version')!r}.")
    if auth.get("authorized") is not True:
        raise PermissionError("Experimental authorization record has authorized != true.")
    auth_by = str(auth.get("authorized_by") or "").strip()
    if not auth_by or "auto" in auth_by.lower():
        raise PermissionError("Explicit human 'authorized_by' attribution is required.")

    auth_id = str(auth.get("authorization_id") or "").strip()
    if not _AUTH_ID_RE.match(auth_id) or ".." in auth_id or "/" in auth_id or "\\" in auth_id:
        raise PermissionError(f"Invalid or unsafe unique 'authorization_id': {auth_id!r}.")

    raw_purpose = auth.get("purpose")
    if not isinstance(raw_purpose, str) or not raw_purpose.strip():
        raise PermissionError("Authorization missing explicit 'purpose'.")
    purpose = raw_purpose.strip()
    if purpose not in _PURPOSE_STEP_CAPS:
        raise PermissionError(f"Unsupported authorization purpose: {purpose!r}.")
    if purpose != expected_purpose:
        raise PermissionError(
            f"Authorization purpose mismatch: record purpose={purpose!r}, required={expected_purpose!r}."
        )
    if auth.get("ownership_policy") != POLICY_STRICT_SOVEREIGN_RANDOM_INIT:
        raise PermissionError("Authorization ownership_policy must be STRICT_SOVEREIGN_RANDOM_INIT_ONLY.")
    if auth.get("learning_stage") != EXP_LEARNING_STAGE:
        raise PermissionError(f"Authorization learning_stage must be {EXP_LEARNING_STAGE!r}.")

    statement = str(auth.get("statement") or "").strip()
    if "experimental" not in statement.lower() or "production" not in statement.lower():
        raise PermissionError(
            "Authorization requires an explicit statement declaring experimental-only scope (not production)."
        )

    try:
        exp_dt = _parse_iso_utc(auth["expires_at_utc"])
    except Exception as exc:
        raise PermissionError(f"Invalid or missing 'expires_at_utc': {exc}") from exc
    if exp_dt <= datetime.now(timezone.utc):
        raise PermissionError(f"Experimental authorization '{auth_id}' has expired at {auth['expires_at_utc']}.")

    # Strict checkpoint directory isolation
    resolved_ckpt_dir = _ensure_strictly_inside_dir(checkpoint_dir, allowed_checkpoint_root)
    auth_ckpt_dir = _ensure_strictly_inside_dir(
        resolve_repo_path(str(auth.get("checkpoint_dir") or "")), allowed_checkpoint_root
    )
    if auth_ckpt_dir != resolved_ckpt_dir:
        raise PermissionError("Authorization checkpoint_dir does not match configured experimental checkpoint_dir.")

    # Hard purpose-specific caps on steps & parameters
    if isinstance(requested_max_iters, bool) or int(requested_max_iters) <= 0:
        raise PermissionError(f"requested_max_iters must be a positive integer, got {requested_max_iters!r}.")
    requested_iters_int = int(requested_max_iters)

    cap_ceiling = _PURPOSE_STEP_CAPS[expected_purpose]
    raw_cap = auth.get("max_iters_cap", 0)
    if isinstance(raw_cap, bool):
        raise PermissionError("Authorization max_iters_cap must be an integer.")
    auth_iters_cap = int(raw_cap)
    if auth_iters_cap <= 0 or auth_iters_cap > cap_ceiling:
        raise PermissionError(
            f"Authorization max_iters_cap ({auth_iters_cap}) exceeds {expected_purpose} limit ({cap_ceiling})."
        )
    if requested_iters_int > auth_iters_cap:
        raise PermissionError(
            f"Requested max_iters ({requested_iters_int}) exceeds authorized cap ({auth_iters_cap})."
        )

    auth_params_cap = int(auth.get("max_params_cap", 0))
    if auth_params_cap <= 0 or auth_params_cap > MAX_EXP_PARAMETERS:
        raise PermissionError(f"Authorization max_params_cap ({auth_params_cap}) exceeds {MAX_EXP_PARAMETERS:,}.")
    if exact_params > auth_params_cap:
        raise PermissionError(f"Model parameters ({exact_params:,}) exceed authorized cap ({auth_params_cap:,}).")

    # Exact SHA-256 artifact bindings
    checks = [
        ("config_sha256", config_path),
        ("train_manifest_sha256", train_manifest_path),
        ("val_manifest_sha256", val_manifest_path),
        ("tokenizer_sha256", tokenizer_path),
    ]
    for key, fpath in checks:
        expected_sha = str(auth.get(key) or "").strip().lower()
        if not _SHA256_RE.match(expected_sha):
            raise PermissionError(f"Authorization missing valid 64-hex '{key}'.")
        actual_sha = compute_file_sha256(fpath).lower()
        if actual_sha != expected_sha:
            raise PermissionError(
                f"Authorization SHA-256 mismatch for '{key}': expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
            )

    if expected_purpose == "resume_experimental_run":
        if not resume_checkpoint_path or not os.path.isfile(resume_checkpoint_path):
            raise PermissionError("Resume authorization requires an existing experimental checkpoint path.")
        exp_ckpt_sha = str(auth.get("resume_checkpoint_sha256") or "").strip().lower()
        if not _SHA256_RE.match(exp_ckpt_sha):
            raise PermissionError("Resume authorization missing valid 'resume_checkpoint_sha256'.")
        actual_ckpt_sha = compute_file_sha256(resume_checkpoint_path).lower()
        if actual_ckpt_sha != exp_ckpt_sha:
            raise PermissionError(
                f"Resume checkpoint SHA-256 mismatch: expected {exp_ckpt_sha[:12]}..., got {actual_ckpt_sha[:12]}..."
            )

    # Atomic one-shot consumption using O_CREAT | O_EXCL to prevent replay
    resolved_consumed_dir = _ensure_strictly_inside_dir(consumed_auth_dir, allowed_checkpoint_root)
    os.makedirs(resolved_consumed_dir, exist_ok=True)
    receipt_path = os.path.join(resolved_consumed_dir, f"{auth_id}.json")
    ledger_path = os.path.join(resolved_consumed_dir, "consumed_authorizations.jsonl")

    if os.path.exists(receipt_path):
        raise PermissionError(
            f"Replay blocked: experimental authorization_id '{auth_id}' has already been consumed."
        )

    result = {
        "authorization_id": auth_id,
        "authorization_record_sha256": auth_sha,
        "authorized_by": auth_by,
        "purpose": purpose,
        "max_iters_cap": auth_iters_cap,
        "consumed": consume,
        "receipt_path": receipt_path,
        "identity_disclaimer": (
            "Local owner authorization record validated by SHA-256 integrity and one-shot consumption; "
            "JSON authorized_by text is not cryptographic identity verification."
        ),
    }

    if consume:
        receipt = {
            **result,
            "consumed_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_sha256": compute_file_sha256(config_path),
            "train_manifest_sha256": compute_file_sha256(train_manifest_path),
            "val_manifest_sha256": compute_file_sha256(val_manifest_path),
            "tokenizer_sha256": compute_file_sha256(tokenizer_path),
            "resume_checkpoint_sha256": compute_file_sha256(resume_checkpoint_path) if resume_checkpoint_path else None,
        }
        try:
            fd = os.open(receipt_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise PermissionError(
                f"Replay blocked concurrently: authorization_id '{auth_id}' already consumed."
            ) from exc
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as rf:
            json.dump(receipt, rf, indent=2, ensure_ascii=False)
            rf.write("\n")
            rf.flush()
            os.fsync(rf.fileno())
        with open(ledger_path, "a", encoding="utf-8", newline="\n") as lf:
            lf.write(json.dumps(receipt, ensure_ascii=False) + "\n")
            lf.flush()
            os.fsync(lf.fileno())

    return result


def build_experimental_checkpoint_metadata(
    *,
    config: Dict[str, Any],
    config_path: str,
    authorization_record_sha256: str,
    authorization_id: str,
    tokenizer: SovereignTokenizer,
    tokenizer_path: str,
    exact_params: int,
    step: int,
    tokens_seen: int,
    train_loss: float,
    val_loss: float,
    best_val_loss: float,
    eval_tokens_evaluated: int,
    last_lr: float,
    train_manifest_path: str,
    val_manifest_path: str,
) -> Dict[str, Any]:
    """Builds sealed experimental checkpoint metadata (refuses missing/non-finite real losses)."""
    if step <= 0:
        raise ValueError("Cannot build trained experimental checkpoint metadata with step <= 0.")
    if not math.isfinite(train_loss) or not math.isfinite(val_loss):
        raise ValueError(
            f"Refusing placeholder/non-finite losses in experimental metadata: train={train_loss!r}, val={val_loss!r}."
        )

    m = config["model"]
    meta: Dict[str, Any] = {
        "schema_version": EXP_META_SCHEMA_VERSION,
        "learning_stage": EXP_LEARNING_STAGE,
        "model_track": EXP_MODEL_TRACK,
        "ownership_policy": POLICY_STRICT_SOVEREIGN_RANDOM_INIT,
        "is_experimental": True,
        "production_eligible": False,
        "promotion_status": EXP_PROMOTION_STATUS,
        "initialization": "random_gaussian_scratch",
        "teacher_checkpoint_weights_transferred": False,
        "config_path": os.path.basename(config_path),
        "config_sha256": compute_file_sha256(config_path),
        "authorization_id": authorization_id,
        "authorization_record_sha256": authorization_record_sha256,
        "model_args": {
            "n_layer": int(m["n_layer"]),
            "n_head": int(m["n_head"]),
            "n_embd": int(m["n_embd"]),
            "block_size": int(m["block_size"]),
            "vocab_size": int(m["vocab_size"]),
            "dropout": float(m.get("dropout", 0.1)),
            "bias": bool(m.get("bias", False)),
        },
        "exact_parameters": int(exact_params),
        "tokenizer_path": os.path.basename(tokenizer_path),
        "tokenizer_sha256": compute_file_sha256(tokenizer_path),
        "tokenizer_vocab_size": int(tokenizer.vocab_size),
        "tokenizer_config_hash": tokenizer.config_hash(),
        "train_manifest_sha256": compute_file_sha256(train_manifest_path),
        "val_manifest_sha256": compute_file_sha256(val_manifest_path),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "train_loss": round(float(train_loss), 6),
        "val_loss": round(float(val_loss), 6),
        "best_val_loss": round(float(best_val_loss), 6),
        "val_perplexity": round(math.exp(min(20.0, float(val_loss))), 4),
        "eval_tokens_evaluated": int(eval_tokens_evaluated),
        "last_lr": float(last_lr),
        "seed": int(config.get("training", {}).get("seed", 1337)),
        "git_commit": get_git_commit(),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta["metadata_sha256"] = _compute_exp_metadata_seal(meta)
    return meta


def verify_experimental_checkpoint_metadata(
    ckpt_payload: Dict[str, Any],
    *,
    expected_config: Optional[Dict[str, Any]] = None,
    config_path: Optional[str] = None,
    tokenizer: Optional[SovereignTokenizer] = None,
    tokenizer_path: Optional[str] = None,
    train_manifest_path: Optional[str] = None,
    val_manifest_path: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    meta = ckpt_payload.get("metadata")
    if not isinstance(meta, dict):
        return False, ["Experimental checkpoint missing metadata dict."]
    if meta.get("schema_version") != EXP_META_SCHEMA_VERSION:
        errors.append(f"Unexpected schema_version: {meta.get('schema_version')!r}.")
    if meta.get("learning_stage") != EXP_LEARNING_STAGE:
        errors.append("Checkpoint learning_stage mismatch.")
    if meta.get("is_experimental") is not True or meta.get("production_eligible") is not False:
        errors.append("Experimental isolation flags tampered.")
    if meta.get("promotion_status") != EXP_PROMOTION_STATUS:
        errors.append("promotion_status tampered.")
    if meta.get("ownership_policy") != POLICY_STRICT_SOVEREIGN_RANDOM_INIT:
        errors.append("ownership_policy violation.")
    if meta.get("initialization") != "random_gaussian_scratch":
        errors.append("initialization must be 'random_gaussian_scratch'.")
    if meta.get("teacher_checkpoint_weights_transferred") is not False:
        errors.append("teacher_checkpoint_weights_transferred must be False.")
    if not meta.get("metadata_sha256") or meta["metadata_sha256"] != _compute_exp_metadata_seal(meta):
        errors.append("Experimental metadata SHA-256 seal mismatch.")

    # Validate required security-critical SHA-256 fields exist and are valid hex
    for sha_key in ("config_sha256", "tokenizer_sha256", "train_manifest_sha256", "val_manifest_sha256"):
        val = str(meta.get(sha_key) or "").lower()
        if not _SHA256_RE.match(val):
            errors.append(f"Missing or malformed '{sha_key}' in experimental checkpoint metadata.")

    # Validate cumulative step bounds
    raw_step = meta.get("step")
    if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step <= 0 or raw_step > RESUME_MAX_ITERS_HARD_CAP:
        errors.append(
            f"Invalid checkpoint step={raw_step!r}; must satisfy 0 < step <= {RESUME_MAX_ITERS_HARD_CAP}."
        )

    # Validate exact_parameters bounds
    raw_params = meta.get("exact_parameters")
    if isinstance(raw_params, bool) or not isinstance(raw_params, int) or raw_params <= 0 or raw_params > MAX_EXP_PARAMETERS:
        errors.append(
            f"Invalid exact_parameters={raw_params!r}; must satisfy 0 < params <= {MAX_EXP_PARAMETERS:,}."
        )

    if config_path and os.path.isfile(config_path):
        if str(meta.get("config_sha256") or "").lower() != compute_file_sha256(config_path).lower():
            errors.append("Checkpoint config_sha256 mismatch against active config.")
    if tokenizer_path and os.path.isfile(tokenizer_path):
        if str(meta.get("tokenizer_sha256") or "").lower() != compute_file_sha256(tokenizer_path).lower():
            errors.append("Checkpoint tokenizer_sha256 mismatch against active tokenizer file.")
    if tokenizer is not None:
        if meta.get("tokenizer_config_hash") != tokenizer.config_hash():
            errors.append("Tokenizer config hash mismatch.")
        if int(meta.get("tokenizer_vocab_size", -1)) != int(tokenizer.vocab_size):
            errors.append("Tokenizer vocab_size mismatch.")
    if train_manifest_path and os.path.isfile(train_manifest_path):
        if str(meta.get("train_manifest_sha256") or "").lower() != compute_file_sha256(train_manifest_path).lower():
            errors.append("Train manifest SHA-256 drift detected.")
    if val_manifest_path and os.path.isfile(val_manifest_path):
        if str(meta.get("val_manifest_sha256") or "").lower() != compute_file_sha256(val_manifest_path).lower():
            errors.append("Val manifest SHA-256 drift detected.")
    if expected_config is not None:
        m_cfg = expected_config.get("model", {})
        c_args = meta.get("model_args", {})
        for k in ("n_layer", "n_head", "n_embd", "block_size", "vocab_size", "bias"):
            if c_args.get(k) != m_cfg.get(k):
                errors.append(f"Architecture mismatch on '{k}'.")
        try:
            exp_params, _ = _compute_exact_gpt_params(m_cfg)
            if isinstance(raw_params, int) and not isinstance(raw_params, bool) and raw_params != exp_params:
                errors.append(
                    f"Checkpoint exact_parameters ({raw_params:,}) != expected config parameters ({exp_params:,})."
                )
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"Cannot compute expected config parameters: {exc}")
    return len(errors) == 0, errors


def promote_experimental_checkpoint(ckpt_path: str) -> None:
    """Explicit fail-closed guard: experimental first-model checkpoints can never be promoted."""
    raise PermissionError(
        f"Promotion blocked: '{ckpt_path}' is an experimental checkpoint "
        f"({EXP_PROMOTION_STATUS}) and is permanently ineligible for production promotion."
    )


def _configure_experimental_adamw(
    model: GPT,
    *,
    weight_decay: float,
    learning_rate: float,
    betas: Tuple[float, float],
    device_type: str,
) -> torch.optim.AdamW:
    """
    Isolated AdamW optimizer builder strictly for authorized experimental runs.
    Leaves `model.configure_optimizers()` and `assert_production_training_authorized()`
    permanently locked behind `AUTHORIZED_BY_PREM = False`.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    decay_params = [p for p in params if p.dim() >= 2]
    nodecay_params = [p for p in params if p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device_type == "cuda"
    extra_args = {"fused": True} if use_fused else {}
    return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)


def run_experimental_timing_probe(
    *,
    config_path: str = DEFAULT_EXP_CONFIG_PATH,
    auth_file_path: str,
    device: str = "cpu",
    probe_steps: int = 5,
    allowed_checkpoint_root: str = DEFAULT_EXP_CHECKPOINT_ROOT,
) -> Dict[str, Any]:
    """Runs a real-data timing & VRAM probe (no checkpoints written; consumes probe authorization)."""
    resolved_cfg = resolve_repo_path(config_path)
    cfg = load_pretrain_config(resolved_cfg)
    paths = cfg["paths"]
    train_manifest = resolve_repo_path(paths["train_manifest"])
    val_manifest = resolve_repo_path(paths["val_manifest"])
    tok_p = resolve_repo_path(cfg["tokenizer"]["tokenizer_path"])
    ckpt_dir = resolve_repo_path(paths["checkpoint_dir"])
    consumed_dir = resolve_repo_path(paths.get("consumed_auth_dir") or os.path.join(ckpt_dir, ".consumed_authorizations"))

    if not os.path.isfile(tok_p):
        raise FileNotFoundError(f"Experimental tokenizer missing: '{tok_p}'.")
    tokenizer = SovereignTokenizer.load(tok_p)
    ok, errs, details = validate_experimental_config(
        cfg,
        tokenizer=tokenizer,
        train_manifest_path=train_manifest,
        allowed_checkpoint_root=allowed_checkpoint_root,
        require_tokenizer_binding=True,
    )
    if not ok:
        raise ValueError(f"Invalid experimental config: {'; '.join(errs)}")

    # Re-verify TRAIN manifest approved status & validate probe auth BEFORE consuming
    if sum(1 for _ in iter_pretrain_manifest(train_manifest, verify_approved=True, expected_split="train")) == 0:
        raise RuntimeError("Approved TRAIN manifest contains 0 documents.")

    steps = int(probe_steps)
    if steps <= 0 or steps > TIMING_PROBE_MAX_ITERS_CAP:
        raise ValueError(f"probe_steps must be in [1, {TIMING_PROBE_MAX_ITERS_CAP}], got {probe_steps!r}.")

    verify_and_consume_experimental_authorization(
        auth_file_path=auth_file_path,
        config_path=resolved_cfg,
        train_manifest_path=train_manifest,
        val_manifest_path=val_manifest,
        tokenizer_path=tok_p,
        checkpoint_dir=ckpt_dir,
        requested_max_iters=steps,
        exact_params=details["exact_parameters"],
        consumed_auth_dir=consumed_dir,
        allowed_checkpoint_root=allowed_checkpoint_root,
        expected_purpose="timing_probe",
        consume=False,
    )

    tr = cfg["training"]
    m_cfg = cfg["model"]
    set_seed(int(tr.get("seed", 1337)))
    model = GPT(GPTConfig(
        block_size=int(m_cfg["block_size"]),
        vocab_size=int(m_cfg["vocab_size"]),
        n_layer=int(m_cfg["n_layer"]),
        n_head=int(m_cfg["n_head"]),
        n_embd=int(m_cfg["n_embd"]),
        dropout=float(m_cfg.get("dropout", 0.1)),
        bias=bool(m_cfg.get("bias", False)),
    )).to(device)
    optimizer = _configure_experimental_adamw(
        model,
        weight_decay=float(tr.get("weight_decay", 0.1)),
        learning_rate=float(tr["learning_rate"]),
        betas=(float(tr.get("beta1", 0.9)), float(tr.get("beta2", 0.95))),
        device_type="cuda" if str(device).startswith("cuda") else "cpu",
    )
    use_amp = str(device).startswith("cuda") and tr.get("mixed_precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()

    batch_size = int(tr["batch_size"])
    grad_accum = int(tr["gradient_accumulation_steps"])
    rng = random.Random(int(tr.get("seed", 1337)))

    with SovereignPretrainDataset(
        manifest_path=train_manifest,
        tokenizer=tokenizer,
        block_size=int(m_cfg["block_size"]),
        expected_split="train",
        shard_dir=resolve_repo_path(paths["train_shard_dir"]) if paths.get("train_shard_dir") else None,
    ) as train_ds:
        if len(train_ds) == 0:
            raise RuntimeError("Experimental train dataset has 0 windows.")
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        # Consume one-shot probe receipt immediately before the first probe optimizer step
        verify_and_consume_experimental_authorization(
            auth_file_path=auth_file_path,
            config_path=resolved_cfg,
            train_manifest_path=train_manifest,
            val_manifest_path=val_manifest,
            tokenizer_path=tok_p,
            checkpoint_dir=ckpt_dir,
            requested_max_iters=steps,
            exact_params=details["exact_parameters"],
            consumed_auth_dir=consumed_dir,
            allowed_checkpoint_root=allowed_checkpoint_root,
            expected_purpose="timing_probe",
            consume=True,
        )
        t0 = time.perf_counter()
        last_loss = 0.0
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _g in range(grad_accum):
                idxs = [rng.randrange(len(train_ds)) for _ in range(batch_size)]
                xb, yb, db = collate_pretrain_batch([train_ds[i] for i in idxs])
                xb, yb, db = xb.to(device), yb.to(device), db.to(device)
                with autocast_ctx:
                    _, loss = model(xb, targets=yb, doc_ids=db)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss during timing probe: {loss!r}")
                if scaler is not None and use_amp:
                    scaler.scale(loss / grad_accum).backward()
                else:
                    (loss / grad_accum).backward()
                accum_loss += float(loss.item()) / grad_accum
            if scaler is not None and use_amp:
                scaler.unscale_(optimizer)
            _verify_all_gradients_finite(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr.get("grad_clip", 1.0)))
            if scaler is not None and use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            last_loss = accum_loss
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            if str(device).startswith("cuda")
            else None
        )

    return {
        "mode": "EXPERIMENTAL_REAL_DATA_TIMING_PROBE",
        "device": device,
        "probe_steps": steps,
        "elapsed_ms_total": round(elapsed_ms, 2),
        "ms_per_step": round(elapsed_ms / steps, 2),
        "estimated_100_steps_minutes": round((elapsed_ms / steps) * 100.0 / 60000.0, 2),
        "peak_vram_mb": peak_vram_mb,
        "last_probe_loss": round(last_loss, 6),
        "checkpoints_written": 0,
    }


def train_experimental_first_model(
    *,
    config_path: str = DEFAULT_EXP_CONFIG_PATH,
    auth_file_path: str,
    device: str = "cpu",
    resume_from: Optional[str] = None,
    max_iters_override: Optional[int] = None,
    allowed_checkpoint_root: str = DEFAULT_EXP_CHECKPOINT_ROOT,
) -> Dict[str, Any]:
    """
    Runs isolated Moon AI First Model v0 experimental training strictly from scratch
    (or resumes from an exact SHA-verified experimental checkpoint with separate resume auth).
    Never reads test_manifest and never writes outside models/checkpoints/experimental/.
    """
    resolved_cfg = resolve_repo_path(config_path)
    cfg = load_pretrain_config(resolved_cfg)
    paths = cfg["paths"]
    train_manifest = resolve_repo_path(paths["train_manifest"])
    val_manifest = resolve_repo_path(paths["val_manifest"])
    tok_p = resolve_repo_path(cfg["tokenizer"]["tokenizer_path"])
    ckpt_dir = resolve_repo_path(paths["checkpoint_dir"])
    consumed_dir = resolve_repo_path(paths.get("consumed_auth_dir") or os.path.join(ckpt_dir, ".consumed_authorizations"))

    if not os.path.isfile(tok_p):
        raise FileNotFoundError(f"Experimental tokenizer not found: '{tok_p}'.")
    tokenizer = SovereignTokenizer.load(tok_p)

    ok, errs, details = validate_experimental_config(
        cfg,
        tokenizer=tokenizer,
        train_manifest_path=train_manifest,
        allowed_checkpoint_root=allowed_checkpoint_root,
        require_tokenizer_binding=True,
    )
    if not ok:
        raise ValueError(f"Invalid experimental configuration: {'; '.join(errs)}")

    tr = cfg["training"]
    m_cfg = cfg["model"]
    max_iters = int(max_iters_override if max_iters_override is not None else tr["max_iters"])
    purpose = "resume_experimental_run" if resume_from else "initial_experimental_run"
    resolved_resume = resolve_repo_path(resume_from) if resume_from else None
    if resolved_resume:
        _ensure_strictly_inside_dir(resolved_resume, allowed_checkpoint_root)

    # Step 1: Validate authorization WITHOUT consuming yet (prevents burning receipt on recoverable errors)
    auth_preflight = verify_and_consume_experimental_authorization(
        auth_file_path=auth_file_path,
        config_path=resolved_cfg,
        train_manifest_path=train_manifest,
        val_manifest_path=val_manifest,
        tokenizer_path=tok_p,
        checkpoint_dir=ckpt_dir,
        requested_max_iters=max_iters,
        exact_params=details["exact_parameters"],
        consumed_auth_dir=consumed_dir,
        allowed_checkpoint_root=allowed_checkpoint_root,
        expected_purpose=purpose,
        resume_checkpoint_path=resolved_resume,
        consume=False,
    )

    # Step 2: Re-verify ALL records in TRAIN & VAL manifests (even when prebuilt shards exist; never open TEST)
    train_manifest_records = sum(
        1 for _ in iter_pretrain_manifest(train_manifest, verify_approved=True, expected_split="train")
    )
    val_manifest_records = sum(
        1 for _ in iter_pretrain_manifest(val_manifest, verify_approved=True, expected_split="val")
    )
    if train_manifest_records == 0 or val_manifest_records == 0:
        raise RuntimeError("Both approved TRAIN and VAL manifests must contain >= 1 approved document.")

    seed = int(tr.get("seed", 1337))
    set_seed(seed)
    model = GPT(GPTConfig(
        block_size=int(m_cfg["block_size"]),
        vocab_size=int(m_cfg["vocab_size"]),
        n_layer=int(m_cfg["n_layer"]),
        n_head=int(m_cfg["n_head"]),
        n_embd=int(m_cfg["n_embd"]),
        dropout=float(m_cfg.get("dropout", 0.1)),
        bias=bool(m_cfg.get("bias", False)),
    )).to(device)
    optimizer = _configure_experimental_adamw(
        model,
        weight_decay=float(tr.get("weight_decay", 0.1)),
        learning_rate=float(tr["learning_rate"]),
        betas=(float(tr.get("beta1", 0.9)), float(tr.get("beta2", 0.95))),
        device_type="cuda" if str(device).startswith("cuda") else "cpu",
    )

    use_amp = str(device).startswith("cuda") and tr.get("mixed_precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()

    batch_size = int(tr["batch_size"])
    grad_accum = int(tr["gradient_accumulation_steps"])
    eval_interval = int(tr["eval_interval"])
    eval_iters = int(tr["eval_iters"])
    save_interval = int(tr["save_interval"])
    warmup_iters = int(tr.get("warmup_iters", 10))
    lr_decay_iters = int(tr.get("lr_decay_iters", max_iters))
    learning_rate = float(tr["learning_rate"])
    min_lr = float(tr["min_lr"])
    grad_clip = float(tr.get("grad_clip", 1.0))

    latest_path = os.path.join(ckpt_dir, str(paths["checkpoint_name"]))
    best_path = os.path.join(ckpt_dir, str(paths["best_checkpoint_name"]))
    _ensure_strictly_inside_dir(latest_path, allowed_checkpoint_root)
    _ensure_strictly_inside_dir(best_path, allowed_checkpoint_root)

    train_ds = SovereignPretrainDataset(
        manifest_path=train_manifest,
        tokenizer=tokenizer,
        block_size=int(m_cfg["block_size"]),
        expected_split="train",
        shard_dir=resolve_repo_path(paths["train_shard_dir"]) if paths.get("train_shard_dir") else None,
    )
    val_ds = SovereignPretrainDataset(
        manifest_path=val_manifest,
        tokenizer=tokenizer,
        block_size=int(m_cfg["block_size"]),
        expected_split="val",
        shard_dir=resolve_repo_path(paths["val_shard_dir"]) if paths.get("val_shard_dir") else None,
    )

    try:
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise RuntimeError("Both approved train and val datasets must contain >= 1 window.")

        start_step = 0
        tokens_seen = 0
        best_val_loss = float("inf")
        last_val_loss = float("nan")
        last_eval_tokens = 0
        last_loss = float("nan")
        batch_rng = random.Random(seed)

        if resolved_resume:
            ckpt = torch.load(resolved_resume, map_location=device, weights_only=True)
            v_ok, v_errs = verify_experimental_checkpoint_metadata(
                ckpt,
                expected_config=cfg,
                config_path=resolved_cfg,
                tokenizer=tokenizer,
                tokenizer_path=tok_p,
                train_manifest_path=train_manifest,
                val_manifest_path=val_manifest,
            )
            if not v_ok:
                raise ValueError(f"Experimental resume checkpoint verification failed: {'; '.join(v_errs)}")
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if scaler is not None and ckpt.get("scaler") is not None:
                scaler.load_state_dict(ckpt["scaler"])
            if ckpt.get("rng_states"):
                restore_rng_state(ckpt["rng_states"])
            if ckpt.get("batch_rng_state") is not None:
                batch_rng.setstate(ckpt["batch_rng_state"])
            start_step = int(ckpt["metadata"]["step"])
            tokens_seen = int(ckpt["metadata"]["tokens_seen"])
            best_val_loss = float(ckpt["metadata"]["best_val_loss"])
            last_val_loss = float(ckpt["metadata"]["val_loss"])
            last_loss = float(ckpt["metadata"]["train_loss"])
            if start_step >= max_iters:
                raise ValueError(f"Resume step ({start_step}) >= requested max_iters ({max_iters}).")

        # Step 9: Atomically re-verify ALL hashes/expiry & consume one-shot receipt IMMEDIATELY
        # before the first optimizer update (O_CREAT | O_EXCL prevents replay/races).
        auth_info = verify_and_consume_experimental_authorization(
            auth_file_path=auth_file_path,
            config_path=resolved_cfg,
            train_manifest_path=train_manifest,
            val_manifest_path=val_manifest,
            tokenizer_path=tok_p,
            checkpoint_dir=ckpt_dir,
            requested_max_iters=max_iters,
            exact_params=details["exact_parameters"],
            consumed_auth_dir=consumed_dir,
            allowed_checkpoint_root=allowed_checkpoint_root,
            expected_purpose=purpose,
            resume_checkpoint_path=resolved_resume,
            consume=True,
        )
        if auth_info["authorization_record_sha256"] != auth_preflight["authorization_record_sha256"]:
            raise PermissionError("Authorization file changed between preflight validation and consumption.")

        history: List[Dict[str, Any]] = []
        last_lr = learning_rate
        optimizer_steps = 0

        def _save_ckpt(path: str, step_done: int, tr_l: float, v_l: float, cur_lr: float, ev_tok: int) -> Dict[str, Any]:
            meta = build_experimental_checkpoint_metadata(
                config=cfg,
                config_path=resolved_cfg,
                authorization_record_sha256=auth_info["authorization_record_sha256"],
                authorization_id=auth_info["authorization_id"],
                tokenizer=tokenizer,
                tokenizer_path=tok_p,
                exact_params=details["exact_parameters"],
                step=step_done,
                tokens_seen=tokens_seen,
                train_loss=tr_l,
                val_loss=v_l,
                best_val_loss=best_val_loss,
                eval_tokens_evaluated=ev_tok,
                last_lr=cur_lr,
                train_manifest_path=train_manifest,
                val_manifest_path=val_manifest,
            )
            payload = {
                "is_experimental": True,
                "production_eligible": False,
                "learning_stage": EXP_LEARNING_STAGE,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "rng_states": get_current_rng_state(),
                "batch_rng_state": batch_rng.getstate(),
                "model_args": meta["model_args"],
                "metadata": meta,
            }
            _atomic_torch_save(payload, path)
            return meta

        last_meta: Dict[str, Any] = {}
        for step in range(start_step, max_iters):
            lr = get_cosine_lr(step, warmup_iters, lr_decay_iters, learning_rate, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            last_lr = lr

            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum):
                idxs = [batch_rng.randrange(len(train_ds)) for _ in range(batch_size)]
                xb, yb, db = collate_pretrain_batch([train_ds[i] for i in idxs])
                xb, yb, db = xb.to(device), yb.to(device), db.to(device)
                with autocast_ctx:
                    _, loss = model(xb, targets=yb, doc_ids=db)
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at step {step + 1}: {loss!r}")
                if scaler is not None and use_amp:
                    scaler.scale(loss / grad_accum).backward()
                else:
                    (loss / grad_accum).backward()
                accum_loss += float(loss.item()) / grad_accum
                tokens_seen += int((yb >= 0).sum().item())

            if scaler is not None and use_amp:
                scaler.unscale_(optimizer)
            _verify_all_gradients_finite(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler is not None and use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer_steps += 1
            step_done = step + 1
            last_loss = accum_loss

            need_eval = (step_done % eval_interval == 0) or (step_done == max_iters)
            if need_eval:
                v_loss, v_ppl, ev_toks = evaluate_pretrain_loss(
                    model, val_ds, device=device, batch_size=batch_size, max_batches=eval_iters
                )
                last_val_loss = v_loss
                last_eval_tokens = ev_toks
                improved = v_loss < best_val_loss
                if improved:
                    best_val_loss = v_loss
                history.append({
                    "step": step_done,
                    "train_loss": round(last_loss, 6),
                    "val_loss": v_loss,
                    "val_perplexity": v_ppl,
                    "eval_tokens": ev_toks,
                    "lr": lr,
                    "improved_best": improved,
                })
                if improved:
                    _save_ckpt(best_path, step_done, last_loss, v_loss, lr, ev_toks)

            if (step_done % save_interval == 0) or (step_done == max_iters):
                # Ensure finite val_loss recorded in latest checkpoint metadata
                if not math.isfinite(last_val_loss):
                    last_val_loss, _, last_eval_tokens = evaluate_pretrain_loss(
                        model, val_ds, device=device, batch_size=batch_size, max_batches=eval_iters
                    )
                    if last_val_loss < best_val_loss:
                        best_val_loss = last_val_loss
                last_meta = _save_ckpt(latest_path, step_done, last_loss, last_val_loss, lr, last_eval_tokens)

        # Reload verification before returning
        reloaded = torch.load(latest_path, map_location="cpu", weights_only=True)
        ok_r, errs_r = verify_experimental_checkpoint_metadata(
            reloaded,
            expected_config=cfg,
            config_path=resolved_cfg,
            tokenizer=tokenizer,
            tokenizer_path=tok_p,
            train_manifest_path=train_manifest,
            val_manifest_path=val_manifest,
        )
        if not ok_r:
            raise RuntimeError(f"Saved experimental checkpoint failed reload verification: {'; '.join(errs_r)}")

        return {
            "status": "EXPERIMENTAL_RUN_COMPLETED",
            "is_experimental": True,
            "production_eligible": False,
            "learning_stage": EXP_LEARNING_STAGE,
            "latest_checkpoint_path": latest_path,
            "latest_checkpoint_sha256": compute_file_sha256(latest_path),
            "best_checkpoint_path": best_path if os.path.isfile(best_path) else None,
            "best_checkpoint_sha256": compute_file_sha256(best_path) if os.path.isfile(best_path) else None,
            "start_step": start_step,
            "step": max_iters,
            "optimizer_steps_executed": optimizer_steps,
            "tokens_seen": tokens_seen,
            "final_train_loss": round(last_loss, 6),
            "final_val_loss": round(last_val_loss, 6),
            "best_val_loss": round(best_val_loss, 6),
            "eval_history": history,
            "metadata_sha256": last_meta.get("metadata_sha256"),
            "authorization_id": auth_info["authorization_id"],
        }
    finally:
        train_ds.close()
        val_ds.close()


@torch.no_grad()
def generate_experimental_sample(
    *,
    checkpoint_path: str,
    tokenizer_path: str,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Loads a verified experimental checkpoint and generates text solely from its own weights."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Experimental checkpoint not found: '{checkpoint_path}'.")
    tokenizer = SovereignTokenizer.load(tokenizer_path)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    ok, errs = verify_experimental_checkpoint_metadata(ckpt, tokenizer=tokenizer)
    if not ok:
        raise ValueError(f"Refusing experimental generation from invalid checkpoint: {'; '.join(errs)}")

    m_args = ckpt["metadata"]["model_args"]
    model = GPT(GPTConfig(
        block_size=int(m_args["block_size"]),
        vocab_size=int(m_args["vocab_size"]),
        n_layer=int(m_args["n_layer"]),
        n_head=int(m_args["n_head"]),
        n_embd=int(m_args["n_embd"]),
        dropout=0.0,
        bias=bool(m_args.get("bias", False)),
    )).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    set_seed(seed)
    ids = tokenizer.encode_text(prompt)
    if not ids:
        ids = [int(tokenizer.special_to_id.get("<|endoftext|>", 0))]
    x = torch.tensor([ids[-int(m_args["block_size"]):]], dtype=torch.long, device=device)

    gen = model.generate(
        x,
        max_new_tokens=max(1, min(256, int(max_new_tokens))),
        temperature=float(temperature),
        top_k=int(top_k) if top_k else None,
    )
    out_ids = gen[0].tolist()
    return {
        "is_experimental": True,
        "production_eligible": False,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": compute_file_sha256(checkpoint_path),
        "step": ckpt["metadata"]["step"],
        "prompt": prompt,
        "generated_text": tokenizer.decode_tokens(out_ids[len(ids[-int(m_args["block_size"]):]):]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Moon AI Experimental First Model v0 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Read-only experimental config validation.")
    p_val.add_argument("--config", default=DEFAULT_EXP_CONFIG_PATH)

    p_prb = sub.add_parser("probe", help="Run 5-step real-data timing/VRAM probe (requires auth file).")
    p_prb.add_argument("--config", default=DEFAULT_EXP_CONFIG_PATH)
    p_prb.add_argument("--auth-file", required=True)
    p_prb.add_argument("--device", default="cpu")

    p_tr = sub.add_parser("train", help="Run authorized one-shot experimental training.")
    p_tr.add_argument("--config", default=DEFAULT_EXP_CONFIG_PATH)
    p_tr.add_argument("--auth-file", required=True)
    p_tr.add_argument("--device", default="cpu")
    p_tr.add_argument("--resume-from", default=None)

    p_gen = sub.add_parser("generate", help="Generate text from a saved experimental checkpoint.")
    p_gen.add_argument("--checkpoint", required=True)
    p_gen.add_argument("--tokenizer", required=True)
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--max-new-tokens", type=int, default=64)
    p_gen.add_argument("--device", default="cpu")

    args = parser.parse_args()
    if args.cmd == "validate":
        cfg = load_pretrain_config(resolve_repo_path(args.config))
        ok, errs, details = validate_experimental_config(cfg)
        print(json.dumps({"valid": ok, "errors": errs, **details}, indent=2))
        return 0 if ok else 2
    if args.cmd == "probe":
        print(json.dumps(run_experimental_timing_probe(config_path=args.config, auth_file_path=args.auth_file, device=args.device), indent=2))
        return 0
    if args.cmd == "train":
        print(json.dumps(train_experimental_first_model(config_path=args.config, auth_file_path=args.auth_file, device=args.device, resume_from=args.resume_from), indent=2))
        return 0
    if args.cmd == "generate":
        print(json.dumps(generate_experimental_sample(checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer, prompt=args.prompt, max_new_tokens=args.max_new_tokens, device=args.device), indent=2, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
