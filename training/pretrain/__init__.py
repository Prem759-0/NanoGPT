"""
training/pretrain
Stage A Sovereign Scratch-Only Causal Language Model Pretraining Package.
Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from training.pretrain.config_validator import (
    estimate_pretrain_compute_and_vram,
    load_pretrain_config,
    validate_pretrain_config,
)
from training.pretrain.dataset import SovereignPretrainDataset, collate_pretrain_batch
from training.pretrain.trainer import (
    run_pretrain_dry_run,
    run_pretrain_smoke_test,
    train_sovereign_pretrain,
)

__all__ = [
    "load_pretrain_config",
    "validate_pretrain_config",
    "estimate_pretrain_compute_and_vram",
    "SovereignPretrainDataset",
    "collate_pretrain_batch",
    "run_pretrain_dry_run",
    "run_pretrain_smoke_test",
    "train_sovereign_pretrain",
]
