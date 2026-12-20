#!/usr/bin/env python3
"""
scripts/build_pretrain_shards.py
Standalone CLI wrapper for building memory-mapped uint32 pretraining binary shards.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.chat.tokenizer import SovereignTokenizer
from training.pretrain.config_validator import resolve_repo_path, validate_tokenizer_manifest_binding
from training.pretrain.dataset import DEFAULT_MAX_TOKENS_PER_SHARD, build_pretrain_shards


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build compact uint32 memmap shards from an approved Stage A manifest.")
    parser.add_argument("--manifest", required=True, help="Path to approved pretrain_<split>.jsonl manifest.")
    parser.add_argument("--tokenizer", required=True, help="Path to train-only SovereignTokenizer JSON file.")
    parser.add_argument("--shard-dir", required=True, help="Output directory for binary shards and shard_manifest.json.")
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--max-tokens-per-shard", type=int, default=DEFAULT_MAX_TOKENS_PER_SHARD)
    parser.add_argument("--min-chars", type=int, default=50)
    parser.add_argument("--base-dir", default=PROJECT_ROOT)
    parser.add_argument("--require-snapshot", action="store_true")
    parser.add_argument("--skip-tokenizer-binding", action="store_true", help="Only for isolated unit fixtures.")
    args = parser.parse_args(argv)

    manifest_path = resolve_repo_path(args.manifest)
    tokenizer_path = resolve_repo_path(args.tokenizer)
    shard_dir = resolve_repo_path(args.shard_dir)
    base_dir = resolve_repo_path(args.base_dir)

    if not os.path.isfile(tokenizer_path):
        print(json.dumps({"error": f"Tokenizer not found: {tokenizer_path}"}), file=sys.stderr)
        return 2
    tok = SovereignTokenizer.load(tokenizer_path)

    if args.split == "train" and not args.skip_tokenizer_binding:
        bind_errs = validate_tokenizer_manifest_binding(tok, train_manifest_path=manifest_path, require_binding=True)
        if bind_errs:
            print(json.dumps({"error": "; ".join(bind_errs)}), file=sys.stderr)
            return 2

    try:
        meta = build_pretrain_shards(
            manifest_path=manifest_path,
            tokenizer=tok,
            shard_dir=shard_dir,
            block_size=args.block_size,
            expected_split=args.split,
            max_tokens_per_shard=args.max_tokens_per_shard,
            min_chars=args.min_chars,
            base_dir=base_dir,
            require_snapshot=args.require_snapshot,
        )
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2

    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
