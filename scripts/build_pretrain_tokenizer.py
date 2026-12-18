#!/usr/bin/env python3
"""
scripts/build_pretrain_tokenizer.py
Fail-Closed Stage A Sovereign Pretraining Tokenizer Builder.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Requirements Enforced:
1. Reads ONLY `pretrain_train.jsonl` via `iter_pretrain_manifest(..., verify_approved=True, expected_split="train")`.
2. Never accesses validation or test manifests during vocabulary/merge fitting.
3. Re-verifies hashes, source provenance, license evidence, approval status, and split assignments per doc.
4. Fits SovereignTokenizer cleanly using streaming UTF-8 BPE from approved training text ONLY.
5. Never pads vocabulary with invented merges or claims requested vocab was met when corpus saturates early.
6. Enforces exact tokenizer/model vocabulary symmetry and manifest SHA-256 binding.
7. Performs atomic save -> reload verification -> atomic `os.replace`.
8. Fails closed when manifest is missing, empty, or insufficient.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.chat.tokenizer import SovereignTokenizer
from datasets.pretrain.pipeline import atomic_replace_file, iter_pretrain_manifest
from training.common.checkpoint import compute_file_sha256
from training.pretrain.config_validator import (
    DEFAULT_PRETRAIN_CONFIG_PATH,
    load_pretrain_config,
    resolve_repo_path,
)


class PretrainTokenizerBuildError(RuntimeError):
    """Raised fail-closed when Stage A tokenizer construction or symmetry verification fails."""


def build_pretrain_tokenizer(
    *,
    train_manifest_path: Optional[str] = None,
    tokenizer_out_path: Optional[str] = None,
    config_path: str = DEFAULT_PRETRAIN_CONFIG_PATH,
    target_vocab_size: Optional[int] = None,
    min_frequency: int = 2,
    min_corpus_bytes: int = 1024,
    strict_vocab_symmetry: bool = True,
    pretokenize: bool = True,
    base_dir: Optional[str] = None,
    require_snapshot: bool = False,
) -> Dict[str, Any]:
    """
    Builds and atomically verifies the Stage A SovereignTokenizer strictly from
    approved `train` documents in `pretrain_train.jsonl`.
    """
    cfg = load_pretrain_config(config_path) if os.path.isfile(config_path) else {}
    tok_cfg = cfg.get("tokenizer", {})
    m_cfg = cfg.get("model", {})
    paths_cfg = cfg.get("paths", {})

    resolved_train = resolve_repo_path(
        train_manifest_path or paths_cfg.get("train_manifest", "datasets/pretrain/manifests/pretrain_train.jsonl")
    )
    resolved_out = resolve_repo_path(
        tokenizer_out_path or tok_cfg.get("tokenizer_path", "models/pretrain/tokenizer.json")
    )
    requested_vocab = int(target_vocab_size or tok_cfg.get("vocab_size") or m_cfg.get("vocab_size") or 8192)
    model_vocab = int(m_cfg.get("vocab_size", requested_vocab)) if m_cfg else requested_vocab

    if strict_vocab_symmetry and requested_vocab != model_vocab:
        raise PretrainTokenizerBuildError(
            f"Config asymmetry: requested_vocab_size ({requested_vocab}) != model.vocab_size ({model_vocab}). "
            "Reconcile model config and tokenizer vocab_size explicitly."
        )

    if not os.path.isfile(resolved_train):
        raise PretrainTokenizerBuildError(
            f"Stage A training manifest missing: '{resolved_train}'. Cannot build Stage A tokenizer without approved train data."
        )

    train_manifest_sha = compute_file_sha256(resolved_train)
    doc_ids: List[str] = []
    doc_count = 0
    total_utf8_bytes = 0
    try:
        in_repo = os.path.commonpath([PROJECT_ROOT, resolved_train]) == PROJECT_ROOT
    except ValueError:
        in_repo = False
    effective_base = base_dir or (PROJECT_ROOT if in_repo else os.path.dirname(os.path.dirname(resolved_train)))

    def _stream_verified_train_texts() -> Iterator[str]:
        nonlocal doc_count, total_utf8_bytes
        for rec in iter_pretrain_manifest(
            resolved_train,
            verify_approved=True,
            expected_split="train",
            base_dir=effective_base,
            require_snapshot=require_snapshot,
        ):
            txt = rec.get("text", "")
            doc_count += 1
            doc_ids.append(str(rec["doc_id"]))
            total_utf8_bytes += len(txt.encode("utf-8"))
            yield txt

    tokenizer = SovereignTokenizer()
    train_stats = tokenizer.train_from_iterator(
        _stream_verified_train_texts(),
        target_vocab_size=requested_vocab,
        min_frequency=min_frequency,
        pretokenize=pretokenize,
        trained_on_split="train",
    )

    if doc_count == 0:
        raise PretrainTokenizerBuildError(
            f"Stage A manifest '{resolved_train}' contains 0 approved 'train' documents. Build halted fail-closed."
        )

    if total_utf8_bytes < min_corpus_bytes:
        raise PretrainTokenizerBuildError(
            f"Insufficient approved train text ({total_utf8_bytes} bytes < required {min_corpus_bytes} bytes). "
            "Acquire and manually approve more training documents before building Stage A tokenizer."
        )

    vocab_matched = (tokenizer.vocab_size == requested_vocab)
    if strict_vocab_symmetry and not vocab_matched:
        raise PretrainTokenizerBuildError(
            f"Vocabulary target not met: requested={requested_vocab}, achieved={tokenizer.vocab_size}. "
            "SovereignTokenizer refuses to pad fake merges. Either ingest sufficient approved training text or "
            "reconcile model.vocab_size & tokenizer.vocab_size explicitly."
        )

    sorted_doc_ids = sorted(doc_ids)
    doc_ids_sha = hashlib.sha256("\n".join(sorted_doc_ids).encode("utf-8")).hexdigest()
    build_ts = datetime.now(timezone.utc).isoformat()

    tokenizer.training_metadata.update(
        {
            "schema_version": "moon_pretrain_tokenizer_v1",
            "trained_on_split": "train",
            "train_manifest_path": os.path.basename(resolved_train),
            "train_manifest_sha256": train_manifest_sha,
            "document_count": doc_count,
            "doc_ids": sorted_doc_ids if len(sorted_doc_ids) <= 10000 else sorted_doc_ids[:100],
            "doc_ids_sha256": doc_ids_sha,
            "total_utf8_bytes": total_utf8_bytes,
            "requested_vocab_size": requested_vocab,
            "achieved_vocab_size": tokenizer.vocab_size,
            "vocab_match_requested": vocab_matched,
            "tokenizer_config_hash": tokenizer.config_hash(),
            "build_timestamp_utc": build_ts,
            "val_test_excluded": True,
        }
    )

    # Atomic write -> reload validation -> atomic replace
    out_dir = os.path.dirname(os.path.abspath(resolved_out))
    os.makedirs(out_dir, exist_ok=True)
    tmp_tok_path = os.path.join(out_dir, f".tmp_{os.getpid()}_{os.path.basename(resolved_out)}")
    try:
        tokenizer.save(tmp_tok_path)
        reloaded = SovereignTokenizer.load(tmp_tok_path)
        if reloaded.vocab_size != tokenizer.vocab_size or reloaded.config_hash() != tokenizer.config_hash():
            raise PretrainTokenizerBuildError("Atomic save verification failed: reloaded tokenizer hash mismatch.")
        for probe in ("Hello World!", "def f(x): return x + 1", "सॉवरेन प्रीट्रेनिंग"):
            if reloaded.decode_tokens(reloaded.encode_text(probe)) != probe:
                raise PretrainTokenizerBuildError("Atomic save verification failed: UTF-8 round-trip mismatch.")
        atomic_replace_file(tmp_tok_path, resolved_out)
    finally:
        if os.path.exists(tmp_tok_path):
            try:
                os.remove(tmp_tok_path)
            except OSError:
                pass

    return {
        "status": "BUILT",
        "tokenizer_path": resolved_out,
        "trained_split": "train",
        "train_manifest_sha256": train_manifest_sha,
        "document_count": doc_count,
        "doc_ids_sha256": doc_ids_sha,
        "total_utf8_bytes": total_utf8_bytes,
        "requested_vocab_size": requested_vocab,
        "achieved_vocab_size": tokenizer.vocab_size,
        "vocab_match_requested": vocab_matched,
        "tokenizer_config_hash": tokenizer.config_hash(),
        "build_timestamp_utc": build_ts,
        "train_stats": train_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Moon AI Stage A Pretraining Tokenizer Builder (Train-Only)")
    parser.add_argument("--config", type=str, default=DEFAULT_PRETRAIN_CONFIG_PATH)
    parser.add_argument("--train-manifest", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--min-corpus-bytes", type=int, default=1024)
    parser.add_argument("--allow-under-target", action="store_true", help="Allow building below requested vocab for small tests")
    args = parser.parse_args()

    try:
        res = build_pretrain_tokenizer(
            train_manifest_path=args.train_manifest,
            tokenizer_out_path=args.out,
            config_path=args.config,
            target_vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            min_corpus_bytes=args.min_corpus_bytes,
            strict_vocab_symmetry=not args.allow_under_target,
        )
        print(json.dumps(res, indent=2))
        return 0
    except PretrainTokenizerBuildError as exc:
        print(json.dumps({"status": "FAILED", "error": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
