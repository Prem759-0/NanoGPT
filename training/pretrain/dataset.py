"""
training/pretrain/dataset.py
Memory-Bounded Binary Sharded & Memory-Mapped Stage A Pretraining Dataset.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Key Guarantees:
1. Streaming preprocessing pass encodes approved documents without accumulating
   all tokenized documents or windows inside Python lists.
2. Stores contiguous token IDs and per-token document IDs in compact `uint32` binary shards
   accessed lazily via `numpy.memmap`.
3. Separates sidecar shard metadata (`shard_manifest.json` + streaming `doc_offsets.jsonl`)
   tracking manifest SHA-256, tokenizer config hash, split, source IDs, and shard SHA-256s.
4. Enforces strict causal next-token targets (`-1` on pad & inter-document `<|endoftext|>`),
   document-boundary attention isolation (`doc_ids`), and zero NaN pad rows.
5. Never mixes `test` or `val` manifests into training shards.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import shutil
import tempfile
from array import array
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.chat.tokenizer import SovereignTokenizer
from datasets.pretrain.pipeline import atomic_replace_file, iter_pretrain_manifest
from datasets.pretrain.schema import build_document_license_metadata
from training.common.checkpoint import compute_file_sha256

SHARD_SCHEMA_VERSION = "moon_pretrain_mmap_shards_v1"
DEFAULT_MAX_TOKENS_PER_SHARD = 50_000_000


def _atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp_{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        atomic_replace_file(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def build_doc_offset_record(
    *,
    local_doc_idx: int,
    rec: Dict[str, Any],
    shard_index: int,
    shard_token_start: int,
    token_count: int,
) -> Dict[str, Any]:
    """Builds a self-contained `doc_offsets.jsonl` record including license/attribution metadata."""
    return {
        "local_doc_idx": local_doc_idx,
        "doc_id": rec.get("doc_id"),
        "source_id": rec.get("source_id"),
        "document_group_id": rec.get("document_group_id"),
        "shard_index": shard_index,
        "shard_token_start": shard_token_start,
        "token_count": token_count,
        "license_metadata": build_document_license_metadata(rec),
    }


def build_pretrain_shards(
    *,
    manifest_path: str,
    tokenizer: SovereignTokenizer,
    shard_dir: str,
    block_size: int = 1024,
    expected_split: Optional[str] = None,
    max_tokens_per_shard: int = DEFAULT_MAX_TOKENS_PER_SHARD,
    min_chars: int = 50,
    base_dir: Optional[str] = None,
    require_snapshot: bool = False,
) -> Dict[str, Any]:
    """
    Streams an approved pretraining manifest into compact `uint32` binary shards + sidecar metadata.
    Never materializes all tokenized documents in Python objects.
    """
    if max_tokens_per_shard < max(2, block_size + 1):
        raise ValueError("max_tokens_per_shard must be >= block_size + 1.")
    if not manifest_path or not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Pretraining manifest not found: '{manifest_path}'")

    eos_id = int(tokenizer.special_to_id.get("<|endoftext|>", 0))
    pad_id = int(tokenizer.special_to_id.get("<|pad|>", 1))
    manifest_sha = compute_file_sha256(manifest_path)
    tok_hash = tokenizer.config_hash()

    os.makedirs(shard_dir, exist_ok=True)
    doc_index_path = os.path.join(shard_dir, "doc_offsets.jsonl")
    manifest_meta_path = os.path.join(shard_dir, "shard_manifest.json")

    shards_meta: List[Dict[str, Any]] = []
    shard_idx = 0
    tok_buf = array("I")
    doc_buf = array("I")
    shard_token_count = 0
    shard_valid_targets = 0
    cur_tok_fh = None
    cur_doc_fh = None
    cur_tok_sha = hashlib.sha256()
    cur_doc_sha = hashlib.sha256()
    cur_tok_name = ""
    cur_doc_name = ""

    def _open_new_shard() -> None:
        nonlocal shard_token_count, shard_valid_targets, cur_tok_fh, cur_doc_fh
        nonlocal cur_tok_sha, cur_doc_sha, cur_tok_name, cur_doc_name
        cur_tok_name = f"shard_{shard_idx:05d}_tokens.bin"
        cur_doc_name = f"shard_{shard_idx:05d}_docs.bin"
        cur_tok_fh = open(os.path.join(shard_dir, cur_tok_name), "wb")
        cur_doc_fh = open(os.path.join(shard_dir, cur_doc_name), "wb")
        cur_tok_sha = hashlib.sha256()
        cur_doc_sha = hashlib.sha256()
        shard_token_count = 0
        shard_valid_targets = 0

    def _flush_arrays() -> None:
        nonlocal shard_token_count
        if not tok_buf:
            return
        tb = tok_buf.tobytes()
        db = doc_buf.tobytes()
        cur_tok_fh.write(tb)
        cur_doc_fh.write(db)
        cur_tok_sha.update(tb)
        cur_doc_sha.update(db)
        shard_token_count += len(tok_buf)
        del tok_buf[:]
        del doc_buf[:]

    def _close_shard() -> None:
        nonlocal shard_idx
        if cur_tok_fh is None:
            return
        _flush_arrays()
        cur_tok_fh.flush()
        os.fsync(cur_tok_fh.fileno())
        cur_tok_fh.close()
        cur_doc_fh.flush()
        os.fsync(cur_doc_fh.fileno())
        cur_doc_fh.close()
        win_cnt = ((shard_token_count - 2) // block_size + 1) if shard_token_count >= 2 else 0
        shards_meta.append(
            {
                "shard_index": shard_idx,
                "tokens_file": cur_tok_name,
                "docs_file": cur_doc_name,
                "token_count": shard_token_count,
                "window_count": win_cnt,
                "supervised_targets": shard_valid_targets,
                "tokens_sha256": cur_tok_sha.hexdigest().lower(),
                "docs_sha256": cur_doc_sha.hexdigest().lower(),
            }
        )
        shard_idx += 1

    total_docs = 0
    total_raw_tokens = 0
    total_supervised_targets = 0

    _open_new_shard()
    try:
        with open(doc_index_path, "w", encoding="utf-8", newline="\n") as doc_idx_fh:
            for local_doc_idx, rec in enumerate(
                iter_pretrain_manifest(
                    manifest_path,
                    verify_approved=True,
                    expected_split=expected_split,
                    min_chars=min_chars,
                    base_dir=base_dir,
                    require_snapshot=require_snapshot,
                )
            ):
                toks = tokenizer.encode_text(rec.get("text", "")) + [eos_id]
                total_docs += 1
                doc_len = len(toks)
                total_raw_tokens += doc_len
                # Record sidecar document offset cleanly directly on disk (O(1) RAM)
                doc_idx_fh.write(
                    json.dumps(
                        build_doc_offset_record(
                            local_doc_idx=local_doc_idx,
                            rec=rec,
                            shard_index=shard_idx,
                            shard_token_start=shard_token_count + len(tok_buf),
                            token_count=doc_len,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                pos = 0
                prev_tok_in_doc: Optional[int] = None
                while pos < doc_len:
                    # Flush incrementally if current shard reaches capacity
                    cur_len = shard_token_count + len(tok_buf)
                    if cur_len >= max_tokens_per_shard:
                        _flush_arrays()
                        _close_shard()
                        _open_new_shard()
                        # Carry over previous token within same document cleanly across shard edge
                        if prev_tok_in_doc is not None:
                            tok_buf.append(prev_tok_in_doc)
                            doc_buf.append(local_doc_idx)

                    remaining_cap = max_tokens_per_shard - (shard_token_count + len(tok_buf))
                    take = min(remaining_cap, doc_len - pos)
                    for k in range(take):
                        t_val = int(toks[pos + k])
                        tok_buf.append(t_val)
                        doc_buf.append(local_doc_idx)
                        if pos + k > 0:
                            shard_valid_targets += 1
                            total_supervised_targets += 1
                        prev_tok_in_doc = t_val
                    pos += take
                    if len(tok_buf) >= 16384:
                        _flush_arrays()

        _close_shard()
    except Exception:
        for fh in (cur_tok_fh, cur_doc_fh):
            if fh is not None and not fh.closed:
                fh.close()
        raise

    # Prune trailing empty shard if 0 tokens read
    if len(shards_meta) == 1 and shards_meta[0]["token_count"] == 0:
        for fn in (shards_meta[0]["tokens_file"], shards_meta[0]["docs_file"]):
            fp = os.path.join(shard_dir, fn)
            if os.path.isfile(fp):
                os.remove(fp)
        shards_meta = []

    total_windows = sum(s["window_count"] for s in shards_meta)
    metadata = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "ownership_policy": "STRICT_SOVEREIGN_RANDOM_INIT_ONLY",
        "split": expected_split or "unspecified",
        "manifest_path": os.path.basename(manifest_path),
        "manifest_sha256": manifest_sha,
        "tokenizer_vocab_size": int(tokenizer.vocab_size),
        "tokenizer_config_hash": tok_hash,
        "block_size": int(block_size),
        "dtype": "uint32",
        "eos_id": eos_id,
        "pad_id": pad_id,
        "documents_count": total_docs,
        "raw_tokens_count": total_raw_tokens,
        "windows_count": total_windows,
        "supervised_tokens_count": total_supervised_targets,
        "shard_count": len(shards_meta),
        "shards": shards_meta,
    }
    _atomic_write_json(manifest_meta_path, metadata)
    return metadata


class SovereignPretrainDataset(Dataset):
    """
    Lazy, memory-mapped Stage A pretraining dataset reading windows on demand
    from compact `uint32` binary shards without holding full token arrays in Python lists.
    """

    def __init__(
        self,
        manifest_path: Optional[str] = None,
        tokenizer: Optional[SovereignTokenizer] = None,
        block_size: int = 1024,
        expected_split: Optional[str] = None,
        pack_sequences: bool = True,
        min_chars: int = 50,
        shard_dir: Optional[str] = None,
        max_tokens_per_shard: int = DEFAULT_MAX_TOKENS_PER_SHARD,
        rebuild_shards: bool = False,
        base_dir: Optional[str] = None,
        require_snapshot: bool = False,
    ):
        self.manifest_path = manifest_path or ""
        self.tokenizer = tokenizer
        self.block_size = int(block_size)
        self.expected_split = expected_split
        self.pack_sequences = bool(pack_sequences)
        self._owns_temp_shard_dir = False

        if shard_dir is None:
            self._owns_temp_shard_dir = True
            self.shard_dir = tempfile.mkdtemp(prefix="moon_pt_shards_")
            rebuild_shards = True
        else:
            self.shard_dir = shard_dir

        meta_file = os.path.join(self.shard_dir, "shard_manifest.json")
        if rebuild_shards or not os.path.isfile(meta_file):
            if tokenizer is None:
                raise ValueError("tokenizer is required to build pretraining shards.")
            if self.manifest_path and os.path.isfile(self.manifest_path):
                self.shard_metadata = build_pretrain_shards(
                    manifest_path=self.manifest_path,
                    tokenizer=tokenizer,
                    shard_dir=self.shard_dir,
                    block_size=self.block_size,
                    expected_split=expected_split,
                    max_tokens_per_shard=max_tokens_per_shard,
                    min_chars=min_chars,
                    base_dir=base_dir,
                    require_snapshot=require_snapshot,
                )
            else:
                self.shard_metadata = {
                    "schema_version": SHARD_SCHEMA_VERSION,
                    "split": expected_split or "unspecified",
                    "manifest_sha256": None,
                    "tokenizer_vocab_size": int(tokenizer.vocab_size),
                    "tokenizer_config_hash": tokenizer.config_hash(),
                    "block_size": self.block_size,
                    "eos_id": int(tokenizer.special_to_id.get("<|endoftext|>", 0)),
                    "pad_id": int(tokenizer.special_to_id.get("<|pad|>", 1)),
                    "documents_count": 0,
                    "raw_tokens_count": 0,
                    "windows_count": 0,
                    "supervised_tokens_count": 0,
                    "shard_count": 0,
                    "shards": [],
                }
        else:
            with open(meta_file, "r", encoding="utf-8") as mf:
                self.shard_metadata = json.load(mf)
            self._verify_shard_metadata_contract()

        self.eos_id = int(self.shard_metadata.get("eos_id", 0))
        self.pad_id = int(self.shard_metadata.get("pad_id", 1))
        self.documents_count = int(self.shard_metadata.get("documents_count", 0))
        self.raw_tokens_count = int(self.shard_metadata.get("raw_tokens_count", 0))
        self.supervised_tokens_count = int(self.shard_metadata.get("supervised_tokens_count", 0))
        self.total_windows = int(self.shard_metadata.get("windows_count", 0))

        self._shard_tokens: List[np.memmap] = []
        self._shard_docs: List[np.memmap] = []
        self._shard_window_ends: List[int] = []
        self._shard_token_counts: List[int] = []
        self._open_memmaps()

    def _verify_shard_metadata_contract(self) -> None:
        meta = self.shard_metadata
        if meta.get("schema_version") != SHARD_SCHEMA_VERSION:
            raise ValueError(f"Unsupported shard schema_version: {meta.get('schema_version')!r}")
        if int(meta.get("block_size", -1)) != self.block_size:
            raise ValueError(
                f"Shard block_size ({meta.get('block_size')}) != requested block_size ({self.block_size})."
            )
        if self.expected_split and meta.get("split") != self.expected_split:
            raise ValueError(
                f"Shard split mismatch: shards built for {meta.get('split')!r}, requested {self.expected_split!r}."
            )
        if self.tokenizer is not None:
            if meta.get("tokenizer_config_hash") != self.tokenizer.config_hash():
                raise ValueError("Shard tokenizer_config_hash mismatch against active tokenizer.")
        if self.manifest_path and os.path.isfile(self.manifest_path):
            actual_sha = compute_file_sha256(self.manifest_path)
            if meta.get("manifest_sha256") != actual_sha:
                raise ValueError("Shard manifest_sha256 mismatch against manifest on disk.")

    def _open_memmaps(self) -> None:
        running = 0
        for s_info in self.shard_metadata.get("shards", []):
            tok_p = os.path.join(self.shard_dir, s_info["tokens_file"])
            doc_p = os.path.join(self.shard_dir, s_info["docs_file"])
            if compute_file_sha256(tok_p) != s_info["tokens_sha256"]:
                raise ValueError(f"Shard token file SHA-256 mismatch: {tok_p}")
            if compute_file_sha256(doc_p) != s_info["docs_sha256"]:
                raise ValueError(f"Shard docs file SHA-256 mismatch: {doc_p}")
            n_tok = int(s_info["token_count"])
            w_cnt = int(s_info["window_count"])
            if w_cnt == 0 or n_tok < 2:
                continue
            self._shard_tokens.append(np.memmap(tok_p, dtype=np.uint32, mode="r", shape=(n_tok,)))
            self._shard_docs.append(np.memmap(doc_p, dtype=np.uint32, mode="r", shape=(n_tok,)))
            self._shard_token_counts.append(n_tok)
            running += w_cnt
            self._shard_window_ends.append(running)

    def close(self) -> None:
        """Releases memory-mapped file handles cleanly (safe on Windows & temp cleanup)."""
        for mm in self._shard_tokens + self._shard_docs:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
        self._shard_tokens.clear()
        self._shard_docs.clear()
        if self._owns_temp_shard_dir and os.path.isdir(self.shard_dir):
            shutil.rmtree(self.shard_dir, ignore_errors=True)

    def __enter__(self) -> "SovereignPretrainDataset":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __len__(self) -> int:
        return self.total_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self.total_windows
        if idx < 0 or idx >= self.total_windows:
            raise IndexError(f"Window index {idx} out of bounds [0, {self.total_windows})")

        shard_pos = bisect.bisect_right(self._shard_window_ends, idx)
        prev_end = 0 if shard_pos == 0 else self._shard_window_ends[shard_pos - 1]
        local_w = idx - prev_end
        start = local_w * self.block_size
        n_tok = self._shard_token_counts[shard_pos]
        end = min(n_tok, start + self.block_size + 1)

        tok_slice = np.asarray(self._shard_tokens[shard_pos][start:end], dtype=np.int64)
        doc_slice = np.asarray(self._shard_docs[shard_pos][start:end], dtype=np.int64)

        valid_len = min(len(tok_slice) - 1, self.block_size)
        x = np.full((self.block_size,), self.pad_id, dtype=np.int64)
        y = np.full((self.block_size,), -1, dtype=np.int64)
        d = np.full((self.block_size,), -1, dtype=np.int64)

        x[:valid_len] = tok_slice[:valid_len]
        d[:valid_len] = doc_slice[:valid_len]
        same_doc = (doc_slice[1 : valid_len + 1] == doc_slice[:valid_len])
        targets_raw = tok_slice[1 : valid_len + 1]
        y[:valid_len] = np.where(same_doc, targets_raw, -1)

        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(d),
        )

    def stats(self) -> Dict[str, Any]:
        total_slots = max(1, self.total_windows * self.block_size)
        return {
            "manifest_path": self.manifest_path,
            "shard_dir": self.shard_dir,
            "storage_mode": "mmap_uint32_binary_shards",
            "shard_count": len(self._shard_tokens),
            "documents_count": self.documents_count,
            "raw_tokens_count": self.raw_tokens_count,
            "windows_count": self.total_windows,
            "supervised_tokens_count": self.supervised_tokens_count,
            "packing_efficiency_pct": round((self.supervised_tokens_count / total_slots) * 100.0, 2)
            if self.total_windows
            else 0.0,
        }


def collate_pretrain_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    ds = torch.stack([b[2] for b in batch], dim=0)
    return xs, ys, ds
