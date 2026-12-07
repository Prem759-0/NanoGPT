"""
training/pretrain/dataset.py
Stage A Causal Raw-Text Pretraining Dataset with Streaming Intake, Safe Sequence Packing,
Explicit Padding Masking, and Strict Document-Boundary Attention Isolation.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from datasets.chat.tokenizer import SovereignTokenizer
from datasets.pretrain.pipeline import iter_pretrain_manifest


class SovereignPretrainDataset(Dataset):
    """
    Tokenizes verified, human-approved raw-text pretraining documents and builds fixed-width
    causal next-token windows `(x, y, doc_ids)`:
      - `x`: input token IDs `[T]`
      - `y`: target next-token IDs `[T]` (`-1` on pad targets and non-next doc boundaries)
      - `doc_ids`: per-token local document index `[T]` (`>= 0`, or `-1` on pad positions) so
        GPT self-attention isolates packed documents completely without cross-document leakage.
    """

    def __init__(
        self,
        manifest_path: str,
        tokenizer: SovereignTokenizer,
        block_size: int = 1024,
        expected_split: Optional[str] = None,
        pack_sequences: bool = True,
        min_chars: int = 50,
    ):
        self.manifest_path = manifest_path
        self.tokenizer = tokenizer
        self.block_size = int(block_size)
        self.expected_split = expected_split
        self.pack_sequences = bool(pack_sequences)

        self.eos_id = tokenizer.special_to_id.get("<|endoftext|>", 0)
        self.pad_id = tokenizer.special_to_id.get("<|pad|>", 1)

        self.documents_count = 0
        self.doc_ids_seen: List[str] = []
        self.raw_tokens_count = 0
        self.supervised_tokens_count = 0

        self.samples: List[Tuple[List[int], List[int], List[int]]] = []
        self._build_windows(min_chars=min_chars)

    def _finalize_window(
        self,
        tok_buf: List[int],
        doc_buf: List[int],
    ) -> None:
        """Converts a variable-length token + doc_id buffer (length <= block_size+1) into padded (x, y, doc_ids)."""
        if len(tok_buf) < 2:
            return
        max_len = min(len(tok_buf) - 1, self.block_size)
        x = tok_buf[:max_len]
        y: List[int] = []
        d = doc_buf[:max_len]

        for i in range(max_len):
            next_doc = doc_buf[i + 1]
            # Never predict the first token of an unrelated packed document from the previous doc's <|endoftext|>
            if d[i] < 0 or next_doc != d[i]:
                y.append(-1)
            else:
                y.append(tok_buf[i + 1])
                self.supervised_tokens_count += 1

        pad_len = self.block_size - max_len
        if pad_len > 0:
            x.extend([self.pad_id] * pad_len)
            y.extend([-1] * pad_len)
            d.extend([-1] * pad_len)

        self.samples.append((x, y, d))

    def _build_windows(self, min_chars: int) -> None:
        if not self.manifest_path or not os.path.isfile(self.manifest_path):
            return

        pack_toks: List[int] = []
        pack_docs: List[int] = []

        for local_doc_idx, rec in enumerate(
            iter_pretrain_manifest(
                self.manifest_path,
                verify_approved=True,
                expected_split=self.expected_split,
                min_chars=min_chars,
            )
        ):
            text = rec.get("text", "")
            toks = self.tokenizer.encode_text(text) + [self.eos_id]
            self.documents_count += 1
            self.doc_ids_seen.append(str(rec.get("doc_id")))
            self.raw_tokens_count += len(toks)

            if self.pack_sequences:
                pos = 0
                while pos < len(toks):
                    space = (self.block_size + 1) - len(pack_toks)
                    take = min(space, len(toks) - pos)
                    pack_toks.extend(toks[pos : pos + take])
                    pack_docs.extend([local_doc_idx] * take)
                    pos += take
                    if len(pack_toks) == self.block_size + 1:
                        self._finalize_window(pack_toks, pack_docs)
                        # Carry over last token ONLY if still mid-document so no token target is dropped
                        if pos < len(toks):
                            pack_toks = [pack_toks[-1]]
                            pack_docs = [pack_docs[-1]]
                        else:
                            pack_toks = []
                            pack_docs = []
            else:
                for start in range(0, len(toks), self.block_size):
                    chunk = toks[start : start + self.block_size + 1]
                    if len(chunk) < 2:
                        break
                    chunk_docs = [local_doc_idx] * len(chunk)
                    self._finalize_window(chunk, chunk_docs)

        if self.pack_sequences and len(pack_toks) >= 2:
            self._finalize_window(pack_toks, pack_docs)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y, doc_ids = self.samples[idx]
        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
            torch.tensor(doc_ids, dtype=torch.long),
        )

    def stats(self) -> Dict[str, Any]:
        total_slots = max(1, len(self.samples) * self.block_size)
        return {
            "manifest_path": self.manifest_path,
            "documents_count": self.documents_count,
            "raw_tokens_count": self.raw_tokens_count,
            "windows_count": len(self.samples),
            "supervised_tokens_count": self.supervised_tokens_count,
            "packing_efficiency_pct": round((self.supervised_tokens_count / total_slots) * 100.0, 2)
            if self.samples
            else 0.0,
        }


def collate_pretrain_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    ds = torch.stack([b[2] for b in batch], dim=0)
    return xs, ys, ds
