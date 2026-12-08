"""
datasets/pretrain/dedup.py
Scalable, Deterministic MinHash + Locality-Sensitive Hashing (LSH) Near-Duplicate Engine.

Chief ML Systems Architect: Prem Gaikwad (India)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Replaces O(N^2) all-pairs shingle comparisons with a two-stage streaming pipeline:
  1. Compact fixed-width MinHash signatures (120 64-bit hashes -> 20 LSH bands x 6 rows).
     Recall at Jaccard >= 0.85 exceeds 99.99%, while candidate collision rate at <= 0.25
     is < 0.5%. Note: Approximate LSH indexing is sub-linear and not mathematically exhaustive
     for adversarial edge cases outside banded collisions.
  2. Two-stage exact confirmation over ONLY LSH candidate pairs.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from datasets.pretrain.schema import (
    NEAR_DUPLICATE_JACCARD_THRESHOLD,
    compute_word_shingles,
    shingle_jaccard_similarity,
)

NUM_MINHASH_PERMS = 120
LSH_BANDS = 20
LSH_ROWS_PER_BAND = 6  # 20 * 6 == 120
_MASK_64 = (1 << 64) - 1


def _init_splitmix_seeds(count: int = NUM_MINHASH_PERMS) -> Tuple[Tuple[int, int], ...]:
    """Generates deterministic odd multipliers and offsets for universal hashing over 64-bit shingle IDs."""
    seeds: List[Tuple[int, int]] = []
    for i in range(count):
        digest = hashlib.sha256(f"moon_minhash_perm_{i}".encode("utf-8")).digest()
        a = (int.from_bytes(digest[:8], "big") | 1) & _MASK_64
        b = int.from_bytes(digest[8:16], "big") & _MASK_64
        seeds.append((a, b))
    return tuple(seeds)


_MINHASH_PARAMS = _init_splitmix_seeds(NUM_MINHASH_PERMS)


def compute_minhash_signature(shingles: Set[int]) -> Tuple[int, ...]:
    """Computes a fixed 120-element deterministic MinHash signature in O(|shingles| * K) time."""
    if not shingles:
        return (0,) * NUM_MINHASH_PERMS
    sig: List[int] = []
    for a, b in _MINHASH_PARAMS:
        min_h = _MASK_64
        for s in shingles:
            h = (a * s + b) & _MASK_64
            # Murmur/SplitMix64 finalizer bit-mixing for uniform low/high bits
            h ^= h >> 30
            h = (h * 0xBF58476D1CE4E5B9) & _MASK_64
            h ^= h >> 27
            if h < min_h:
                min_h = h
        sig.append(min_h)
    return tuple(sig)


def minhash_estimated_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Unbiased Jaccard similarity estimator from two MinHash signatures."""
    if len(sig_a) != len(sig_b) or not sig_a:
        return 0.0
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / float(len(sig_a))


def _band_keys(sig: Sequence[int]) -> List[Tuple[int, int]]:
    keys: List[Tuple[int, int]] = []
    for band_idx in range(LSH_BANDS):
        start = band_idx * LSH_ROWS_PER_BAND
        chunk = tuple(sig[start : start + LSH_ROWS_PER_BAND])
        b_hash = hash(chunk)
        # Use deterministic blake2b rather than randomized Python hash() across processes
        payload = b"".join(int(v).to_bytes(8, "big") for v in chunk)
        det_hash = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
        keys.append((band_idx, det_hash))
    return keys


class MinHashLSHIndex:
    """
    Memory-bounded deterministic LSH index holding ONLY compact MinHash signatures
    (960 bytes/document), never storing full document texts in memory.
    """

    def __init__(self, jaccard_threshold: float = NEAR_DUPLICATE_JACCARD_THRESHOLD):
        self.jaccard_threshold = float(jaccard_threshold)
        self._signatures: Dict[str, Tuple[int, ...]] = {}
        self._metadata: Dict[str, Dict[str, str]] = {}
        self._buckets: Dict[Tuple[int, int], List[str]] = defaultdict(list)

    def __len__(self) -> int:
        return len(self._signatures)

    def add_document(
        self,
        doc_key: str,
        text: Optional[str] = None,
        shingles: Optional[Set[int]] = None,
        signature: Optional[Tuple[int, ...]] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, ...]:
        """Indexes a document using its signature (computed streaming if only text/shingles supplied)."""
        if signature is None:
            sh = shingles if shingles is not None else compute_word_shingles(text or "")
            sig = compute_minhash_signature(sh)
        else:
            sig = tuple(signature)

        self._signatures[doc_key] = sig
        if metadata:
            self._metadata[doc_key] = dict(metadata)
        for bk in _band_keys(sig):
            bucket = self._buckets[bk]
            if doc_key not in bucket:
                bucket.append(doc_key)
        return sig

    def query_candidates(
        self,
        signature: Sequence[int],
        exclude_doc_key: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Returns sorted (doc_key, estimated_jaccard) candidates sharing at least one LSH band."""
        seen: Set[str] = set()
        for bk in _band_keys(signature):
            for doc_key in self._buckets.get(bk, ()):
                if doc_key != exclude_doc_key:
                    seen.add(doc_key)
        matches: List[Tuple[str, float]] = []
        for candidate_key in sorted(seen):
            est = minhash_estimated_jaccard(signature, self._signatures[candidate_key])
            # Conservative pre-filter slightly below threshold (0.65 vs 0.85) before exact shingle confirmation
            if est >= max(0.50, self.jaccard_threshold - 0.25):
                matches.append((candidate_key, est))
        matches.sort(key=lambda item: (-item[1], item[0]))
        return matches

    def find_near_duplicate(
        self,
        text: str,
        load_text_fn: Optional[callable] = None,
    ) -> Optional[Dict[str, object]]:
        """
        Two-stage lookup:
        1) Query LSH buckets for candidate collisions.
        2) Confirm exact shingle Jaccard (or MinHash estimate if raw text callback omitted).
        """
        sh = compute_word_shingles(text)
        sig = compute_minhash_signature(sh)
        candidates = self.query_candidates(sig)
        confirmed: Optional[Dict[str, object]] = None
        for cand_key, est_jaccard in candidates:
            exact_jaccard = None
            if load_text_fn is not None:
                cand_text = load_text_fn(cand_key)
                if cand_text is not None:
                    exact_jaccard = shingle_jaccard_similarity(sh, compute_word_shingles(cand_text))
            score = exact_jaccard if exact_jaccard is not None else est_jaccard
            if score >= self.jaccard_threshold:
                confirmed = {
                    "matched_doc_key": cand_key,
                    "metadata": self._metadata.get(cand_key, {}),
                    "estimated_jaccard": round(est_jaccard, 4),
                    "confirmed_jaccard": round(score, 4),
                    "exact_shingle_verified": exact_jaccard is not None,
                }
                break
        return confirmed

    def audit_all_indexed_pairs(self) -> Dict[str, object]:
        """
        Finds LSH candidate pairs across the indexed collection without O(N^2) pairwise scans.
        Returns honest approximate diagnostics including candidate pair count and limitation notice.
        """
        candidate_pairs: Set[Tuple[str, str]] = set()
        for doc_keys in self._buckets.values():
            if len(doc_keys) < 2:
                continue
            sorted_keys = sorted(doc_keys)
            for i in range(len(sorted_keys)):
                for j in range(i + 1, len(sorted_keys)):
                    candidate_pairs.add((sorted_keys[i], sorted_keys[j]))

        flagged: List[Dict[str, object]] = []
        for a, b in sorted(candidate_pairs):
            est = minhash_estimated_jaccard(self._signatures[a], self._signatures[b])
            if est >= self.jaccard_threshold:
                flagged.append(
                    {
                        "doc_a": a,
                        "doc_b": b,
                        "estimated_jaccard": round(est, 4),
                    }
                )

        return {
            "method": "deterministic_minhash_lsh_two_stage",
            "num_minhash_permutations": NUM_MINHASH_PERMS,
            "lsh_bands": LSH_BANDS,
            "lsh_rows_per_band": LSH_ROWS_PER_BAND,
            "threshold": self.jaccard_threshold,
            "documents_indexed": len(self._signatures),
            "candidate_pairs_evaluated": len(candidate_pairs),
            "detected_count": len(flagged),
            "pairs": flagged,
            "limitations_note": (
                "Sub-linear MinHash LSH (20 bands x 6 rows) provides ~99.99% recall at Jaccard >= 0.85 "
                "without O(N^2) full-text loading, but is approximate rather than mathematically exhaustive."
            ),
        }
