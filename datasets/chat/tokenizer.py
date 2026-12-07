"""
Moon AI — Pure-Sovereign Byte-Level BPE Tokenizer
Chief ML Systems Architect: Prem Gaikwad (India 🇮🇳)
Ownership Policy: STRICT_SOVEREIGN_RANDOM_INIT_ONLY

Zero pretrained Hugging Face tokenizers.
Zero external third-party vocabulary files.
Trained from scratch from raw byte statistics and deterministic pair merges.
Byte-level fallback ensures 100% vocabulary coverage with zero <unk> tokens.
Supports ChatML formatting and fine-grained assistant-only loss masking.
"""

import heapq
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Any, Iterable

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]

# Lossless UTF-8 pre-tokenization pattern: every code point matches cleanly so
# "".join(PRETOKENIZE_RE.findall(text)) == text. Separates contractions, English/Latin words,
# Devanagari (Hindi) runs, 1-3 digit chunks, code/whitespace runs, and punctuation/emoji.
PRETOKENIZE_RE = re.compile(
    r"'(?:[sdmt]|ll|ve|re)"
    r"| ?[\u0900-\u097F]+"
    r"| ?[A-Za-z\u00C0-\u024F]+"
    r"| ?\d{1,3}"
    r"|\r?\n+"
    r"|[ \t]+"
    r"| ?[^\sA-Za-z\u00C0-\u024F0-9\u0900-\u097F]+"
    r"|\s+",
    flags=re.UNICODE,
)


def pretokenize_text(text: str) -> List[str]:
    """Splits text into lossless pre-token chunks; concatenation reconstructs text bit-for-bit."""
    if not text:
        return []
    return PRETOKENIZE_RE.findall(text)


class SovereignTokenizer:
    """
    Byte-Level Pair Encoding (BPE) tokenizer trained purely from scratch.
    Guarantees sovereign independence:
    - Base alphabet: 256 byte values (0-255).
    - Special tokens: chat delimiters (<|im_start|>, <|im_end|>, etc.).
    - Merges: trained deterministically via frequency-weighted byte pairs.
    """

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        merges: Optional[List[Tuple[int, int]]] = None,
        pretokenize_mode: Optional[str] = None,
        training_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.special_tokens = list(SPECIAL_TOKENS)
        self.special_to_id = {tok: idx for idx, tok in enumerate(self.special_tokens)}
        self.id_to_special = {idx: tok for idx, tok in enumerate(self.special_tokens)}

        self.byte_offset = len(self.special_tokens)
        self._encode_cache: Dict[str, List[int]] = {}
        self._chunk_cache: Dict[str, List[int]] = {}
        self._max_encode_cache_size = 4096
        self._max_chunk_cache_size = 32768
        self.pretokenize_mode = pretokenize_mode or ("none" if vocab is not None else "unicode_chunk_v1")
        self.training_metadata: Dict[str, Any] = dict(training_metadata or {})
        # Token IDs:
        # 0 .. len(SPECIAL_TOKENS)-1: special tokens
        # len(SPECIAL_TOKENS) .. len(SPECIAL_TOKENS)+255: raw bytes 0..255
        # len(SPECIAL_TOKENS)+256 .. : merged tokens

        if vocab is not None and merges is not None:
            self.vocab = dict(vocab)
            self.id_to_token = {v: k for k, v in self.vocab.items()}
            self.merges = [tuple(m) for m in merges]
            self.bpe_ranks = {tuple(m): idx for idx, m in enumerate(self.merges)}
        else:
            self.vocab: Dict[str, int] = {}
            self.id_to_token: Dict[int, str] = {}
            self.merges: List[Tuple[int, int]] = []
            self.bpe_ranks: Dict[Tuple[int, int], int] = {}
            self._init_base_vocab()

    def _init_base_vocab(self):
        self.vocab.clear()
        self.id_to_token.clear()
        self._encode_cache.clear()
        self._chunk_cache.clear()
        # Add special tokens
        for idx, tok in enumerate(self.special_tokens):
            self.vocab[tok] = idx
            self.id_to_token[idx] = tok

        # Add 256 bytes
        for b in range(256):
            token_id = self.byte_offset + b
            token_repr = f"<byte_{b:02x}>"
            self.vocab[token_repr] = token_id
            self.id_to_token[token_id] = token_repr

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def config_hash(self) -> str:
        """Returns deterministic SHA-256 over vocab and merges for tokenizer-model symmetry checks."""
        payload = json.dumps(
            {
                "special_tokens": self.special_tokens,
                "vocab": self.vocab,
                "merges": self.merges,
                "pretokenize_mode": self.pretokenize_mode,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def train(
        self,
        texts: Iterable[str],
        target_vocab_size: int = 512,
        min_frequency: int = 2,
        pretokenize: bool = False,
        max_unique_chunks: int = 250000,
        trained_on_split: str = "unspecified",
    ) -> Dict[str, Any]:
        """
        Trains deterministic byte-pair encoding merges on the provided corpus from scratch.
        Set pretokenize=True (or call train_from_iterator) for scalable, memory-bounded BPE.
        """
        return self.train_from_iterator(
            texts,
            target_vocab_size=target_vocab_size,
            min_frequency=min_frequency,
            pretokenize=pretokenize,
            max_unique_chunks=max_unique_chunks,
            trained_on_split=trained_on_split,
        )

    def train_from_iterator(
        self,
        text_iterator: Iterable[str],
        target_vocab_size: int = 8192,
        min_frequency: int = 2,
        pretokenize: bool = True,
        max_unique_chunks: int = 250000,
        trained_on_split: str = "train_only",
    ) -> Dict[str, Any]:
        """
        Streaming, memory-bounded BPE trainer using chunk frequency folding and incremental
        inverted pair indexing with canonical deterministic tie-breaking.
        """
        if target_vocab_size < self.byte_offset + 256:
            raise ValueError(
                f"target_vocab_size ({target_vocab_size}) cannot be smaller than base alphabet ({self.byte_offset + 256})."
            )

        self._init_base_vocab()
        self.merges.clear()
        self.bpe_ranks.clear()
        self._encode_cache.clear()
        self._chunk_cache.clear()
        self.pretokenize_mode = "unicode_chunk_v1" if pretokenize else "none"

        chunk_counts: Counter[Tuple[int, ...]] = Counter()
        total_texts = 0
        total_bytes = 0

        for text in text_iterator:
            if not text:
                continue
            total_texts += 1
            raw_text_bytes = text.encode("utf-8")
            total_bytes += len(raw_text_bytes)
            chunks = pretokenize_text(text) if pretokenize else [text]
            for ch in chunks:
                b = ch.encode("utf-8")
                if len(b) < 1:
                    continue
                seq = tuple(self.byte_offset + byte_val for byte_val in b)
                chunk_counts[seq] += 1
            # Bound memory during streaming ingestion by folding singleton rare chunks when cache exceeds limit
            if max_unique_chunks > 0 and len(chunk_counts) > max_unique_chunks:
                chunk_counts = Counter(
                    {k: v for k, v in chunk_counts.items() if v >= max(2, min_frequency // 2)}
                )

        # Indexed structures for fast incremental BPE merges
        seqs: List[List[int]] = []
        weights: List[int] = []
        for seq_tuple, cnt in sorted(chunk_counts.items()):
            seqs.append(list(seq_tuple))
            weights.append(cnt)

        pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_positions: Dict[Tuple[int, int], set] = defaultdict(set)
        for idx, (seq, w) in enumerate(zip(seqs, weights)):
            for pos in range(len(seq) - 1):
                p = (seq[pos], seq[pos + 1])
                pair_counts[p] += w
                pair_positions[p].add(idx)

        # Max-heap storing (-count, p0, p1) so canonical deterministic tie-break picks smallest pair IDs
        heap: List[Tuple[int, int, int]] = [
            (-cnt, p[0], p[1]) for p, cnt in pair_counts.items() if cnt >= min_frequency
        ]
        heapq.heapify(heap)

        current_vocab_size = len(self.vocab)
        merges_performed = 0

        while current_vocab_size < target_vocab_size and heap:
            best_pair: Optional[Tuple[int, int]] = None
            best_count = 0
            while heap:
                neg_cnt, p0, p1 = heapq.heappop(heap)
                cnt = -neg_cnt
                pair = (p0, p1)
                actual = pair_counts.get(pair, 0)
                if actual != cnt:
                    if actual >= min_frequency:
                        heapq.heappush(heap, (-actual, p0, p1))
                    continue
                if actual < min_frequency:
                    continue
                best_pair = pair
                best_count = actual
                break

            if best_pair is None or best_count < min_frequency:
                break

            new_token_id = current_vocab_size
            self.merges.append(best_pair)
            self.bpe_ranks[best_pair] = len(self.merges) - 1

            tok_repr = f"({self.id_to_token[best_pair[0]]}+{self.id_to_token[best_pair[1]]})"
            self.vocab[tok_repr] = new_token_id
            self.id_to_token[new_token_id] = tok_repr
            current_vocab_size += 1
            merges_performed += 1

            affected_indices = list(pair_positions.get(best_pair, ()))
            touched_pairs: set = set()
            p0, p1 = best_pair
            for s_idx in affected_indices:
                seq = seqs[s_idx]
                w = weights[s_idx]
                if len(seq) < 2:
                    continue
                # Decrement old pairs for this sequence cleanly
                for pos in range(len(seq) - 1):
                    op = (seq[pos], seq[pos + 1])
                    pair_counts[op] -= w
                    pair_positions[op].discard(s_idx)
                    touched_pairs.add(op)
                # Build merged sequence
                new_seq: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i < n - 1 and seq[i] == p0 and seq[i + 1] == p1:
                        new_seq.append(new_token_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                seqs[s_idx] = new_seq
                # Increment new pairs
                for pos in range(len(new_seq) - 1):
                    np_pair = (new_seq[pos], new_seq[pos + 1])
                    pair_counts[np_pair] += w
                    pair_positions[np_pair].add(s_idx)
                    touched_pairs.add(np_pair)

            pair_counts[best_pair] = 0
            pair_positions.pop(best_pair, None)

            for tp in touched_pairs:
                new_c = pair_counts.get(tp, 0)
                if new_c >= min_frequency:
                    heapq.heappush(heap, (-new_c, tp[0], tp[1]))
                elif new_c <= 0:
                    pair_counts.pop(tp, None)
                    pair_positions.pop(tp, None)

        self.training_metadata = {
            "tokenizer_version": "2.0.0" if pretokenize else "1.0.0",
            "pretokenize_mode": self.pretokenize_mode,
            "trained_on_split": trained_on_split,
            "target_vocab_size": target_vocab_size,
            "achieved_vocab_size": self.vocab_size,
            "merges_learned": merges_performed,
            "min_frequency": min_frequency,
            "tie_break_rule": "max_count_then_lowest_token_ids",
            "total_texts_seen": total_texts,
            "total_utf8_bytes": total_bytes,
            "unique_chunks_indexed": len(seqs),
            "config_hash": self.config_hash(),
        }
        return dict(self.training_metadata)

    def _encode_byte_sequence_min_rank(self, tokens: List[int]) -> List[int]:
        """Applies learned merges in canonical lowest-rank order."""
        if not self.merges or len(tokens) < 2:
            return tokens
        byte_plus_256 = self.byte_offset + 256
        bpe_ranks = self.bpe_ranks
        while len(tokens) >= 2:
            best_rank: Optional[int] = None
            best_pair: Optional[Tuple[int, int]] = None
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                r = bpe_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            mid = byte_plus_256 + best_rank
            p0, p1 = best_pair
            new_tokens: List[int] = []
            i = 0
            n = len(tokens)
            while i < n:
                if i < n - 1 and tokens[i] == p0 and tokens[i + 1] == p1:
                    new_tokens.append(mid)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return tokens

    def encode_text(self, text: str) -> List[int]:
        """Encodes raw text into token IDs using learned byte-level BPE merges."""
        if not text:
            return []
        cached = self._encode_cache.get(text)
        if cached is not None:
            return list(cached)

        if self.pretokenize_mode != "none":
            tokens: List[int] = []
            for ch in pretokenize_text(text):
                c_hit = self._chunk_cache.get(ch)
                if c_hit is not None:
                    tokens.extend(c_hit)
                    continue
                raw_bytes = ch.encode("utf-8")
                seq = [self.byte_offset + b for b in raw_bytes]
                encoded_chunk = self._encode_byte_sequence_min_rank(seq)
                if len(ch) <= 128:
                    if len(self._chunk_cache) >= self._max_chunk_cache_size:
                        self._chunk_cache.clear()
                    self._chunk_cache[ch] = list(encoded_chunk)
                tokens.extend(encoded_chunk)
        else:
            raw_bytes = text.encode("utf-8")
            tokens = [self.byte_offset + b for b in raw_bytes]
            if self.merges and len(tokens) >= 2:
                # Legacy unchunked rank-ordered scan guarantees bit-for-bit identity for v1.0.0 artifacts.
                tset = set(tokens)
                byte_plus_256 = self.byte_offset + 256
                for rank, (p0, p1) in enumerate(self.merges):
                    if p0 not in tset or p1 not in tset:
                        continue
                    mid = byte_plus_256 + rank
                    new_tokens: List[int] = []
                    i = 0
                    n = len(tokens)
                    merged = False
                    while i < n:
                        if i < n - 1 and tokens[i] == p0 and tokens[i + 1] == p1:
                            new_tokens.append(mid)
                            i += 2
                            merged = True
                        else:
                            new_tokens.append(tokens[i])
                            i += 1
                    if merged:
                        tokens = new_tokens
                        tset.add(mid)
                        if len(tokens) < 2:
                            break

        if len(text) <= 2048:
            if len(self._encode_cache) >= self._max_encode_cache_size:
                self._encode_cache.clear()
            self._encode_cache[text] = list(tokens)

        return tokens

    def benchmark_efficiency(self, samples: Dict[str, str]) -> Dict[str, Any]:
        """Measures compression ratio, bytes/token, tokens/char, and exact round-trip accuracy."""
        per_domain: Dict[str, Dict[str, Any]] = {}
        total_bytes = 0
        total_tokens = 0
        exact_roundtrips = 0

        for domain, sample_text in samples.items():
            raw_b = len(sample_text.encode("utf-8"))
            ids = self.encode_text(sample_text)
            dec = self.decode_tokens(ids)
            roundtrip_ok = (dec == sample_text)
            if roundtrip_ok:
                exact_roundtrips += 1
            n_tok = len(ids)
            total_bytes += raw_b
            total_tokens += n_tok
            per_domain[domain] = {
                "chars": len(sample_text),
                "utf8_bytes": raw_b,
                "token_count": n_tok,
                "bytes_per_token": round(raw_b / max(1, n_tok), 3),
                "tokens_per_char": round(n_tok / max(1, len(sample_text)), 3),
                "compression_ratio": round(raw_b / max(1, n_tok), 3),
                "lossless_roundtrip": roundtrip_ok,
            }

        return {
            "vocab_size": self.vocab_size,
            "pretokenize_mode": self.pretokenize_mode,
            "total_utf8_bytes": total_bytes,
            "total_tokens": total_tokens,
            "overall_bytes_per_token": round(total_bytes / max(1, total_tokens), 3),
            "roundtrip_pass_rate": round(exact_roundtrips / max(1, len(samples)), 4),
            "per_domain": per_domain,
        }

    def decode_tokens(self, tokens: List[int]) -> str:
        """Decodes token IDs back into UTF-8 text."""
        byte_list: List[int] = []
        for tok in tokens:
            if tok in self.id_to_special:
                spec_str = self.id_to_special[tok]
                byte_list.extend(spec_str.encode("utf-8"))
            elif self.byte_offset <= tok < self.byte_offset + 256:
                byte_list.append(tok - self.byte_offset)
            else:
                sub_bytes = self._unpack_token_to_bytes(tok)
                byte_list.extend(sub_bytes)

        return bytes(byte_list).decode("utf-8", errors="replace")

    def decode(self, tokens: List[int]) -> str:
        """Alias for decode_tokens for standard tokenizer API compatibility."""
        return self.decode_tokens(tokens)

    def encode(self, text: str) -> List[int]:
        """Alias for encode_text for standard tokenizer API compatibility."""
        return self.encode_text(text)

    def _unpack_token_to_bytes(self, token_id: int) -> List[int]:
        """Recursively unpacks a merged token ID into its constituent raw bytes."""
        if self.byte_offset <= token_id < self.byte_offset + 256:
            return [token_id - self.byte_offset]
        if token_id in self.id_to_special:
            return list(self.id_to_special[token_id].encode("utf-8"))

        merge_idx = token_id - (self.byte_offset + 256)
        if 0 <= merge_idx < len(self.merges):
            p0, p1 = self.merges[merge_idx]
            return self._unpack_token_to_bytes(p0) + self._unpack_token_to_bytes(p1)
        return []

    def format_chat_prompt(self, messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> str:
        """Formats multi-turn messages into standard ChatML string."""
        formatted = ""
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            formatted += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            formatted += "<|im_start|>assistant\n"
        return formatted

    def encode_chat(self, messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> List[int]:
        """Encodes multi-turn conversation into token IDs with special token boundaries."""
        tokens, _ = self.encode_chat_with_loss_mask(messages, add_generation_prompt=add_generation_prompt)
        return tokens

    def encode_chat_with_loss_mask(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = False
    ) -> Tuple[List[int], List[bool]]:
        """
        Encodes a multi-turn conversation into token IDs alongside a boolean loss_mask.
        loss_mask[i] is True ONLY for assistant response tokens (content and closing <|im_end|>\n).
        System prompts, user prompts, and turn header prefixes (<|im_start|>role\n) have loss_mask=False.
        """
        tokens: List[int] = []
        loss_mask: List[bool] = []
        im_start = self.special_to_id["<|im_start|>"]
        im_end = self.special_to_id["<|im_end|>"]

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            # Start of turn tag: not a target token
            tokens.append(im_start)
            loss_mask.append(False)

            # Role prefix (e.g. "user\n" or "assistant\n"): not a target token
            role_tokens = self.encode_text(f"{role}\n")
            tokens.extend(role_tokens)
            loss_mask.extend([False] * len(role_tokens))

            # Content tokens
            content_tokens = self.encode_text(content)
            tokens.extend(content_tokens)
            if role == "assistant":
                loss_mask.extend([True] * len(content_tokens))
            else:
                loss_mask.extend([False] * len(content_tokens))

            # End of turn tag (<|im_end|>)
            tokens.append(im_end)
            if role == "assistant":
                loss_mask.append(True)
            else:
                loss_mask.append(False)

            # Closing newline
            nl_tokens = self.encode_text("\n")
            tokens.extend(nl_tokens)
            if role == "assistant":
                loss_mask.extend([True] * len(nl_tokens))
            else:
                loss_mask.extend([False] * len(nl_tokens))

        if add_generation_prompt:
            tokens.append(im_start)
            loss_mask.append(False)
            gen_tokens = self.encode_text("assistant\n")
            tokens.extend(gen_tokens)
            loss_mask.extend([False] * len(gen_tokens))

        return tokens, loss_mask

    def save(self, filepath: str):
        """Saves tokenizer state and provenance metadata to JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        meta = dict(self.training_metadata)
        meta.setdefault("pretokenize_mode", self.pretokenize_mode)
        meta["config_hash"] = self.config_hash()
        data = {
            "version": "2.0.0" if self.pretokenize_mode != "none" else "1.0.0",
            "type": "byte_level_bpe",
            "pretokenize_mode": self.pretokenize_mode,
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
            "vocab": self.vocab,
            "merges": self.merges,
            "training_metadata": meta,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str) -> "SovereignTokenizer":
        """Loads tokenizer state from JSON (supports v1.0.0 legacy and v2.0.0 artifacts)."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        pretok_mode = data.get("pretokenize_mode") or data.get("training_metadata", {}).get("pretokenize_mode") or "none"
        tok = cls(
            vocab=data.get("vocab"),
            merges=data.get("merges"),
            pretokenize_mode=pretok_mode,
            training_metadata=data.get("training_metadata"),
        )
        return tok
