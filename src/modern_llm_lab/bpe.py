from __future__ import annotations

import itertools
import json
import re
from collections import Counter
from pathlib import Path

import regex

# Official GPT-4 (cl100k_base) pre-tokenization regex:
# - Keeps contractions ('s, 'll, 're) clean
# - Attaches a single leading space to words (so " hello" is one chunk)
# - Splits numbers into max 3-digit chunks (helps arithmetic)
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"""
    r"""| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
)


def _merge_pair(
    ids: tuple[int, ...],
    pair: tuple[int, int],
    new_id: int,
) -> tuple[int, ...]:
    """Replace every non-overlapping occurrence of pair (p0, p1) with new_id."""
    out: list[int] = []
    i = 0
    n = len(ids)
    p0, p1 = pair
    while i < n:
        if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BytePairTokenizer:
    """From-scratch Byte-Level BPE tokenizer (GPT-4 / Llama 3 / DeepSeek style)."""

    def __init__(self, pattern: str = GPT4_SPLIT_PATTERN) -> None:
        self.pattern = pattern
        self._compiled_pattern = regex.compile(pattern)
        # Base vocabulary: all 256 possible raw UTF-8 bytes (never produces <UNK>)
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: dict[tuple[int, int], int] = {}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(
        self,
        text: str,
        vocab_size: int,
        special_tokens: list[str] | None = None,
    ) -> None:
        """Learn BPE merges from training text up to the requested vocab_size."""
        special_tokens = special_tokens or []
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError(
                f"vocab_size ({vocab_size}) must be >= 256 + len(special_tokens) ({256 + len(special_tokens)})"
            )

        # Reset state
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}
        self.special_tokens = {}
        self.inverse_special_tokens = {}

        # Remove special tokens before counting normal text chunks
        if special_tokens:
            special_re = "|".join(re.escape(tok) for tok in special_tokens)
            segments = [s for s in re.split(special_re, text) if s]
        else:
            segments = [text]

        # Pre-tokenize and deduplicate chunks into {byte_tuple: frequency}
        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for segment in segments:
            for chunk in self._compiled_pattern.findall(segment):
                ids = tuple(chunk.encode("utf-8"))
                if ids:
                    chunk_counts[ids] += 1

        # Iteratively merge the single most frequent adjacent token pair
        for i in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for ids, freq in chunk_counts.items():
                if len(ids) < 2:
                    continue
                for a, b in itertools.pairwise(ids):
                    pair_counts[(a, b)] += freq

            if not pair_counts:
                break

            # Break ties deterministically using raw bytes so training is reproducible
            best_pair = max(
                pair_counts,
                key=lambda p: (pair_counts[p], self.vocab[p[0]], self.vocab[p[1]]),
            )
            new_id = 256 + i
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Apply this merge to all unique chunks
            next_counts: Counter[tuple[int, ...]] = Counter()
            for ids, freq in chunk_counts.items():
                merged = _merge_pair(ids, best_pair, new_id)
                next_counts[merged] += freq
            chunk_counts = next_counts

        # Register special tokens at the end of the vocabulary
        next_id = 256 + len(self.merges)
        for tok in special_tokens:
            self.special_tokens[tok] = next_id
            self.inverse_special_tokens[next_id] = tok
            self.vocab[next_id] = tok.encode("utf-8")
            next_id += 1

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        """Encode one pre-tokenized chunk by applying merges in learned rank order."""
        ids = tuple(chunk_bytes)
        while len(ids) >= 2:
            # Always merge the pair with the lowest ID (earliest learned merge)
            best_pair = min(
                itertools.pairwise(ids),
                key=lambda p: self.merges.get(p, float("inf")),
            )
            if best_pair not in self.merges:
                break
            ids = _merge_pair(ids, best_pair, self.merges[best_pair])
        return list(ids)

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Convert any UTF-8 string into a list of token IDs."""
        if not text:
            return []

        if allow_special and self.special_tokens:
            special_re = "(" + "|".join(re.escape(k) for k in self.special_tokens) + ")"
            parts = re.split(special_re, text)
        else:
            parts = [text]

        token_ids: list[int] = []
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_tokens:
                token_ids.append(self.special_tokens[part])
            else:
                for chunk in self._compiled_pattern.findall(part):
                    token_ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return token_ids

    def decode(self, ids: list[int]) -> str:
        """Convert token IDs back into a UTF-8 string (safe on partial byte sequences)."""
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        """Save learned merges and special tokens to a human-readable JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pattern": self.pattern,
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BytePairTokenizer:
        """Load a previously trained BytePairTokenizer from JSON."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        tok = cls(pattern=payload["pattern"])
        for a, b, new_id in payload["merges"]:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        for special_str, idx in payload["special_tokens"].items():
            tok.special_tokens[special_str] = idx
            tok.inverse_special_tokens[idx] = special_str
            tok.vocab[idx] = special_str.encode("utf-8")
        return tok
