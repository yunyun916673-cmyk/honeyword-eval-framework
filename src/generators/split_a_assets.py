from __future__ import annotations

import bisect
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

V = 96  # 0=BOS, 1=EOS, 2..95 = ASCII 33..126
ASCII_CHARS = [chr(c) for c in range(33, 127)]
ASCII_MIN = 33
ASCII_MAX = 126

DEFAULT_SPLIT_A_DIR = Path("data/assets/split_a")

_STRUCT_TOKEN_RE = re.compile(r"([LDS])(\d+)")


class SplitAPool:
    """In-memory uint64-aligned Split-A password pool (zero mmap page-fault jitter)."""

    def __init__(self, asset_dir: str | Path = DEFAULT_SPLIT_A_DIR, load_weights: bool = False) -> None:
        self.asset_dir = Path(asset_dir)
        self.load_weights = load_weights
        self._bytes: bytes = b""
        self._offsets: Optional[np.ndarray] = None
        self._cumweights: Optional[np.ndarray] = None
        self.n: int = 0
        self.total_weight: int = 0
        self._loaded: bool = False

    def load(self) -> None:
        if self._loaded:
            return
        self._bytes = (self.asset_dir / "pool_bytes.bin").read_bytes()
        self._offsets = np.fromfile(self.asset_dir / "pool_offsets.bin", dtype=np.uint64)
        self.n = int(self._offsets.shape[0]) - 1
        if self.n <= 0:
            raise RuntimeError("Empty Split-A pool_offsets.bin")
        if self.load_weights:
            self._cumweights = np.fromfile(self.asset_dir / "pool_cumweights.bin", dtype=np.uint64)
            if int(self._cumweights.shape[0]) != self.n:
                raise RuntimeError("Mismatch between pool_offsets and pool_cumweights lengths")
            self.total_weight = int(self._cumweights[-1])
        self._loaded = True

    def get_by_index(self, idx: int) -> str:
        assert self._offsets is not None
        s = int(self._offsets[idx])
        e = int(self._offsets[idx + 1])
        return self._bytes[s:e].decode("ascii")

    def sample_uniform(self, rng: random.Random) -> str:
        return self.get_by_index(rng.randrange(self.n))

    def sample_weighted(self, rng: random.Random) -> str:
        assert self._cumweights is not None
        # Keep query scalar strictly np.uint64 to avoid float64 implicit copy in np.searchsorted
        target = np.uint64(rng.randint(1, self.total_weight))
        idx = int(np.searchsorted(self._cumweights, target, side="left"))
        if idx >= self.n:
            idx = self.n - 1
        return self.get_by_index(idx)


class SplitAMarkovO2:
    """Fast 2-gram Markov table with Laplace-smoothed 1-gram backoff (Split-A only)."""

    def __init__(self, asset_dir: str | Path = DEFAULT_SPLIT_A_DIR) -> None:
        self.asset_dir = Path(asset_dir)
        # m2_table[p2 * V + p1] = (char_ids, cum_weights, total_weight) or None
        self._m2_table: List[Optional[Tuple[List[int], List[int], int]]] = []
        # m1_smooth_cdf[p1] = (cum_weights_len94, total_weight)
        self._m1_smooth_cdf: List[Tuple[List[int], int]] = []
        # len_hist for lengths 6..32
        self._len_vals: List[int] = []
        self._len_cdf: List[int] = []
        self._len_total: int = 0
        self._loaded: bool = False

    def load(self, load_len_hist: bool = False) -> None:
        if self._loaded and (not load_len_hist or self._len_total > 0):
            return
        if not self._loaded:
            raw = np.fromfile(self.asset_dir / "markov_a_o2.bin", dtype=np.uint64)
            n2 = V * V * V
            n1 = V * V
            expected = n2 + n1 + V
            if int(raw.shape[0]) != expected:
                raise RuntimeError(f"Unexpected markov_a_o2.bin size: {raw.shape[0]} vs {expected}")
            m2 = raw[:n2].reshape((V, V, V))
            m1 = raw[n2 : n2 + n1].reshape((V, V))

            # Prebuild sparse 2-gram tables over printable ASCII ids (2..95)
            m2_chars = m2[:, :, 2:]
            row_sums = m2_chars.sum(axis=2)
            self._m2_table = [None] * (V * V)
            nz_p2, nz_p1 = np.nonzero(row_sums)
            for p2, p1 in zip(nz_p2.tolist(), nz_p1.tolist()):
                row = m2_chars[p2, p1]
                nz_idx = np.flatnonzero(row)
                cids = (nz_idx + 2).tolist()
                weights = row[nz_idx].tolist()
                cum: List[int] = []
                acc = 0
                for w in weights:
                    acc += int(w)
                    cum.append(acc)
                self._m2_table[p2 * V + p1] = (cids, cum, acc)

            # Prebuild Laplace-smoothed 1-gram backoff tables (+1 for every printable ASCII char)
            self._m1_smooth_cdf = []
            m1_chars = m1[:, 2:]
            for p1 in range(V):
                row = m1_chars[p1].tolist()
                cum = []
                acc = 0
                for w in row:
                    acc += int(w) + 1
                    cum.append(acc)
                self._m1_smooth_cdf.append((cum, acc))

            self._loaded = True

        if load_len_hist and self._len_total == 0:
            meta = json.loads((self.asset_dir / "split_a_meta.json").read_text(encoding="utf-8"))
            hist = meta["len_hist"]
            self._len_vals = []
            self._len_cdf = []
            acc = 0
            for length in range(6, 33):
                w = int(hist[length]) if length < len(hist) else 0
                if w > 0:
                    acc += w
                    self._len_vals.append(length)
                    self._len_cdf.append(acc)
            self._len_total = acc

    def sample_length(self, rng: random.Random) -> int:
        r = rng.randrange(self._len_total)
        idx = bisect.bisect_right(self._len_cdf, r)
        return self._len_vals[idx]

    def sample_password(self, length: int, rng: random.Random) -> str:
        p2 = 0
        p1 = 0
        out: List[str] = []
        m2_table = self._m2_table
        m1_cdf = self._m1_smooth_cdf
        chars = ASCII_CHARS
        randrange = rng.randrange
        bisect_right = bisect.bisect_right

        for _ in range(length):
            entry = m2_table[p2 * V + p1]
            if entry is not None:
                cids, cum, total = entry
                r = randrange(total)
                cid = cids[bisect_right(cum, r)]
            else:
                cum, total = m1_cdf[p1]
                r = randrange(total)
                cid = bisect_right(cum, r) + 2
            out.append(chars[cid - 2])
            p2 = p1
            p1 = cid
        return "".join(out)


class SplitARethinkingFrags:
    """Syntax fragment bank keyed by [l|u|d|s]<len> from Split-A."""

    def __init__(self, asset_dir: str | Path = DEFAULT_SPLIT_A_DIR) -> None:
        self.asset_dir = Path(asset_dir)
        self.frags: Dict[str, Tuple[List[str], List[int], int]] = {}
        self.avail_lens: Dict[str, List[int]] = {"l": [], "u": [], "d": [], "s": []}
        self._loaded: bool = False

    def load(self) -> None:
        if self._loaded:
            return
        tmp_toks: Dict[str, List[str]] = defaultdict(list)
        tmp_cums: Dict[str, List[int]] = defaultdict(list)
        tmp_tot: Dict[str, int] = defaultdict(int)

        path = self.asset_dir / "rethinking_frags.tsv"
        with path.open("r", encoding="utf-8") as fp:
            for line in fp:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                tag, tok, w_str = parts
                w = int(w_str)
                if w <= 0:
                    continue
                acc = tmp_tot[tag] + w
                tmp_tot[tag] = acc
                tmp_toks[tag].append(tok)
                tmp_cums[tag].append(acc)

        for tag, toks in tmp_toks.items():
            self.frags[tag] = (toks, tmp_cums[tag], tmp_tot[tag])
            cls = tag[0]
            if cls in self.avail_lens:
                self.avail_lens[cls].append(int(tag[1:]))

        for cls in self.avail_lens:
            self.avail_lens[cls].sort(reverse=True)
        self._loaded = True

    def sample_tag(self, tag: str, rng: random.Random) -> Optional[str]:
        entry = self.frags.get(tag)
        if entry is None:
            return None
        toks, cum, total = entry
        idx = bisect.bisect_right(cum, rng.randrange(total))
        return toks[idx]


class SplitAPCFG:
    """Generative PCFG structures (L/D/S) and terminals from Split-A."""

    def __init__(self, asset_dir: str | Path = DEFAULT_SPLIT_A_DIR) -> None:
        self.asset_dir = Path(asset_dir)
        self.structs: List[List[str]] = []
        self.struct_cdf: List[int] = []
        self.struct_total: int = 0
        self.terms: Dict[str, Tuple[List[str], List[int], int]] = {}
        self._loaded: bool = False

    def load(self) -> None:
        if self._loaded:
            return
        tmp_toks: Dict[str, List[str]] = defaultdict(list)
        tmp_cums: Dict[str, List[int]] = defaultdict(list)
        tmp_tot: Dict[str, int] = defaultdict(int)

        with (self.asset_dir / "pcfg_a_term.tsv").open("r", encoding="utf-8") as fp:
            for line in fp:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                tag, tok, w_str = parts
                w = int(w_str)
                if w <= 0:
                    continue
                acc = tmp_tot[tag] + w
                tmp_tot[tag] = acc
                tmp_toks[tag].append(tok)
                tmp_cums[tag].append(acc)

        for tag, toks in tmp_toks.items():
            self.terms[tag] = (toks, tmp_cums[tag], tmp_tot[tag])

        acc = 0
        with (self.asset_dir / "pcfg_a_struct.tsv").open("r", encoding="utf-8") as fp:
            for line in fp:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2:
                    continue
                st_str, w_str = parts
                w = int(w_str)
                if w <= 0:
                    continue
                tokens = [f"{m.group(1)}{m.group(2)}" for m in _STRUCT_TOKEN_RE.finditer(st_str)]
                if not tokens:
                    continue
                total_len = sum(int(t[1:]) for t in tokens)
                if total_len < 6 or total_len > 32:
                    continue
                if not all(t in self.terms for t in tokens):
                    continue
                acc += w
                self.structs.append(tokens)
                self.struct_cdf.append(acc)
        self.struct_total = acc
        if self.struct_total <= 0:
            raise RuntimeError("No valid PCFG structures loaded from Split-A")
        self._loaded = True

    def sample_password(self, rng: random.Random) -> str:
        s_idx = bisect.bisect_right(self.struct_cdf, rng.randrange(self.struct_total))
        tags = self.structs[s_idx]
        pieces: List[str] = []
        for tag in tags:
            toks, cum, total = self.terms[tag]
            t_idx = bisect.bisect_right(cum, rng.randrange(total))
            pieces.append(toks[t_idx])
        return "".join(pieces)
