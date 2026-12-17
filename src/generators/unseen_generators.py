from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Sequence, Set

from src.generators.seen_generators import CLASS_ALPHABET, tag_luds
from src.generators.split_a_assets import (
    DEFAULT_SPLIT_A_DIR,
    SplitAPCFG,
    SplitAPool,
)
from src.pipeline.harness import BaseGenerator


class UnseenErgulerFlatGenerator(BaseGenerator):
    """Blind-test Unseen #1: Frequency-weighted empirical Split-A sampling (uint64 aligned)."""

    generator_id = "unseen_erguler_flat"

    def __init__(self, asset_dir: str | Path = DEFAULT_SPLIT_A_DIR) -> None:
        self._pool = SplitAPool(asset_dir, load_weights=True)

    def load(self) -> None:
        self._pool.load()

    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        used = {real_password}
        decoys: List[str] = []
        while len(decoys) < k - 1:
            cand = self._pool.sample_weighted(rng)
            if cand not in used:
                used.add(cand)
                decoys.append(cand)
        return [real_password] + decoys


class UnseenPCFGGenGenerator(BaseGenerator):
    """Blind-test Unseen #2: Generative PCFG trained strictly on Split-A."""

    generator_id = "unseen_pcfg_gen"

    def __init__(self, asset_dir: str | Path = DEFAULT_SPLIT_A_DIR) -> None:
        self._pcfg = SplitAPCFG(asset_dir)

    def load(self) -> None:
        self._pcfg.load()

    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        used = {real_password}
        decoys: List[str] = []
        attempts = 0
        max_attempts = max(600, k * 50)
        while len(decoys) < k - 1 and attempts < max_attempts:
            attempts += 1
            cand = self._pcfg.sample_password(rng)
            if 6 <= len(cand) <= 32 and cand not in used:
                used.add(cand)
                decoys.append(cand)
        return [real_password] + decoys


def _sample_symmetric_neighbor(base: str, rng: random.Random) -> str:
    """
    Uniformly sample a 1-step class-preserving substitution neighbor of `base`.
    Because character-class template (l/u/d/s) is strictly invariant under this move,
    the neighborhood size N(s) = sum_i (|class(s_i)| - 1) is constant across all neighbors,
    making the forward and reverse transition kernels strictly symmetric (reversible).
    """
    counts: List[int] = []
    total = 0
    for ch in base:
        c_size = len(CLASS_ALPHABET[tag_luds(ch)]) - 1
        counts.append(c_size)
        total += c_size

    r = rng.randrange(total)
    acc = 0
    pos = 0
    for i, cnt in enumerate(counts):
        if r < acc + cnt:
            pos = i
            break
        acc += cnt

    orig = base[pos]
    alphabet = CLASS_ALPHABET[tag_luds(orig)]
    # Pick uniformly among the (|alphabet| - 1) alternatives excluding orig
    alt_idx = r - acc
    orig_idx = alphabet.index(orig)
    new_ch = alphabet[alt_idx if alt_idx < orig_idx else alt_idx + 1]
    return base[:pos] + new_ch + base[pos + 1:]


class UnseenHybridAxBGenerator(BaseGenerator):
    """
    Blind-test Unseen #3: Hybrid a x b cluster model (default a=4 clusters x b=5 leaves = 20).
    Symmetric target-cluster positioning:
      1) Reverse-tweak real password P -> hidden base B_0 via symmetric 1-step kernel.
      2) Sample (b - 1) distinct leaves from Neighbors(B_0) \\ {P} so {P, w_1..w_{b-1}}
         is an exact exchangeable b-subset of Neighbors(B_0) with zero centroid bias.
      3) Sample (a - 1) independent Split-A bases B_r and emit b distinct leaves from
         each hidden B_r (matching identical intra-cluster geometry).
    """

    generator_id = "unseen_hybrid_axb"

    def __init__(
        self,
        asset_dir: str | Path = DEFAULT_SPLIT_A_DIR,
        cluster_size_b: int = 5,
    ) -> None:
        self._pool = SplitAPool(asset_dir, load_weights=False)
        self.cluster_size_b = cluster_size_b

    def load(self) -> None:
        self._pool.load()

    def _fill_cluster_leaves(
        self,
        base: str,
        need: int,
        used: Set[str],
        rng: random.Random,
    ) -> List[str]:
        leaves: List[str] = []
        attempts = 0
        max_attempts = max(200, need * 40)
        while len(leaves) < need and attempts < max_attempts:
            attempts += 1
            cand = _sample_symmetric_neighbor(base, rng)
            if cand != base and cand not in used:
                used.add(cand)
                leaves.append(cand)
        return leaves

    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        b = min(self.cluster_size_b, k)
        used: Set[str] = {real_password}
        decoys: List[str] = []

        # 1. Hidden target cluster base B_0 (symmetric reverse tweak of P)
        b0 = _sample_symmetric_neighbor(real_password, rng)
        target_leaves = self._fill_cluster_leaves(b0, b - 1, used, rng)
        decoys.extend(target_leaves)

        # 2. External clusters from Split-A (each with hidden base B_r and b leaves)
        used_bases: Set[str] = {b0, real_password}
        remaining = (k - 1) - len(decoys)
        while remaining > 0:
            need = min(b, remaining)
            # Pick a fresh Split-A base
            ext_base = self._pool.sample_uniform(rng)
            guard = 0
            while ext_base in used_bases and guard < 50:
                ext_base = self._pool.sample_uniform(rng)
                guard += 1
            used_bases.add(ext_base)
            ext_leaves = self._fill_cluster_leaves(ext_base, need, used, rng)
            decoys.extend(ext_leaves)
            remaining = (k - 1) - len(decoys)

        return [real_password] + decoys
