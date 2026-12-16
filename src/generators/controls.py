from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

from src.pipeline.harness import BaseGenerator


ASCII_PRINTABLE = [chr(c) for c in range(33, 127)]


class CtrlPosEmpiricalGenerator(BaseGenerator):
    generator_id = "ctrl_pos_empirical"

    def __init__(self, accounts: Iterable[Dict[str, str]]) -> None:
        self._pools: Dict[str, List[str]] = defaultdict(list)
        self._all: List[str] = []
        for acc in accounts:
            pw = str(acc["password"])
            st = str(acc.get("stratum", "default"))
            self._pools[st].append(pw)
            self._all.append(pw)
        # Deduplicate each pool while preserving deterministic order
        for st in list(self._pools.keys()):
            self._pools[st] = list(dict.fromkeys(self._pools[st]))
        self._all = list(dict.fromkeys(self._all))

    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        pool = self._pools.get(stratum or "default", self._all)
        cands = [pw for pw in pool if pw != real_password]
        if len(cands) < k - 1:
            cands = [pw for pw in self._all if pw != real_password]
        decoys = rng.sample(cands, k - 1)
        return [real_password] + decoys


class CtrlNegStar1Generator(BaseGenerator):
    generator_id = "ctrl_neg_star1"

    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        # Mutate distinct positions round-robin at exact Levenshtein distance = 1,
        # placing real_password at the strict geometric star centroid (theoretical S_sys = 1/k).
        n = len(real_password)
        positions = list(range(n))
        rng.shuffle(positions)
        decoys: List[str] = []
        used = {real_password}
        step = 0
        while len(decoys) < k - 1 and step < k * 50:
            pos = positions[step % n]
            step += 1
            old_ch = real_password[pos]
            new_ch = rng.choice(ASCII_PRINTABLE)
            if new_ch == old_ch:
                continue
            cand = real_password[:pos] + new_ch + real_password[pos + 1:]
            if cand not in used:
                used.add(cand)
                decoys.append(cand)
        return [real_password] + decoys


class CtrlNegRandAsciiGenerator(BaseGenerator):
    generator_id = "ctrl_neg_rand_ascii"

    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        decoys: List[str] = []
        used = {real_password}
        while len(decoys) < k - 1:
            length = rng.randint(8, 16)
            cand = "".join(rng.choice(ASCII_PRINTABLE) for _ in range(length))
            if cand not in used:
                used.add(cand)
                decoys.append(cand)
        return [real_password] + decoys
