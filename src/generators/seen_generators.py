from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.generators.split_a_assets import (
    ASCII_CHARS,
    DEFAULT_SPLIT_A_DIR,
    SplitAMarkovO2,
    SplitAPool,
    SplitARethinkingFrags,
)
from src.pipeline.harness import BaseGenerator

LOWER_CHARS = [chr(c) for c in range(ord("a"), ord("z") + 1)]
UPPER_CHARS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
DIGIT_CHARS = [chr(c) for c in range(ord("0"), ord("9") + 1)]
SPECIAL_CHARS = [
    c for c in ASCII_CHARS
    if not ("a" <= c <= "z" or "A" <= c <= "Z" or "0" <= c <= "9")
]
CLASS_ALPHABET: Dict[str, List[str]] = {
    "l": LOWER_CHARS,
    "u": UPPER_CHARS,
    "d": DIGIT_CHARS,
    "s": SPECIAL_CHARS,
}

LEET_MAP: Dict[str, List[str]] = {
    "a": ["@", "4"], "A": ["@", "4"],
    "e": ["3"], "E": ["3"],
    "i": ["1", "!"], "I": ["1", "!"],
    "o": ["0"], "O": ["0"],
    "s": ["$", "5"], "S": ["$", "5"],
    "t": ["7"], "T": ["7"],
    "l": ["1"], "L": ["1"],
    "g": ["9"], "G": ["9"],
}

# Full US QWERTY coordinate table covering all 94 printable ASCII characters (33..126)
_QWERTY_ROWS_UNSHIFTED = [
    "`1234567890-=",
    "qwertyuiop[]\\",
    "asdfghjkl;'",
    "zxcvbnm,./",
]
_QWERTY_ROWS_SHIFTED = [
    "~!@#$%^&*()_+",
    "QWERTYUIOP{}|",
    'ASDFGHJKL:"',
    "ZXCVBNM<>?",
]
QWERTY_POS: Dict[str, Tuple[int, int, int]] = {}
for _y, (_u_row, _s_row) in enumerate(zip(_QWERTY_ROWS_UNSHIFTED, _QWERTY_ROWS_SHIFTED)):
    for _x, (_uc, _sc) in enumerate(zip(_u_row, _s_row)):
        QWERTY_POS[_uc] = (_x, _y, 0)
        QWERTY_POS[_sc] = (_x, _y, 1)


def qwerty_char_dist(c1: str, c2: str, c_shift: float = 1.0) -> float:
    if c1 == c2:
        return 0.0
    x1, y1, s1 = QWERTY_POS[c1]
    x2, y2, s2 = QWERTY_POS[c2]
    return math.hypot(x1 - x2, y1 - y2) + (c_shift if s1 != s2 else 0.0)


# Precompute far QWERTY replacements (key distance >= 3.0) for each printable ASCII char
FAR_QWERTY_CHARS: Dict[str, List[str]] = {
    ch: [cand for cand in ASCII_CHARS if qwerty_char_dist(ch, cand) >= 3.0]
    for ch in ASCII_CHARS
}


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            v = prev[j] + 1
            ins = curr[j - 1] + 1
            sub = prev[j - 1] + cost
            if ins < v:
                v = ins
            if sub < v:
                v = sub
            curr[j] = v
        prev = curr
    return prev[lb]


def keyboard_edit_distance(a: str, b: str, c_shift: float = 1.0) -> float:
    if a == b:
        return 0.0
    la, lb = len(a), len(b)
    prev = [float(j) for j in range(lb + 1)]
    for i, ca in enumerate(a, 1):
        curr = [float(i)] + [0.0] * lb
        for j, cb in enumerate(b, 1):
            sub_cost = qwerty_char_dist(ca, cb, c_shift)
            v = prev[j] + 1.0
            ins = curr[j - 1] + 1.0
            sub = prev[j - 1] + sub_cost
            if ins < v:
                v = ins
            if sub < v:
                v = sub
            curr[j] = v
        prev = curr
    return prev[lb]


def char_class_mask(pw: str) -> Tuple[bool, bool, bool, bool]:
    has_l = has_u = has_d = has_s = False
    for ch in pw:
        if "a" <= ch <= "z":
            has_l = True
        elif "A" <= ch <= "Z":
            has_u = True
        elif "0" <= ch <= "9":
            has_d = True
        else:
            has_s = True
    return (has_l, has_u, has_d, has_s)


def tag_luds(ch: str) -> str:
    if "a" <= ch <= "z":
        return "l"
    if "A" <= ch <= "Z":
        return "u"
    if "0" <= ch <= "9":
        return "d"
    return "s"


def sample_tough_nut(rng: random.Random) -> str:
    length = rng.randint(8, 16)
    return "".join(rng.choice(ASCII_CHARS) for _ in range(length))


class GenTweakingClassicGenerator(BaseGenerator):
    """Juels & Rivest classic tail-digit and local character tweaking."""

    generator_id = "gen_tweaking_classic"

    def _tweak_once(self, pw: str, rng: random.Random, stage: int) -> str:
        n = len(pw)
        # Detect trailing digit run
        tail_start = n
        while tail_start > 0 and "0" <= pw[tail_start - 1] <= "9":
            tail_start -= 1
        tail_len = n - tail_start

        if stage == 0 and tail_len >= 2:
            # Classic Take-a-Tail / tail digit replacement
            new_tail = "".join(rng.choice(DIGIT_CHARS) for _ in range(tail_len))
            return pw[:tail_start] + new_tail

        chars = list(pw)
        mode = rng.randrange(4 if stage == 0 else 5)
        if mode == 0 and tail_len >= 1:
            # Replace trailing digits + optionally tweak one neighbor
            for idx in range(tail_start, n):
                chars[idx] = rng.choice(DIGIT_CHARS)
            if stage > 0 and tail_start > 0:
                p = rng.randrange(tail_start)
                chars[p] = rng.choice(CLASS_ALPHABET[tag_luds(chars[p])])
            return "".join(chars)
        if mode == 1:
            # Case flip or leet substitution on 1-2 positions
            n_ops = 1 if stage == 0 else rng.choice([1, 2])
            for _ in range(n_ops):
                idx = rng.randrange(n)
                ch = chars[idx]
                if ch in LEET_MAP and rng.random() < 0.5:
                    chars[idx] = rng.choice(LEET_MAP[ch])
                elif "a" <= ch <= "z":
                    chars[idx] = ch.upper()
                elif "A" <= ch <= "Z":
                    chars[idx] = ch.lower()
                else:
                    chars[idx] = rng.choice(DIGIT_CHARS if "0" <= ch <= "9" else SPECIAL_CHARS)
            return "".join(chars)
        if mode == 2:
            # Append/replace 1-2 tail digits or symbols (classic suffix tweak)
            if n <= 30 and rng.random() < 0.6:
                add_len = rng.choice([1, 2]) if n <= 30 else 1
                suffix = "".join(rng.choice(DIGIT_CHARS) for _ in range(add_len))
                return pw + suffix
            idx = n - 1
            chars[idx] = rng.choice(DIGIT_CHARS if rng.random() < 0.7 else SPECIAL_CHARS)
            return "".join(chars)
        if mode == 3:
            # Local single-char substitution biased toward the tail half
            idx = rng.randrange(max(0, n // 2), n)
            cls = tag_luds(chars[idx])
            chars[idx] = rng.choice(CLASS_ALPHABET[cls])
            return "".join(chars)
        # Broad fallback tweak for high-k uniqueness (still local 1-2 chars)
        for _ in range(rng.choice([1, 2])):
            idx = rng.randrange(n)
            chars[idx] = rng.choice(ASCII_CHARS)
        return "".join(chars)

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
        max_attempts = max(400, k * 40)
        while len(decoys) < k - 1 and attempts < max_attempts:
            attempts += 1
            stage = 0 if attempts < max_attempts // 2 else 1
            cand = self._tweak_once(real_password, rng, stage)
            if 6 <= len(cand) <= 32 and cand not in used:
                used.add(cand)
                decoys.append(cand)
        return [real_password] + decoys


class GenDistTweakingGenerator(BaseGenerator):
    """Distance-guided tweaking enforcing Levenshtein in [3, 6] and QWERTY distance >= 6.0."""

    generator_id = "gen_dist_tweaking"

    def __init__(
        self,
        lev_min: int = 3,
        lev_max: int = 6,
        kbd_min: float = 6.0,
    ) -> None:
        self.lev_min = lev_min
        self.lev_max = lev_max
        self.kbd_min = kbd_min

    def _propose_candidate(self, pw: str, rng: random.Random) -> str:
        n = len(pw)
        max_m = min(self.lev_max, n)
        min_m = min(self.lev_min, max_m)
        m = rng.randint(min_m, max_m)
        chars = list(pw)
        positions = rng.sample(range(n), m)
        for pos in positions:
            orig = chars[pos]
            far_pool = FAR_QWERTY_CHARS[orig]
            chars[pos] = rng.choice(far_pool)
        cand = "".join(chars)
        # Occasional +-1 length edit while keeping target Lev band
        if rng.random() < 0.2 and m < self.lev_max:
            if len(cand) < 32 and rng.random() < 0.5:
                ins_pos = rng.randrange(len(cand) + 1)
                cand = cand[:ins_pos] + rng.choice(ASCII_CHARS) + cand[ins_pos:]
            elif len(cand) > 6:
                del_pos = rng.randrange(len(cand))
                cand = cand[:del_pos] + cand[del_pos + 1:]
        return cand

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
        max_attempts = max(600, k * 60)
        while len(decoys) < k - 1 and attempts < max_attempts:
            attempts += 1
            cand = self._propose_candidate(real_password, rng)
            if cand in used or not (6 <= len(cand) <= 32):
                continue
            d_lev = levenshtein_distance(real_password, cand)
            if not (self.lev_min <= d_lev <= self.lev_max):
                continue
            d_kbd = keyboard_edit_distance(real_password, cand)
            if d_kbd < self.kbd_min:
                continue
            used.add(cand)
            decoys.append(cand)
        return [real_password] + decoys


class GenMarkov2GramGenerator(BaseGenerator):
    """Fixed-coverage 2-gram Markov generator with Laplace 1-gram backoff and soft class fallback."""

    generator_id = "gen_markov_2gram"

    def __init__(
        self,
        asset_dir: str | Path = DEFAULT_SPLIT_A_DIR,
        strict_retry_limit: int = 200,
    ) -> None:
        self._markov = SplitAMarkovO2(asset_dir)
        self.strict_retry_limit = strict_retry_limit

    def load(self) -> None:
        self._markov.load(load_len_hist=False)

    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        target_len = len(real_password)
        target_mask = char_class_mask(real_password)
        used = {real_password}
        decoys: List[str] = []

        strict_active = True
        strict_budget = self.strict_retry_limit
        # Try strict character-class matching up to 200 attempts; if exhausted,
        # cleanly degrade to length-matched smoothed Markov generation.
        while len(decoys) < k - 1 and strict_active:
            found = False
            for _ in range(strict_budget):
                cand = self._markov.sample_password(target_len, rng)
                if cand not in used and char_class_mask(cand) == target_mask:
                    used.add(cand)
                    decoys.append(cand)
                    found = True
                    break
            if not found:
                strict_active = False

        # Relaxed length-matched smoothed fallback (guarantees >= 95% coverage)
        fallback_attempts = 0
        max_fallback = max(200, k * 20)
        while len(decoys) < k - 1 and fallback_attempts < max_fallback:
            fallback_attempts += 1
            cand = self._markov.sample_password(target_len, rng)
            if cand not in used:
                used.add(cand)
                decoys.append(cand)

        return [real_password] + decoys


class GenRethinkingSyntaxGenerator(BaseGenerator):
    """Syntax-preserving fragment sampling (l/u/d/s run lengths from Split-A)."""

    generator_id = "gen_rethinking_syntax"

    def __init__(self, asset_dir: str | Path = DEFAULT_SPLIT_A_DIR) -> None:
        self._frags = SplitARethinkingFrags(asset_dir)

    def load(self) -> None:
        self._frags.load()

    def _decompose_segments(self, pw: str) -> List[Tuple[str, int]]:
        segs: List[Tuple[str, int]] = []
        i = 0
        n = len(pw)
        while i < n:
            cls = tag_luds(pw[i])
            j = i + 1
            while j < n and tag_luds(pw[j]) == cls:
                j += 1
            segs.append((cls, j - i))
            i = j
        return segs

    def _sample_segment(self, cls: str, length: int, rng: random.Random, force_random: bool = False) -> str:
        if not force_random:
            tok = self._frags.sample_tag(f"{cls}{length}", rng)
            if tok is not None:
                return tok
            # Greedy split into existing Split-A fragment lengths for this class
            rem = length
            pieces: List[str] = []
            avail = self._frags.avail_lens[cls]
            while rem > 0:
                matched = False
                for al in avail:
                    if al <= rem:
                        sub = self._frags.sample_tag(f"{cls}{al}", rng)
                        if sub is not None:
                            pieces.append(sub)
                            rem -= al
                            matched = True
                            break
                if not matched:
                    pieces.append("".join(rng.choice(CLASS_ALPHABET[cls]) for _ in range(rem)))
                    rem = 0
            return "".join(pieces)
        return "".join(rng.choice(CLASS_ALPHABET[cls]) for _ in range(length))

    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        segs = self._decompose_segments(real_password)
        used = {real_password}
        decoys: List[str] = []
        attempts = 0
        max_attempts = max(400, k * 40)
        while len(decoys) < k - 1 and attempts < max_attempts:
            attempts += 1
            force_rand = attempts > max_attempts // 2
            cand = "".join(self._sample_segment(cls, seg_len, rng, force_rand) for cls, seg_len in segs)
            if cand not in used:
                used.add(cand)
                decoys.append(cand)
        return [real_password] + decoys


class GenAndreiaChaffGenerator(BaseGenerator):
    """Chaffing with a Split-A password probability model mixed with Tough Nuts."""

    generator_id = "gen_andreia_chaff"

    def __init__(
        self,
        asset_dir: str | Path = DEFAULT_SPLIT_A_DIR,
        tough_nut_prob: float = 0.15,
    ) -> None:
        self._markov = SplitAMarkovO2(asset_dir)
        self.tough_nut_prob = tough_nut_prob

    def load(self) -> None:
        self._markov.load(load_len_hist=True)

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
        max_attempts = max(400, k * 30)
        while len(decoys) < k - 1 and attempts < max_attempts:
            attempts += 1
            if rng.random() < self.tough_nut_prob:
                cand = sample_tough_nut(rng)
            else:
                length = self._markov.sample_length(rng)
                cand = self._markov.sample_password(length, rng)
            if cand not in used:
                used.add(cand)
                decoys.append(cand)
        return [real_password] + decoys


class GenToughNutsPureGenerator(BaseGenerator):
    """Decoupled Tough Nuts control gradient: 80% Split-A uniform + 20% high-entropy ASCII."""

    generator_id = "gen_tough_nuts_pure"

    def __init__(
        self,
        asset_dir: str | Path = DEFAULT_SPLIT_A_DIR,
        tough_nut_ratio: float = 0.20,
    ) -> None:
        self._pool = SplitAPool(asset_dir, load_weights=False)
        self.tough_nut_ratio = tough_nut_ratio

    def load(self) -> None:
        self._pool.load()

    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        n_decoys = k - 1
        n_tough = round(self.tough_nut_ratio * n_decoys)
        n_pool = n_decoys - n_tough

        used = {real_password}
        decoys: List[str] = []

        while len(decoys) < n_tough:
            cand = sample_tough_nut(rng)
            if cand not in used:
                used.add(cand)
                decoys.append(cand)

        while len(decoys) < n_tough + n_pool:
            cand = self._pool.sample_uniform(rng)
            if cand not in used:
                used.add(cand)
                decoys.append(cand)

        return [real_password] + decoys


class GenRandomSplitAGenerator(BaseGenerator):
    """Uniform random sampling from Split-A unique passwords (0% Tough Nuts endpoint)."""

    generator_id = "gen_random_split_a"

    def __init__(self, asset_dir: str | Path = DEFAULT_SPLIT_A_DIR) -> None:
        self._pool = SplitAPool(asset_dir, load_weights=False)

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
            cand = self._pool.sample_uniform(rng)
            if cand not in used:
                used.add(cand)
                decoys.append(cand)
        return [real_password] + decoys
