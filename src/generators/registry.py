from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.generators.controls import (
    CtrlNegRandAsciiGenerator,
    CtrlNegStar1Generator,
    CtrlPosEmpiricalGenerator,
)
from src.generators.seen_generators import (
    GenAndreiaChaffGenerator,
    GenDistTweakingGenerator,
    GenMarkov2GramGenerator,
    GenRandomSplitAGenerator,
    GenRethinkingSyntaxGenerator,
    GenToughNutsPureGenerator,
    GenTweakingClassicGenerator,
)
from src.generators.split_a_assets import DEFAULT_SPLIT_A_DIR
from src.generators.unseen_generators import (
    UnseenErgulerFlatGenerator,
    UnseenHybridAxBGenerator,
    UnseenPCFGGenGenerator,
)
from src.pipeline.harness import BaseGenerator

CORE_CONTROL_IDS: List[str] = [
    "ctrl_pos_empirical",
    "ctrl_neg_star1",
    "ctrl_neg_rand_ascii",
]

CORE_SEEN_IDS: List[str] = [
    "gen_tweaking_classic",
    "gen_dist_tweaking",
    "gen_markov_2gram",
    "gen_rethinking_syntax",
    "gen_andreia_chaff",
    "gen_tough_nuts_pure",
    "gen_random_split_a",
]

CORE_UNSEEN_IDS: List[str] = [
    "unseen_erguler_flat",
    "unseen_pcfg_gen",
    "unseen_hybrid_axb",
]

ALL_CORE_GENERATOR_IDS: List[str] = CORE_CONTROL_IDS + CORE_SEEN_IDS + CORE_UNSEEN_IDS


def build_core_generator(
    generator_id: str,
    accounts: Optional[Iterable[Dict[str, str]]] = None,
    split_a_dir: str | Path = DEFAULT_SPLIT_A_DIR,
) -> BaseGenerator:
    if generator_id == "ctrl_pos_empirical":
        if accounts is None:
            raise ValueError("ctrl_pos_empirical requires accounts pool")
        return CtrlPosEmpiricalGenerator(accounts)
    if generator_id == "ctrl_neg_star1":
        return CtrlNegStar1Generator()
    if generator_id == "ctrl_neg_rand_ascii":
        return CtrlNegRandAsciiGenerator()
    if generator_id == "gen_tweaking_classic":
        return GenTweakingClassicGenerator()
    if generator_id == "gen_dist_tweaking":
        return GenDistTweakingGenerator()
    if generator_id == "gen_markov_2gram":
        return GenMarkov2GramGenerator(split_a_dir)
    if generator_id == "gen_rethinking_syntax":
        return GenRethinkingSyntaxGenerator(split_a_dir)
    if generator_id == "gen_andreia_chaff":
        return GenAndreiaChaffGenerator(split_a_dir)
    if generator_id == "gen_tough_nuts_pure":
        return GenToughNutsPureGenerator(split_a_dir)
    if generator_id == "gen_random_split_a":
        return GenRandomSplitAGenerator(split_a_dir)
    if generator_id == "unseen_erguler_flat":
        return UnseenErgulerFlatGenerator(split_a_dir)
    if generator_id == "unseen_pcfg_gen":
        return UnseenPCFGGenGenerator(split_a_dir)
    if generator_id == "unseen_hybrid_axb":
        return UnseenHybridAxBGenerator(split_a_dir)
    raise KeyError(f"Unknown core generator_id: {generator_id}")
