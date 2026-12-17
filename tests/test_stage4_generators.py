from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pytest

from src.generators.registry import ALL_CORE_GENERATOR_IDS, build_core_generator
from src.generators.seen_generators import (
    GenDistTweakingGenerator,
    GenMarkov2GramGenerator,
    keyboard_edit_distance,
    levenshtein_distance,
)
from src.generators.unseen_generators import (
    UnseenErgulerFlatGenerator,
    UnseenHybridAxBGenerator,
)
from src.pipeline.contract_validator import ContractSpec, STATUS_OK
from src.pipeline.harness import run_generator_batch


def _load_b_calib_sample(limit: int = 40):
    rows = []
    with Path("data/splits/b_calib.jsonl").open("r", encoding="utf-8") as fp:
        for line in fp:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def test_all_13_core_generators_pass_contract_on_b_calib_subset():
    accounts = _load_b_calib_sample(limit=40)
    spec = ContractSpec(k_sweetwords=20)
    for gid in ALL_CORE_GENERATOR_IDS:
        gen = build_core_generator(gid, accounts=accounts)
        summary = run_generator_batch(gen, accounts, seed=101, spec=spec)
        assert summary.total_accounts == 40
        assert summary.coverage >= 0.95, f"{gid} coverage too low: {summary.coverage}"
        assert not summary.low_coverage_flag, f"{gid} flagged LOW_COV"


@pytest.mark.parametrize("k_target", [10, 20, 50])
def test_ofat_k_targets_supported_across_representative_generators(k_target: int):
    accounts = _load_b_calib_sample(limit=15)
    # Include an adversarial 6-char strong password
    accounts.append({"account_id": "edge_strong6", "password": "aZ9!#@", "stratum": "T2_strong_rand"})
    spec = ContractSpec(k_sweetwords=k_target)
    for gid in [
        "gen_tweaking_classic",
        "gen_dist_tweaking",
        "gen_markov_2gram",
        "gen_rethinking_syntax",
        "gen_tough_nuts_pure",
        "unseen_hybrid_axb",
    ]:
        gen = build_core_generator(gid, accounts=accounts)
        summary = run_generator_batch(gen, accounts, seed=202, spec=spec)
        assert summary.coverage == 1.0, f"{gid} failed at k={k_target}: ok={summary.ok_count}/{summary.total_accounts}"


def test_dist_tweaking_enforces_lev_kbd_bounds_and_zero_typo_rate():
    gen = GenDistTweakingGenerator()
    gen.load()
    rng = random.Random(202703)
    test_pws = ["fiona1980", "123456", "aZ9!@#qW", "sunmoon2021", "K9$mP2@xL7!vQ4"]
    for pw in test_pws:
        sw = gen.generate_sweetwords(pw, k=20, rng=rng)
        assert len(sw) == 20
        assert sw[0] == pw
        for decoy in sw[1:]:
            d_lev = levenshtein_distance(pw, decoy)
            d_kbd = keyboard_edit_distance(pw, decoy)
            assert 3 <= d_lev <= 6, f"Lev out of range for {pw} vs {decoy}: {d_lev}"
            assert d_kbd >= 6.0, f"Kbd out of range for {pw} vs {decoy}: {d_kbd}"
            assert d_lev > 1, "ED<=1 typo rate must be strictly 0%"


def test_markov_2gram_high_entropy_strong_password_coverage():
    hard_accounts = [
        {"account_id": f"hard_{i}", "password": pw, "stratum": "T2_strong_rand"}
        for i, pw in enumerate([
            "gH=0:%&ClsgN:Zjz",
            "#_PfA0X=zd9LvDEv",
            "::SxXx07ncUx+k5S",
            "Jxn+YoOc$KG0igF",
            "LjLt_2TrsAP?-DaR",
            "aZ9!@#bY8$%^cX7&",
            "!@#$%^&*()_+-=[]",
            "Q1w2E3r4T5y6U7i8!",
        ])
    ]
    gen = GenMarkov2GramGenerator()
    summary = run_generator_batch(gen, hard_accounts, seed=303, spec=ContractSpec(k_sweetwords=20))
    assert summary.coverage == 1.0
    assert summary.ok_count == len(hard_accounts)


def test_unseen_hybrid_axb_target_cluster_symmetry_no_centroid_bias():
    """
    Verify that real_password P is statistically indistinguishable in intra-cluster
    distance sum from its (b-1)=4 cluster-mates (zero centroid exposure).
    """
    gen = UnseenHybridAxBGenerator(cluster_size_b=5)
    gen.load()
    rng = random.Random(404)
    p_sums = []
    mate_sums = []
    # 200 synthetic trials across varied lengths & character classes
    base_pws = ["fiona1980", "dragon252", "sunmoon2021", "K9$mP2@xL7", "abcdef12"]
    for trial in range(200):
        pw = base_pws[trial % len(base_pws)]
        sw = list(gen.generate_sweetwords(pw, k=20, rng=rng))
        # First 5 elements before harness shuffle are the target cluster [P, w1, w2, w3, w4]
        cluster = sw[:5]
        assert cluster[0] == pw
        assert len(set(cluster)) == 5
        # Compute intra-cluster Levenshtein distance sum for each member
        sums = [
            sum(levenshtein_distance(cluster[i], cluster[j]) for j in range(5) if i != j)
            for i in range(5)
        ]
        p_sums.append(sums[0])
        mate_sums.append(sum(sums[1:]) / 4.0)

    mean_p = float(np.mean(p_sums))
    mean_mate = float(np.mean(mate_sums))
    # Under exact symmetry, E[mean_p - mean_mate] = 0.0; verify within tight tolerance
    assert abs(mean_p - mean_mate) < 0.08, f"Centroid bias detected: P={mean_p:.4f} vs mates={mean_mate:.4f}"


def test_unseen_erguler_flat_uint64_alignment_and_speed():
    gen = UnseenErgulerFlatGenerator()
    gen.load()
    assert gen._pool._offsets is not None
    assert gen._pool._offsets.dtype == np.uint64
    assert gen._pool._cumweights is not None
    assert gen._pool._cumweights.dtype == np.uint64

    accounts = _load_b_calib_sample(limit=200)
    t0 = time.perf_counter()
    summary = run_generator_batch(gen, accounts, seed=505, spec=ContractSpec(k_sweetwords=20))
    elapsed = time.perf_counter() - t0
    assert summary.coverage == 1.0
    # 200 accounts x 19 weighted draws should finish well under 3 seconds on native ext4
    assert elapsed < 3.0, f"Erguler weighted sampling too slow: {elapsed:.2f}s"
