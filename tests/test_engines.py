from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.generators.controls import (
    CtrlNegRandAsciiGenerator,
    CtrlNegStar1Generator,
    CtrlPosEmpiricalGenerator,
)
from src.pipeline.contract_validator import ContractSpec
from src.pipeline.harness import run_generator_batch


DICT_TW = "data/dicts/Dict_TW_Hybrid_500K.tsv"
ASSETS_C = "data/assets/split_c"
TW_LEX = "data/assets/tw_attack_lexicon.json"
LTR_TW = "data/assets/split_c/ltr_weights_tw.json"


def _run_eval(in_jsonl: Path, out_json: Path, extra_args: list[str] | None = None) -> dict:
    cmd = [
        "build/hw_eval_engine",
        "--input", str(in_jsonl),
        "--dict", DICT_TW,
        "--assets", ASSETS_C,
        "--out", str(out_json),
    ] + (extra_args or [])
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def _run_rt(in_jsonl: Path, out_json: Path, extra_args: list[str] | None = None) -> dict:
    cmd = [
        "build/rt_engine",
        "--input", str(in_jsonl),
        "--dict", DICT_TW,
        "--assets", ASSETS_C,
        "--tw-lexicon", TW_LEX,
        "--ltr-weights", LTR_TW,
        "--out", str(out_json),
    ] + (extra_args or [])
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def test_1_deterministic_tie_spreading_uniform(tmp_path: Path):
    # All 20 candidates have identical length (8) and identical charclass (all lowercase) -> D_KS must be 0.0
    in_p = tmp_path / "tie.jsonl"
    words = [f"alpha{chr(97 + i)}{chr(97 + (i * 3) % 26)}z" for i in range(20)]
    row = {
        "account_id": "t1", "stratum": "test", "status": "OK",
        "real_password": words[0], "real_index": 0, "sweetwords": words,
    }
    in_p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    res = _run_eval(in_p, tmp_path / "out.json")
    assert abs(res["D_KS"]["f_length"] - 0.0) < 1e-6
    assert abs(res["D_KS"]["f_charclass"] - 0.0) < 1e-6


def test_2_exact_two_sided_ks_both_tails(tmp_path: Path):
    # Real password strictly longest (rank 20) OR strictly shortest (rank 1) -> D_KS[f_length] == 1 - 1/20 = 0.95
    for mode, real_pw, decoy_len in [("high_tail", "a" * 20, 8), ("low_tail", "a" * 6, 16)]:
        in_p = tmp_path / f"{mode}.jsonl"
        decoys = [f"pw{i:02d}" + "x" * (decoy_len - 4) for i in range(19)]
        sw = [real_pw] + decoys
        row = {
            "account_id": mode, "stratum": "test", "status": "OK",
            "real_password": real_pw, "real_index": 0, "sweetwords": sw,
        }
        in_p.write_text(json.dumps(row) + "\n", encoding="utf-8")
        res = _run_eval(in_p, tmp_path / f"{mode}_out.json")
        assert abs(res["D_KS"]["f_length"] - 0.95) < 1e-6


def test_3_typo_ed1_exact_rates(tmp_path: Path):
    # Account 1: 3 decoys at ED=1; Account 2: 0 decoys at ED=1
    in_p = tmp_path / "typo.jsonl"
    sw1 = ["taipei99", "taipei98", "taipei97", "taipei96"] + [f"zzzzzzzz{i:02d}" for i in range(16)]
    sw2 = ["taipei99"] + [f"zzzzzzzz{i:02d}" for i in range(19)]
    rows = [
        {"account_id": "a1", "stratum": "t", "status": "OK", "real_password": sw1[0], "real_index": 0, "sweetwords": sw1},
        {"account_id": "a2", "stratum": "t", "status": "OK", "real_password": sw2[0], "real_index": 0, "sweetwords": sw2},
    ]
    in_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    res = _run_eval(in_p, tmp_path / "out.json")
    assert abs(res["typo_ed1_acct_rate"] - 0.5) < 1e-6
    assert abs(res["typo_ed1_cand_rate"] - (3.0 / 38.0)) < 1e-6


def test_4_json_escaping_quotes_and_backslashes(tmp_path: Path):
    in_p = tmp_path / "esc.jsonl"
    real_pw = 'p@s"w\\d123'
    decoys = [f'dec"oy\\_{i:02d}' for i in range(19)]
    row = {
        "account_id": "esc1", "stratum": "t", "status": "OK",
        "real_password": real_pw, "real_index": 0, "sweetwords": [real_pw] + decoys,
    }
    in_p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    res = _run_eval(in_p, tmp_path / "out.json")
    assert res["ok_accounts"] == 1


def test_5_ofat_hyperparameters_and_k10_convergence(tmp_path: Path):
    # Verify k=10 star-1 yields exact S_sys_cond = 1/10 = 0.1000 and Markov orders 2/3/4 all execute cleanly
    gen = CtrlNegStar1Generator()
    accs = [{"account_id": f"k10_{i}", "password": f"taiwan{1000+i}", "stratum": "T1"} for i in range(30)]
    spec10 = ContractSpec(k_sweetwords=10)
    in_p = tmp_path / "star1_k10.jsonl"
    run_generator_batch(gen, accs, seed=101, spec=spec10, output_jsonl=in_p)

    for order in (2, 3, 4):
        res = _run_eval(in_p, tmp_path / f"out_o{order}.json", ["--k-target", "10", "--markov-order", str(order)])
        assert abs(res["S_sys_cond"] - 0.1000) < 1e-6
        assert res["bottleneck"] == "f_grp_lev"


def test_6_rt_engine_top1_top3_and_abs_shift(tmp_path: Path):
    gen = CtrlNegStar1Generator()
    accs = [{"account_id": f"rt_{i}", "password": f"dragon{2000+i}!", "stratum": "T1"} for i in range(40)]
    in_p = tmp_path / "star1_rt.jsonl"
    run_generator_batch(gen, accs, seed=101, spec=ContractSpec(), output_jsonl=in_p)

    rt = _run_rt(in_p, tmp_path / "rt_out.json")
    geom = rt["attackers"]["rt_geom"]
    assert geom["Top1"] == 1.0
    assert geom["Top3_secondary"] == 1.0
    assert abs(geom["MeanRank"] - 1.0) < 1e-6
    assert abs(geom["AbsRankShift"] - 9.5) < 1e-6


def test_7_reverse_attack_blind_spot_detection(tmp_path: Path):
    # Real password is rare high-entropy; decoys are ultra-common dictionary passwords -> MeanRank >> 10.5
    common_19 = [
        "123456", "password", "123456789", "iloveyou", "princess", "1234567", "rockyou",
        "12345678", "abc123", "nicole", "daniel", "babygirl", "monkey", "lovely",
        "jessica", "654321", "michael", "ashley", "qwerty",
    ]
    in_p = tmp_path / "rev.jsonl"
    rows = []
    for i in range(25):
        real_pw = f"Xq9!zK#{i:02d}vM$pL"
        rows.append({
            "account_id": f"rev_{i}", "stratum": "T2_strong_rand", "status": "OK",
            "real_password": real_pw, "real_index": 0, "sweetwords": [real_pw] + common_19,
        })
    in_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ev = _run_eval(in_p, tmp_path / "ev.json")
    rt = _run_rt(in_p, tmp_path / "rt.json")
    # One-way Top-1 looks "safe" (0%), yet MeanRank is near 20 and S_sys_cond catches the extreme deviation
    assert rt["attackers"]["rt_dict"]["Top1"] == 0.0
    assert rt["attackers"]["rt_dict"]["MeanRank"] > 15.0
    assert rt["attackers"]["rt_dict"]["AbsRankShift"] > 4.5
    assert ev["S_sys_cond"] <= 0.15


def test_8_stage3_b_calib_theoretical_bounds(tmp_path: Path):
    # S3-4 official acceptance: B_calib (N=400) upper/lower bound calibration
    calib = [json.loads(line) for line in Path("data/splits/b_calib.jsonl").read_text(encoding="utf-8").splitlines()]
    spec = ContractSpec.from_config("config/experiment_config.json")

    # Positive control: S_sys_cond close to 1.0, LTR_full MeanRank near 10.5
    pos_jsonl = tmp_path / "calib_pos.jsonl"
    pos_sum = run_generator_batch(CtrlPosEmpiricalGenerator(calib), calib, seed=101, spec=spec, output_jsonl=pos_jsonl)
    assert pos_sum.coverage == 1.0
    ev_pos = _run_eval(pos_jsonl, tmp_path / "ev_pos.json")
    rt_pos = _run_rt(pos_jsonl, tmp_path / "rt_pos.json")
    assert ev_pos["S_sys_cond"] >= 0.90, f"Positive control S_sys too low: {ev_pos['S_sys_cond']}"
    assert abs(rt_pos["attackers"]["rt_ltr_full"]["MeanRank"] - 10.5) < 0.8

    # Negative star-1 control: exact S_sys_cond = 0.0500, ED<=1 cand_rate = 1.0
    neg_jsonl = tmp_path / "calib_star1.jsonl"
    neg_sum = run_generator_batch(CtrlNegStar1Generator(), calib, seed=101, spec=spec, output_jsonl=neg_jsonl)
    assert neg_sum.coverage == 1.0
    ev_neg = _run_eval(neg_jsonl, tmp_path / "ev_neg.json")
    rt_neg = _run_rt(neg_jsonl, tmp_path / "rt_neg.json")
    assert abs(ev_neg["S_sys_cond"] - 0.0500) < 1e-6
    assert abs(ev_neg["typo_ed1_cand_rate"] - 1.0) < 1e-6
    assert rt_neg["attackers"]["rt_ltr_full"]["Top1"] > 0.90

    # Random ASCII extreme lower bound: high exposure on LTR_full & low S_sys_cond
    rnd_jsonl = tmp_path / "calib_rand.jsonl"
    rnd_sum = run_generator_batch(CtrlNegRandAsciiGenerator(), calib, seed=101, spec=spec, output_jsonl=rnd_jsonl)
    assert rnd_sum.coverage == 1.0
    ev_rnd = _run_eval(rnd_jsonl, tmp_path / "ev_rnd.json")
    rt_rnd = _run_rt(rnd_jsonl, tmp_path / "rt_rnd.json")
    assert ev_rnd["S_sys_cond"] < 0.25
    assert rt_rnd["attackers"]["rt_ltr_full"]["Top1"] > 0.75
