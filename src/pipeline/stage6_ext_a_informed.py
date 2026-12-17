from __future__ import annotations

import json
import random
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata

from src.generators.registry import (
    ALL_CORE_GENERATOR_IDS,
    CORE_CONTROL_IDS,
    CORE_SEEN_IDS,
    CORE_UNSEEN_IDS,
    build_core_generator,
)
from src.pipeline.contract_validator import ContractSpec, STATUS_OK
from src.pipeline.harness import BaseGenerator, run_generator_batch
from src.pipeline.stage5_analyze_core import exact_or_mc_permutation_corr

DICT_TW = "data/dicts/Dict_TW_Hybrid_500K.tsv"
ASSETS_C = "data/assets/split_c"

EXTRA_FEATURE_NAMES = [
    "jaccard_nn1",
    "jaccard_nn4",
    "jaccard_mean",
    "lcp_max",
    "len_match_frac",
    "luds_match_frac",
    "digit_ratio",
    "upper_ratio",
    "special_ratio",
    "tail_digit_len",
]


def _luds_signature(pw: str) -> str:
    out: List[str] = []
    prev = ""
    run = 0
    for ch in pw:
        if "a" <= ch <= "z":
            c = "l"
        elif "A" <= ch <= "Z":
            c = "u"
        elif "0" <= ch <= "9":
            c = "d"
        else:
            c = "s"
        if c == prev:
            run += 1
        else:
            if prev:
                out.append(f"{prev}{run}")
            prev = c
            run = 1
    if prev:
        out.append(f"{prev}{run}")
    return "".join(out)


def _lcp_len(a: str, b: str) -> int:
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def sample_split_c_accounts(
    n_total: int = 3000,
    seed: int = 202703,
    split_c_path: Path = Path("data/splits/split_c_attack.tsv"),
) -> List[Dict[str, str]]:
    """
    Deterministically sample n_total unique passwords strictly from Split C
    (50% frequency-weighted + 50% uniform unique) via reservoir sampling.
    Zero contact with Split A or Split B.
    """
    rng = random.Random(seed)
    n_weighted = n_total // 2
    n_uniform = n_total - n_weighted

    # Weighted reservoir (A-Res: key = U^(1/w), keep top n_weighted) + standard uniform reservoir
    import heapq
    import math

    w_heap: List[Tuple[float, str]] = []
    u_res: List[str] = []
    seen_u = 0

    with split_c_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0].isdigit():
                w = int(parts[0])
                pw = parts[1]
            elif len(parts) >= 2 and parts[1].isdigit():
                pw = parts[0]
                w = int(parts[1])
            else:
                continue
            if not (6 <= len(pw) <= 32):
                continue

            # Weighted A-Res
            u = rng.random()
            if u <= 1e-15:
                u = 1e-15
            key = math.log(u) / float(max(w, 1))
            if len(w_heap) < n_weighted + 400:
                heapq.heappush(w_heap, (key, pw))
            elif key > w_heap[0][0]:
                heapq.heapreplace(w_heap, (key, pw))

            # Uniform reservoir
            seen_u += 1
            if len(u_res) < n_uniform + 400:
                u_res.append(pw)
            else:
                j = rng.randrange(seen_u)
                if j < len(u_res):
                    u_res[j] = pw

    w_heap.sort(reverse=True)
    selected: List[str] = []
    used = set()
    for _, pw in w_heap:
        if pw not in used:
            used.add(pw)
            selected.append(pw)
            if len(selected) >= n_weighted:
                break
    rng.shuffle(u_res)
    for pw in u_res:
        if pw not in used:
            used.add(pw)
            selected.append(pw)
            if len(selected) >= n_total:
                break

    rng.shuffle(selected)
    return [
        {"account_id": f"splitc_{i+1:04d}", "password": pw, "stratum": "split_c"}
        for i, pw in enumerate(selected)
    ]


def _dump_cpp_features(sw_path: Path, k: int = 20) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    """Run hw_eval_engine --dump-features and align strictly with OK sweetword records."""
    ok_records: List[Dict] = []
    with sw_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            rec = json.loads(line)
            if (
                rec.get("status") == STATUS_OK
                and isinstance(rec.get("sweetwords"), list)
                and len(rec["sweetwords"]) == k
                and isinstance(rec.get("real_index"), int)
                and 0 <= rec["real_index"] < k
            ):
                ok_records.append(rec)

    with tempfile.TemporaryDirectory() as td:
        ev_out = Path(td) / "eval.json"
        feat_out = Path(td) / "feats.tsv"
        subprocess.run(
            [
                "build/hw_eval_engine",
                "--input", str(sw_path),
                "--dict", DICT_TW,
                "--assets", ASSETS_C,
                "--k-target", str(k),
                "--out", str(ev_out),
                "--dump-features", str(feat_out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        # Columns: 0=account_id, 1=stratum, 2=is_real, 3..11 = M=9 features
        raw = np.loadtxt(feat_out, delimiter="\t", skiprows=1, usecols=tuple(range(2, 12)), dtype=np.float64)

    n_ok = len(ok_records)
    assert raw.shape == (n_ok * k, 10), f"Feature alignment mismatch: {raw.shape} vs {(n_ok * k, 10)}"
    y = raw[:, 0].astype(np.int32)
    X_m9 = raw[:, 1:]
    return X_m9, y, ok_records


def build_whitebox_feature_matrix(sw_path: Path, k: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build 46-dimensional white-box feature matrix per candidate:
      - 9 raw M=9 features
      - 9 within-group Z-scores
      - 9 within-group percentile ranks
      - 9 within-group median deviations
      - 10 non-M9 structural / sub-cluster / lexical features
    """
    X_m9, y, ok_records = _dump_cpp_features(sw_path, k=k)
    n_ok = len(ok_records)
    G = X_m9.reshape(n_ok, k, 9)

    # Vectorized within-group Z-score, rank, and median deviation
    means = G.mean(axis=1, keepdims=True)
    stds = G.std(axis=1, keepdims=True)
    Z = (G - means) / np.where(stds > 1e-12, stds, 1.0)
    meds = np.median(G, axis=1, keepdims=True)
    D_med = G - meds

    R = np.empty_like(G)
    for j in range(9):
        vals = G[:, :, j]
        less = (vals[:, :, None] > vals[:, None, :]).sum(axis=2)
        le = (vals[:, :, None] >= vals[:, None, :]).sum(axis=2)
        R[:, :, j] = 0.5 * (less + le + 1.0) / float(k)

    # 10 extra white-box structural / sub-cluster features
    extra = np.zeros((n_ok, k, len(EXTRA_FEATURE_NAMES)), dtype=np.float64)
    inv_km1 = 1.0 / float(max(k - 1, 1))

    for g_idx, rec in enumerate(ok_records):
        sw: List[str] = rec["sweetwords"]
        lens = [len(w) for w in sw]
        len_cnt = Counter(lens)
        sigs = [_luds_signature(w) for w in sw]
        sig_cnt = Counter(sigs)
        bigrams = [frozenset(w[t : t + 2] for t in range(len(w) - 1)) for w in sw]

        # Pairwise bigram Jaccard & LCP
        jacc = [[0.0] * k for _ in range(k)]
        lcp_max = [0] * k
        for i in range(k):
            bi = bigrams[i]
            wi = sw[i]
            for j in range(i + 1, k):
                bj = bigrams[j]
                union = len(bi | bj)
                jv = (len(bi & bj) / float(union)) if union > 0 else 0.0
                jacc[i][j] = jv
                jacc[j][i] = jv
                lp = _lcp_len(wi, sw[j])
                if lp > lcp_max[i]:
                    lcp_max[i] = lp
                if lp > lcp_max[j]:
                    lcp_max[j] = lp

        for i, w in enumerate(sw):
            n_w = float(len(w))
            row_j = sorted((jacc[i][j] for j in range(k) if j != i), reverse=True)
            j_nn1 = row_j[0] if len(row_j) >= 1 else 0.0
            j_nn4 = row_j[3] if len(row_j) >= 4 else (row_j[-1] if row_j else 0.0)
            j_mean = sum(row_j) * inv_km1

            n_dig = sum(1 for c in w if "0" <= c <= "9")
            n_up = sum(1 for c in w if "A" <= c <= "Z")
            n_sp = sum(1 for c in w if not ("a" <= c <= "z" or "A" <= c <= "Z" or "0" <= c <= "9"))
            t_dig = 0
            for c in reversed(w):
                if "0" <= c <= "9":
                    t_dig += 1
                else:
                    break

            extra[g_idx, i, 0] = j_nn1
            extra[g_idx, i, 1] = j_nn4
            extra[g_idx, i, 2] = j_mean
            extra[g_idx, i, 3] = float(lcp_max[i]) / n_w
            extra[g_idx, i, 4] = float(len_cnt[lens[i]] - 1) * inv_km1
            extra[g_idx, i, 5] = float(sig_cnt[sigs[i]] - 1) * inv_km1
            extra[g_idx, i, 6] = float(n_dig) / n_w
            extra[g_idx, i, 7] = float(n_up) / n_w
            extra[g_idx, i, 8] = float(n_sp) / n_w
            extra[g_idx, i, 9] = float(t_dig)

    X_full = np.concatenate(
        [
            G.reshape(n_ok * k, 9),
            Z.reshape(n_ok * k, 9),
            R.reshape(n_ok * k, 9),
            D_med.reshape(n_ok * k, 9),
            extra.reshape(n_ok * k, len(EXTRA_FEATURE_NAMES)),
        ],
        axis=1,
    )
    return X_full, y


def _extract_worker(args: Tuple[str, int]) -> Tuple[str, np.ndarray, np.ndarray]:
    sw_path_str, k = args
    X, y = build_whitebox_feature_matrix(Path(sw_path_str), k=k)
    return sw_path_str, X, y


def evaluate_scores_grouped(scores: np.ndarray, y: np.ndarray, k: int = 20) -> Dict[str, float]:
    """Evaluate ranking metrics across N accounts (group size k) using exact tie-aware ranking."""
    n_groups = len(y) // k
    S = scores.reshape(n_groups, k)
    Y = y.reshape(n_groups, k)

    top1 = 0
    top3 = 0
    sum_rr = 0.0
    sum_rank = 0.0
    center = (k + 1) / 2.0

    for i in range(n_groups):
        # Sweetwords are already uniformly shuffled; mergesort gives deterministic unbiased tie-break
        order = np.argsort(-S[i], kind="mergesort")
        real_pos = int(np.flatnonzero(Y[i])[0])
        rank1 = int(np.flatnonzero(order == real_pos)[0]) + 1
        if rank1 == 1:
            top1 += 1
        if rank1 <= 3:
            top3 += 1
        sum_rr += 1.0 / float(rank1)
        sum_rank += float(rank1)

    mean_rank = sum_rank / float(n_groups)
    return {
        "n_accounts": float(n_groups),
        "Top1": top1 / float(n_groups),
        "Top3": top3 / float(n_groups),
        "MRR": sum_rr / float(n_groups),
        "MeanRank": mean_rank,
        "AbsRankShift": abs(mean_rank - center),
    }


def train_and_eval_informed_attacker(
    generator: BaseGenerator,
    split_c_accounts: List[Dict[str, str]],
    test_sw_paths: List[Path],
    spec: ContractSpec,
    train_seed: int = 9001,
    n_jobs: int = 4,
) -> Dict[str, object]:
    """
    Reusable strict 3-way isolated white-box attacker (`rt_informed`):
      Split A (generator) -> Split C (3,000 accounts, 2,500 train / 500 val) -> LightGBM -> B_test_unique.
    """
    k = spec.k_sweetwords
    t0 = time.perf_counter()

    # 1. Generate Split-C training sweetwords & extract 46 features
    with tempfile.TemporaryDirectory() as td:
        sc_sw_path = Path(td) / f"{generator.generator_id}_splitc.jsonl"
        sc_batch = run_generator_batch(generator, split_c_accounts, seed=train_seed, spec=spec, output_jsonl=sc_sw_path)
        X_c, y_c = build_whitebox_feature_matrix(sc_sw_path, k=k)

    n_c_groups = len(y_c) // k
    n_val_groups = max(100, n_c_groups // 6)  # ~500 validation accounts
    n_tr_groups = n_c_groups - n_val_groups

    X_tr, y_tr = X_c[: n_tr_groups * k], y_c[: n_tr_groups * k]
    X_va, y_va = X_c[n_tr_groups * k :], y_c[n_tr_groups * k :]

    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtrain)
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 30,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "seed": 202703,
        "num_threads": n_jobs,
        "verbose": -1,
    }
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=250,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )
    best_iter = int(booster.best_iteration or 250)

    # Top feature importances (gain)
    m9_names = ["f_dict", "f_nn_lev", "f_nn_kbd", "f_grp_lev", "f_markov", "f_pcfg", "f_entropy", "f_charclass", "f_length"]
    feat_names = (
        [f"raw_{f}" for f in m9_names]
        + [f"z_{f}" for f in m9_names]
        + [f"rank_{f}" for f in m9_names]
        + [f"dmed_{f}" for f in m9_names]
        + EXTRA_FEATURE_NAMES
    )
    gains = booster.feature_importance(importance_type="gain")
    top_idx = np.argsort(-gains)[:6]
    top_feats = [
        {"feature": feat_names[i], "gain": round(float(gains[i]), 2)}
        for i in top_idx
    ]

    # 2. Extract features and score across all provided B_test_unique seed JSONLs in parallel
    seed_metrics: List[Dict[str, float]] = []
    tasks = [(str(p), k) for p in test_sw_paths]
    if len(tasks) > 1 and n_jobs > 1:
        with ProcessPoolExecutor(max_workers=min(n_jobs, len(tasks))) as ex:
            for _, X_te, y_te in ex.map(_extract_worker, tasks):
                probs = booster.predict(X_te, num_iteration=best_iter)
                seed_metrics.append(evaluate_scores_grouped(probs, y_te, k=k))
    else:
        for p_str, _ in tasks:
            X_te, y_te = build_whitebox_feature_matrix(Path(p_str), k=k)
            probs = booster.predict(X_te, num_iteration=best_iter)
            seed_metrics.append(evaluate_scores_grouped(probs, y_te, k=k))

    elapsed = time.perf_counter() - t0
    agg = {
        "Top1": round(float(np.mean([m["Top1"] for m in seed_metrics])), 6),
        "Top1_sd": round(float(np.std([m["Top1"] for m in seed_metrics], ddof=1)) if len(seed_metrics) > 1 else 0.0, 6),
        "Top3": round(float(np.mean([m["Top3"] for m in seed_metrics])), 6),
        "MRR": round(float(np.mean([m["MRR"] for m in seed_metrics])), 6),
        "MeanRank": round(float(np.mean([m["MeanRank"] for m in seed_metrics])), 6),
        "AbsRankShift": round(float(np.mean([m["AbsRankShift"] for m in seed_metrics])), 6),
        "split_c_ok_accounts": int(n_c_groups),
        "split_c_coverage": round(sc_batch.coverage, 4),
        "lgbm_best_iter": best_iter,
        "top_features_gain": top_feats,
        "elapsed_sec": round(elapsed, 2),
    }
    return agg


def main() -> None:
    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    seeds: List[int] = cfg["seeds"]["eval_seeds"]
    perm_iters = int(cfg["statistics"]["permutation_iters"])
    spec = ContractSpec.from_config("config/experiment_config.json")

    stage5_report = json.loads(Path("runs/analysis/stage5_core_report.json").read_text(encoding="utf-8"))
    gen_sum_tw = stage5_report["generator_summary"]["tw"]

    print("[Ext-A] Sampling 3,000 strict Split-C training accounts (zero Split-B overlap) ...", flush=True)
    split_c_accounts = sample_split_c_accounts(n_total=3000, seed=202703)

    # Sanity-check zero overlap with B_test_unique
    b_test_pws = {
        json.loads(ln)["password"]
        for ln in Path("data/splits/b_test_unique.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    overlap = sum(1 for a in split_c_accounts if a["password"] in b_test_pws)
    assert overlap == 0, f"DATA LEAKAGE DETECTED: {overlap} Split-C passwords in B_test_unique!"
    print(f"[Ext-A] Split-C isolation check PASSED (overlap with B_test_unique = {overlap}).", flush=True)

    run_dir = Path("runs/stage5_core_unique")
    informed_results: Dict[str, Dict] = {}

    for gid in ALL_CORE_GENERATOR_IDS:
        gen = build_core_generator(gid, accounts=split_c_accounts)
        sw_paths = [run_dir / gid / "sweetwords" / f"s{s}.jsonl" for s in seeds]
        res = train_and_eval_informed_attacker(gen, split_c_accounts, sw_paths, spec=spec, n_jobs=4)

        ltr_full = gen_sum_tw[gid]["attackers"]["rt_ltr_full"]
        res["S_sys_cond"] = gen_sum_tw[gid]["S_sys_cond_mean"]
        res["role"] = gen_sum_tw[gid]["role"]
        res["ltr_full_Top1"] = ltr_full["Top1"]
        res["ltr_full_AbsRankShift"] = ltr_full["AbsRankShift"]
        res["whitebox_Top1_gap"] = round(res["Top1"] - ltr_full["Top1"], 6)
        res["whitebox_Shift_gap"] = round(res["AbsRankShift"] - ltr_full["AbsRankShift"], 6)
        informed_results[gid] = res
        print(
            f"[Ext-A] {gid:<24} S_sys={res['S_sys_cond']:.4f} | "
            f"LTR Top1={ltr_full['Top1']*100:5.2f}% -> WhiteBox Top1={res['Top1']*100:6.2f}% "
            f"(|Shift|={res['AbsRankShift']:.2f}, iter={res['lgbm_best_iter']}, {res['elapsed_sec']:.1f}s)",
            flush=True,
        )

    # Cross-Mechanism Predictive Validity (H6-A): Dual-reported across subsets
    real_10 = CORE_SEEN_IDS + CORE_UNSEEN_IDS
    subsets = {
        "all_13": ALL_CORE_GENERATOR_IDS,
        "all_12_excl_rand_ascii": [g for g in ALL_CORE_GENERATOR_IDS if g != "ctrl_neg_rand_ascii"],
        "real_10_no_ctrl": real_10,
    }
    h6a_corr: Dict[str, Dict] = {}
    for sub_name, gids in subsets.items():
        x_s = np.array([informed_results[g]["S_sys_cond"] for g in gids], dtype=np.float64)
        sub_out = {}
        for metric in ["Top1", "MRR", "AbsRankShift"]:
            y_m = np.array([informed_results[g][metric] for g in gids], dtype=np.float64)
            sub_out[f"rt_informed_{metric}"] = exact_or_mc_permutation_corr(x_s, y_m, n_iters=perm_iters)
        h6a_corr[sub_name] = sub_out

    # Residual blind-spot ranking on real_10 (linear fit of rt_informed Top1 & AbsRankShift on S_sys_cond)
    x_r10 = np.array([informed_results[g]["S_sys_cond"] for g in real_10])
    y_r10_t1 = np.array([informed_results[g]["Top1"] for g in real_10])
    y_r10_sh = np.array([informed_results[g]["AbsRankShift"] for g in real_10])
    sl_t1, ic_t1 = np.polyfit(x_r10, y_r10_t1, 1)
    sl_sh, ic_sh = np.polyfit(x_r10, y_r10_sh, 1)

    residuals = []
    for g in real_10:
        s_val = informed_results[g]["S_sys_cond"]
        obs_t1 = informed_results[g]["Top1"]
        pred_t1 = float(sl_t1 * s_val + ic_t1)
        obs_sh = informed_results[g]["AbsRankShift"]
        pred_sh = float(sl_sh * s_val + ic_sh)
        residuals.append({
            "generator_id": g,
            "S_sys_cond": s_val,
            "obs_wb_Top1": obs_t1,
            "pred_wb_Top1": round(pred_t1, 4),
            "residual_Top1_obs_minus_pred": round(obs_t1 - pred_t1, 4),
            "obs_wb_Shift": obs_sh,
            "pred_wb_Shift": round(pred_sh, 4),
            "residual_Shift_obs_minus_pred": round(obs_sh - pred_sh, 4),
            "top_driver": informed_results[g]["top_features_gain"][0]["feature"],
        })
    residuals.sort(key=lambda d: d["residual_Top1_obs_minus_pred"], reverse=True)

    out_dir = Path("runs/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "stage": "stage6_ext_a_h6a",
        "isolation": {
            "split_c_train_accounts": 2500,
            "split_c_val_accounts": 500,
            "overlap_with_b_test_unique": 0,
            "eval_benchmark": "B_test_unique (N=2,000 x 10 seeds)",
            "n_features": 46,
        },
        "per_generator": informed_results,
        "h6a_cross_mechanism_validity": h6a_corr,
        "residual_blind_spots_real10": residuals,
    }
    json_path = out_dir / "stage6_ext_a_informed.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Markdown report
    ranked = sorted(ALL_CORE_GENERATOR_IDS, key=lambda g: informed_results[g]["S_sys_cond"], reverse=True)
    md = [
        "# Stage 6 Ext-A (H6-A): White-Box Algorithm-Aware Upper Bound (`rt_informed`, LightGBM)",
        "",
        "Strict 3-way isolation: Split-A generators -> 3,000 Split-C accounts (2,500 train / 500 val, 0 overlap with Split B) -> 46-dim LightGBM -> `B_test_unique` (2,000 accounts × 10 seeds).",
        "",
        "## 1. General Red Team (`rt_ltr_full`) vs. White-Box Informed Attacker (`rt_informed`)",
        "",
        "| Role | Generator | S_sys_cond | LTR_full Top1 | **WhiteBox Top1** | Top1 Gap | LTR \\|Shift\\| | **WhiteBox \\|Shift\\|** | Top WhiteBox Driver |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for g in ranked:
        r = informed_results[g]
        note = " *(Extreme Rand Bound)*" if g == "ctrl_neg_rand_ascii" else ""
        md.append(
            f"| {r['role']} | `{g}`{note} | {r['S_sys_cond']:.4f} | {r['ltr_full_Top1']*100:.2f}% | "
            f"**{r['Top1']*100:.2f}%** | {r['whitebox_Top1_gap']*100:+.2f}% | "
            f"{r['ltr_full_AbsRankShift']:.2f} | **{r['AbsRankShift']:.2f}** | "
            f"`{r['top_features_gain'][0]['feature']}` |"
        )

    md.extend([
        "",
        "## 2. H6-A Cross-Mechanism Predictive Validity (`S_sys_cond` vs. `rt_informed`)",
        "",
        "| Subset | n | Target Metric | Spearman rho | Perm p (rho) | Kendall tau | Perm p (tau) | Aux Boot 95% CI |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sub_name in ["all_13", "all_12_excl_rand_ascii", "real_10_no_ctrl"]:
        for mkey in ["rt_informed_Top1", "rt_informed_MRR", "rt_informed_AbsRankShift"]:
            c = h6a_corr[sub_name][mkey]
            md.append(
                f"| `{sub_name}` | {c['n_generators']} | `{mkey}` | **{c['spearman_rho']:.4f}** | "
                f"{c['perm_p_rho_2tail']:.5f} | {c['kendall_tau']:.4f} | {c['perm_p_tau_2tail']:.5f} | "
                f"{c['aux_boot_rho_ci95']} |"
            )

    md.extend([
        "",
        "## 3. Residual Blind-Spot Analysis (`real_10_no_ctrl`, Positive Residual = More Vulnerable Under White-Box Than `S_sys_cond` Predicts)",
        "",
        "| Generator | S_sys_cond | Obs WB Top1 | Pred WB Top1 | Residual (Obs-Pred) | Top WhiteBox Driver |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for row in residuals:
        md.append(
            f"| `{row['generator_id']}` | {row['S_sys_cond']:.4f} | {row['obs_wb_Top1']*100:.2f}% | "
            f"{row['pred_wb_Top1']*100:.2f}% | **{row['residual_Top1_obs_minus_pred']*100:+.2f}%** | `{row['top_driver']}` |"
        )

    md_path = out_dir / "stage6_ext_a_informed.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[Ext-A] Saved -> {json_path} and {md_path}")


if __name__ == "__main__":
    main()
