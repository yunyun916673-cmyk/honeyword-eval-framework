from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np

from src.pipeline.contract_validator import (
    ContractSpec,
    STATUS_OK,
    summarize_batch,
    validate_account_output,
)
from src.pipeline.stage5_level2 import (
    evaluate_cross_site_intersection,
    evaluate_single_site_breach,
    load_jsonl,
    mean_dicts,
)
from src.pipeline.stage6_ext_a_informed import (
    ASSETS_C,
    EXTRA_FEATURE_NAMES,
    build_whitebox_feature_matrix,
    evaluate_scores_grouped,
    sample_split_c_accounts,
)

DICT_PATHS = {
    "tw": "data/dicts/Dict_TW_Hybrid_500K.tsv",
    "intl": "data/dicts/Dict_INTL_500K.tsv",
}
LTR_PATHS = {
    "tw": "data/assets/split_c/ltr_weights_tw.json",
    "intl": "data/assets/split_c/ltr_weights_intl.json",
}


def run_bees_and_validate(
    accounts_jsonl: Path,
    validated_out_jsonl: Path,
    seed: int,
    spec: ContractSpec,
    pop: int = 40,
    iters: int = 50,
    threads: int = 4,
) -> Dict[str, object]:
    """Invoke C++ adv_bees_opt and enforce Python ContractValidator + deterministic shuffle."""
    with tempfile.TemporaryDirectory() as td:
        raw_out = Path(td) / f"bees_raw_s{seed}.jsonl"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "build/adv_bees_opt",
                "--input", str(accounts_jsonl),
                "--out", str(raw_out),
                "--split-a", "data/assets/split_a",
                "--seed", str(seed),
                "--k-target", str(spec.k_sweetwords),
                "--pop", str(pop),
                "--iters", str(iters),
                "--threads", str(threads),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0

        t_load_ms = 0.0
        t_gen_ms = wall_ms
        for tok in proc.stderr.strip().split():
            if tok.startswith("t_load_ms="):
                t_load_ms = float(tok.split("=")[1])
            elif tok.startswith("t_gen_ms="):
                t_gen_ms = float(tok.split("=")[1])

        raw_rows = load_jsonl(raw_out)
        val_results = []
        validated_out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        per_acct_ms = t_gen_ms / float(max(len(raw_rows), 1))

        with validated_out_jsonl.open("w", encoding="utf-8") as fp:
            for row in raw_rows:
                res = validate_account_output(
                    account_id=str(row["account_id"]),
                    real_password=str(row["real_password"]),
                    candidates=row["candidates"],
                    seed=seed,
                    spec=spec,
                    t_gen_ms=per_acct_ms,
                    peak_rss_mb=0.0,
                )
                val_results.append(res)
                out_row = {
                    "account_id": str(row["account_id"]),
                    "stratum": row.get("stratum", ""),
                    "status": res.status,
                    "real_password": str(row["real_password"]),
                    "real_index": res.real_index,
                    "sweetwords": res.sweetwords,
                    "t_gen_ms": round(per_acct_ms, 4),
                    "reason": res.reason if res.status != STATUS_OK else "",
                }
                fp.write(json.dumps(out_row, ensure_ascii=False) + "\n")

        summary = summarize_batch(
            generator_id="adv_bees_opt",
            seed=seed,
            t_load_ms=t_load_ms,
            results=val_results,
            spec=spec,
        )
        return {
            "seed": seed,
            "total_accounts": summary.total_accounts,
            "ok_count": summary.ok_count,
            "coverage": round(summary.coverage, 6),
            "low_coverage_flag": summary.low_coverage_flag,
            "t_load_ms": round(t_load_ms, 2),
            "total_t_gen_ms": round(t_gen_ms, 2),
            "wall_ms": round(wall_ms, 2),
        }


def _extract_worker(args: Tuple[str, int]) -> Tuple[str, np.ndarray, np.ndarray]:
    sw_path_str, k = args
    X, y = build_whitebox_feature_matrix(Path(sw_path_str), k=k)
    return sw_path_str, X, y


def main() -> None:
    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    seeds: List[int] = cfg["seeds"]["eval_seeds"]
    k = int(cfg["data_spec"]["k_sweetwords"])
    pop = int(cfg["extension_gates"]["ext_b_bees_pop"])
    iters = int(cfg["extension_gates"]["ext_b_bees_iters"])
    m_feats: List[str] = cfg["diagnostic_engine"]["features_m9"]
    spec = ContractSpec.from_config("config/experiment_config.json")

    b_test_path = Path("data/splits/b_test_unique.jsonl")
    run_dir = Path("runs/stage6_ext_b_bees")
    sw_dir = run_dir / "sweetwords"
    sw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate & validate across all 10 seeds of B_test_unique + run frozen C++ engines
    tels = []
    evals: Dict[str, List[Dict]] = {"tw": [], "intl": []}
    rts: Dict[str, List[Dict]] = {"tw": [], "intl": []}

    print(f"[Ext-B] Running adv_bees_opt (pop={pop}, iters={iters}) across 10 seeds of B_test_unique ...", flush=True)
    for s in seeds:
        sw_path = sw_dir / f"s{s}.jsonl"
        tel = run_bees_and_validate(b_test_path, sw_path, seed=s, spec=spec, pop=pop, iters=iters, threads=4)
        tels.append(tel)

        for dk in ["tw", "intl"]:
            ev_path = run_dir / f"s{s}_{dk}_eval.json"
            rt_path = run_dir / f"s{s}_{dk}_rt.json"
            subprocess.run([
                "build/hw_eval_engine",
                "--input", str(sw_path),
                "--dict", DICT_PATHS[dk],
                "--assets", ASSETS_C,
                "--k-target", str(k),
                "--out", str(ev_path),
            ], check=True)
            subprocess.run([
                "build/rt_engine",
                "--input", str(sw_path),
                "--dict", DICT_PATHS[dk],
                "--assets", ASSETS_C,
                "--tw-lexicon", "data/assets/tw_attack_lexicon.json",
                "--ltr-weights", LTR_PATHS[dk],
                "--k-target", str(k),
                "--out", str(rt_path),
            ], check=True)
            evals[dk].append(json.loads(ev_path.read_text(encoding="utf-8")))
            rts[dk].append(json.loads(rt_path.read_text(encoding="utf-8")))
        print(
            f"[Ext-B] seed={s} Cov={tel['coverage']*100:.1f}% "
            f"S_sys(TW)={evals['tw'][-1]['S_sys_cond']:.4f} ({evals['tw'][-1]['bottleneck']}) "
            f"LTR_full Top1={rts['tw'][-1]['attackers']['rt_ltr_full']['Top1']*100:.2f}% "
            f"T_gen={tel['total_t_gen_ms']:.0f}ms",
            flush=True,
        )

    # 2. Strict 3-way isolated White-Box rt_informed (identical protocol to Ext-A)
    print("[Ext-B] Training white-box rt_informed (3,000 Split-C accounts -> 46-dim LightGBM) ...", flush=True)
    split_c_accounts = sample_split_c_accounts(n_total=3000, seed=202703)
    with tempfile.TemporaryDirectory() as td:
        sc_in = Path(td) / "split_c_3000.jsonl"
        sc_sw = Path(td) / "bees_split_c_sw.jsonl"
        with sc_in.open("w", encoding="utf-8") as fp:
            for a in split_c_accounts:
                fp.write(json.dumps(a, ensure_ascii=False) + "\n")
        sc_tel = run_bees_and_validate(sc_in, sc_sw, seed=9001, spec=spec, pop=pop, iters=iters, threads=4)
        X_c, y_c = build_whitebox_feature_matrix(sc_sw, k=k)

    n_c_groups = len(y_c) // k
    n_val_groups = max(100, n_c_groups // 6)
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
        "num_threads": 4,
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

    feat_names = (
        [f"raw_{f}" for f in m_feats]
        + [f"z_{f}" for f in m_feats]
        + [f"rank_{f}" for f in m_feats]
        + [f"dmed_{f}" for f in m_feats]
        + EXTRA_FEATURE_NAMES
    )
    gains = booster.feature_importance(importance_type="gain")
    top_idx = np.argsort(-gains)[:8]
    top_feats = [{"feature": feat_names[i], "gain": round(float(gains[i]), 2)} for i in top_idx]

    tasks = [(str(sw_dir / f"s{s}.jsonl"), k) for s in seeds]
    wb_seed_metrics = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for _, X_te, y_te in ex.map(_extract_worker, tasks):
            probs = booster.predict(X_te, num_iteration=best_iter)
            wb_seed_metrics.append(evaluate_scores_grouped(probs, y_te, k=k))

    wb_agg = {
        "Top1": round(float(np.mean([m["Top1"] for m in wb_seed_metrics])), 6),
        "Top1_sd": round(float(np.std([m["Top1"] for m in wb_seed_metrics], ddof=1)), 6),
        "Top3": round(float(np.mean([m["Top3"] for m in wb_seed_metrics])), 6),
        "MRR": round(float(np.mean([m["MRR"] for m in wb_seed_metrics])), 6),
        "MeanRank": round(float(np.mean([m["MeanRank"] for m in wb_seed_metrics])), 6),
        "AbsRankShift": round(float(np.mean([m["AbsRankShift"] for m in wb_seed_metrics])), 6),
        "lgbm_best_iter": best_iter,
        "split_c_coverage": sc_tel["coverage"],
        "top_features_gain": top_feats,
    }

    # 3. Level 2 single-site (Unique) & cross-site intersection
    recs_by_seed = {s: load_jsonl(sw_dir / f"s{s}.jsonl") for s in seeds}
    l2_single = mean_dicts([evaluate_single_site_breach(recs_by_seed[s], k=k) for s in seeds])
    m_groups = {
        2: [(seeds[0], seeds[1]), (seeds[2], seeds[3]), (seeds[4], seeds[5]), (seeds[6], seeds[7]), (seeds[8], seeds[9])],
        3: [(seeds[0], seeds[1], seeds[2]), (seeds[3], seeds[4], seeds[5]), (seeds[6], seeds[7], seeds[8])],
        5: [(seeds[0], seeds[1], seeds[2], seeds[3], seeds[4]), (seeds[5], seeds[6], seeds[7], seeds[8], seeds[9])],
    }
    l2_cross = {
        f"m={m}": mean_dicts([evaluate_cross_site_intersection([recs_by_seed[s] for s in grp], k=k) for grp in grps])
        for m, grps in m_groups.items()
    }

    # 4. Aggregate TW diagnostic & red-team summary + compare against Ext-A linear trend
    ext_a = json.loads(Path("runs/analysis/stage6_ext_a_informed.json").read_text(encoding="utf-8"))
    real10_ids = [r["generator_id"] for r in ext_a["residual_blind_spots_real10"]]
    x_r10 = np.array([ext_a["per_generator"][g]["S_sys_cond"] for g in real10_ids])
    y_r10 = np.array([ext_a["per_generator"][g]["Top1"] for g in real10_ids])
    sl_t1, ic_t1 = np.polyfit(x_r10, y_r10, 1)

    s_sys_tw = float(np.mean([e["S_sys_cond"] for e in evals["tw"]]))
    s_sys_sd = float(np.std([e["S_sys_cond"] for e in evals["tw"]], ddof=1))
    pred_wb_top1 = float(sl_t1 * s_sys_tw + ic_t1)
    adv_residual_top1 = wb_agg["Top1"] - pred_wb_top1

    bns = Counter(e["bottleneck"] for e in evals["tw"])
    top_bn, top_bn_cnt = bns.most_common(1)[0]
    d_ks_tw = {fn: round(float(np.mean([e["D_KS"][fn] for e in evals["tw"]])), 6) for fn in m_feats}
    atk_tw = {
        an: {
            "Top1": round(float(np.mean([r["attackers"][an]["Top1"] for r in rts["tw"]])), 6),
            "MeanRank": round(float(np.mean([r["attackers"][an]["MeanRank"] for r in rts["tw"]])), 6),
            "AbsRankShift": round(float(np.mean([r["attackers"][an]["AbsRankShift"] for r in rts["tw"]])), 6),
        }
        for an in rts["tw"][0]["attackers"].keys()
    }

    report = {
        "stage": "stage6_ext_b_h6b",
        "generator_id": "adv_bees_opt",
        "role": "Adversarial Stress Test (Excluded from H1/H4)",
        "budget": {"pop": pop, "iters": iters, "candidate_pool": 80, "split_a_only": True},
        "telemetry": {
            "coverage_mean": round(float(np.mean([t["coverage"] for t in tels])), 6),
            "t_load_ms_mean": round(float(np.mean([t["t_load_ms"] for t in tels])), 2),
            "t_gen_ms_mean": round(float(np.mean([t["total_t_gen_ms"] for t in tels])), 2),
        },
        "diagnostic_tw": {
            "S_sys_cond_mean": round(s_sys_tw, 6),
            "S_sys_cond_sd": round(s_sys_sd, 6),
            "bottleneck": f"{top_bn} ({top_bn_cnt}/{len(seeds)})",
            "D_KS": d_ks_tw,
            "typo_ed1_cand_rate": round(float(np.mean([e["typo_ed1_cand_rate"] for e in evals["tw"]])), 6),
            "typo_ed1_acct_rate": round(float(np.mean([e["typo_ed1_acct_rate"] for e in evals["tw"]])), 6),
        },
        "red_team_general_tw": atk_tw,
        "whitebox_rt_informed": wb_agg,
        "adversarial_evasion_audit": {
            "observed_S_sys_cond": round(s_sys_tw, 4),
            "predicted_wb_Top1_from_real10_trend": round(pred_wb_top1, 4),
            "observed_wb_Top1": round(wb_agg["Top1"], 4),
            "evasion_residual_obs_minus_pred": round(adv_residual_top1, 4),
            "evasion_gap_wb_minus_ltr_full": round(wb_agg["Top1"] - atk_tw["rt_ltr_full"]["Top1"], 4),
        },
        "level2_unique": {
            "single_site": l2_single,
            "cross_site": l2_cross,
        },
    }

    out_dir = Path("runs/analysis")
    json_path = out_dir / "stage6_ext_b_bees.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Stage 6 Ext-B (H6-B): Adversarial Stress Test Against `M = 9` (`adv_bees_opt`)",
        "",
        f"Fixed Bees budget: `pop = {pop}`, `iters = {iters}` (strictly Split-A surrogate, zero Split-B/C leakage; excluded from H1/H4 main correlations).",
        "",
        "## 1. Headline Stress-Test Outcome (`B_test_unique`, 10-seed mean, `dict = tw`)",
        "",
        "| Metric | `adv_bees_opt` Result | Interpretation |",
        "| :--- | :---: | :--- |",
        f"| **Coverage** | {report['telemetry']['coverage_mean']*100:.1f}% | 2,000 accounts T_gen = {report['telemetry']['t_gen_ms_mean']:.0f} ms (4 threads) |",
        f"| **Frozen `S_sys_cond`** | **{s_sys_tw:.4f} ± {s_sys_sd:.4f}** | Bottleneck: `{top_bn}` ({top_bn_cnt}/10) |",
        f"| **Typo `ED <= 1` Cand% (Acct%)** | {report['diagnostic_tw']['typo_ed1_cand_rate']*100:.2f}% ({report['diagnostic_tw']['typo_ed1_acct_rate']*100:.1f}%) | Moderate-distance tweaks (`ED >= 2`) avoided typo blowup |",
        f"| **General Red Team `rt_ltr_full` Top-1** | {atk_tw['rt_ltr_full']['Top1']*100:.2f}% (\\|Shift\\|={atk_tw['rt_ltr_full']['AbsRankShift']:.2f}) | MeanRank = {atk_tw['rt_ltr_full']['MeanRank']:.2f} |",
        f"| **White-Box `rt_informed` Top-1** | **{wb_agg['Top1']*100:.2f}% ± {wb_agg['Top1_sd']*100:.2f}%** | MeanRank = {wb_agg['MeanRank']:.2f}, \\|Shift\\| = {wb_agg['AbsRankShift']:.2f}, MRR = {wb_agg['MRR']:.4f} |",
        f"| **Expected WB Top-1 (from `real_10` trend)** | {pred_wb_top1*100:.2f}% | **Adversarial Residual = {adv_residual_top1*100:+.2f}%** |",
        "",
        "## 2. 9-Dimensional `D_KS` Profile of `adv_bees_opt`",
        "",
        "| Feature | " + " | ".join(m_feats) + " |",
        "| :--- | " + " | ".join([":---:"] * len(m_feats)) + " |",
        "| `D_KS` | " + " | ".join(f"{d_ks_tw[f]:.4f}" for f in m_feats) + " |",
        "",
        "## 3. Top White-Box Drivers Exploiting `adv_bees_opt` (LightGBM Gain)",
        "",
        "| Rank | Feature | Gain |",
        "| :---: | :--- | :---: |",
    ]
    for rank_i, tf in enumerate(top_feats, 1):
        md.append(f"| {rank_i} | `{tf['feature']}` | {tf['gain']:.1f} |")

    md.extend([
        "",
        "## 4. Level 2 Footprint (`B_test_unique`)",
        f"- Single-site: `decoy_unique_rate = {l2_single['decoy_unique_rate']*100:.2f}%`, `D_KS_gfreq = {l2_single['D_KS_gfreq']:.4f}`, `max_decoy_freq = {l2_single['max_decoy_freq']:.1f}`",
        f"- Cross-site: `m=2 Lock = {l2_cross['m=2']['exact_lock_rate']*100:.2f}%` (`E[1/|I|] = {l2_cross['m=2']['expected_top1']*100:.2f}%`), `m=5 Lock = {l2_cross['m=5']['exact_lock_rate']*100:.2f}%`",
    ])

    md_path = out_dir / "stage6_ext_b_bees.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[Ext-B] Saved -> {json_path} and {md_path}")


if __name__ == "__main__":
    main()
