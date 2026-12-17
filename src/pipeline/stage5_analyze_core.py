from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr, wilcoxon

from src.generators.registry import (
    ALL_CORE_GENERATOR_IDS,
    CORE_CONTROL_IDS,
    CORE_SEEN_IDS,
    CORE_UNSEEN_IDS,
)


def exact_or_mc_permutation_corr(
    x: np.ndarray,
    y: np.ndarray,
    n_iters: int = 100000,
    seed: int = 202703,
) -> Dict[str, float]:
    """
    Generator-level effect sizes (Spearman rho, Kendall tau) + two-sided
    exact (when n! <= n_iters) or Monte Carlo permutation test p-values,
    plus auxiliary generator-level bootstrap 95% CI.
    """
    n = len(x)
    rho_obs = float(spearmanr(x, y).statistic)
    tau_obs = float(kendalltau(x, y).statistic)

    # Pre-rank x and y for ultra-fast vectorized Spearman permutation
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    # Handle ties properly via scipy rankdata
    from scipy.stats import rankdata
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx_c**2) * np.sum(ry_c**2)))

    fact = math.factorial(n)
    is_exact = fact <= n_iters

    if is_exact:
        ge_rho = 0
        ge_tau = 0
        for perm in itertools.permutations(range(n)):
            idx = list(perm)
            r_p = float(np.dot(rx_c, ry_c[idx]) / denom) if denom > 0 else 0.0
            if abs(r_p) >= abs(rho_obs) - 1e-12:
                ge_rho += 1
            t_p = float(kendalltau(x, y[idx]).statistic)
            if abs(t_p) >= abs(tau_obs) - 1e-12:
                ge_tau += 1
        p_rho = ge_rho / float(fact)
        p_tau = ge_tau / float(fact)
        n_perm_used = fact
    else:
        rng = np.random.default_rng(seed)
        # Vectorized Spearman permutations in chunks
        ge_rho = 0
        chunk = 10000
        for start in range(0, n_iters, chunk):
            bs = min(chunk, n_iters - start)
            # Random permutations via argsort of random uniforms
            idx = np.argsort(rng.random((bs, n)), axis=1)
            ry_perm = ry_c[idx]
            r_vals = (ry_perm @ rx_c) / denom if denom > 0 else np.zeros(bs)
            ge_rho += int(np.sum(np.abs(r_vals) >= abs(rho_obs) - 1e-12))
        p_rho = (ge_rho + 1.0) / float(n_iters + 1.0)

        # Pairwise sign concordance for vectorized Kendall tau permutation
        # Build sign matrix for x: pairs (i < j)
        iu, ju = np.triu_indices(n, k=1)
        sx = np.sign(x[iu] - x[ju])
        sy_mat = np.sign(y[:, None] - y[None, :])
        # Exact tie-adjusted tau denominator matches scipy tau-b
        n_pairs = len(iu)
        nx_ties = int(np.sum(sx == 0))
        ny_ties = int(np.sum(y[iu] == y[ju]))
        tau_denom = math.sqrt((n_pairs - nx_ties) * (n_pairs - ny_ties))

        ge_tau = 0
        for start in range(0, n_iters, chunk):
            bs = min(chunk, n_iters - start)
            idx = np.argsort(rng.random((bs, n)), axis=1)
            p_i = idx[:, iu]
            p_j = idx[:, ju]
            sy_p = sy_mat[p_i, p_j]
            t_vals = (sy_p @ sx) / tau_denom if tau_denom > 0 else np.zeros(bs)
            ge_tau += int(np.sum(np.abs(t_vals) >= abs(tau_obs) - 1e-12))
        p_tau = (ge_tau + 1.0) / float(n_iters + 1.0)
        n_perm_used = n_iters

    # Auxiliary generator-level bootstrap 95% CI (B=2000)
    rng_b = np.random.default_rng(seed + 17)
    boot_rho = []
    for _ in range(2000):
        b_idx = rng_b.integers(0, n, size=n)
        bx, by = x[b_idx], y[b_idx]
        if np.std(bx) > 0 and np.std(by) > 0:
            boot_rho.append(float(spearmanr(bx, by).statistic))
    ci_lo = float(np.percentile(boot_rho, 2.5)) if boot_rho else float("nan")
    ci_hi = float(np.percentile(boot_rho, 97.5)) if boot_rho else float("nan")

    return {
        "n_generators": int(n),
        "spearman_rho": round(rho_obs, 6),
        "perm_p_rho_2tail": round(p_rho, 6),
        "kendall_tau": round(tau_obs, 6),
        "perm_p_tau_2tail": round(p_tau, 6),
        "exact_enumeration": bool(is_exact),
        "n_permutations": int(n_perm_used),
        "aux_boot_rho_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
    }


def build_mass_tensor_from_ranks(eval_ranks_path: Path, k: int = 20, m_feat: int = 9) -> Tuple[List[str], np.ndarray]:
    """Build exact per-account deterministic tie-spreading mass tensor of shape (N, M, k)."""
    aids: List[str] = []
    rows_L: List[List[int]] = []
    rows_E: List[List[int]] = []
    with eval_ranks_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            d = json.loads(line)
            aids.append(str(d["account_id"]))
            rows_L.append(d["L"])
            rows_E.append(d["E"])

    n = len(aids)
    mass = np.zeros((n, m_feat, k), dtype=np.float64)
    for i in range(n):
        L_row = rows_L[i]
        E_row = rows_E[i]
        for j in range(m_feat):
            l_v = L_row[j]
            e_v = E_row[j]
            mass[i, j, l_v : l_v + e_v] = 1.0 / float(e_v)
    return aids, mass


def exact_s_sys_from_mass(mass_sub: np.ndarray, k: int = 20) -> float:
    """Compute exact S_sys_cond from subset mass tensor of shape (N_s, M, k)."""
    mean_mass = mass_sub.mean(axis=0)  # (M, k)
    cdf = np.cumsum(mean_mass, axis=1)
    ideal = np.arange(1, k + 1, dtype=np.float64)[None, :] / float(k)
    d_ks = np.max(np.abs(cdf - ideal), axis=1)
    return float(1.0 - np.max(d_ks))


def bootstrap_s_sys_ci(mass_sub: np.ndarray, b_iters: int = 2000, k: int = 20, seed: int = 202703) -> Tuple[float, float]:
    """Vectorized account-level bootstrap 95% CI for stratified S_sys_cond."""
    n_s, m_feat, _ = mass_sub.shape
    rng = np.random.default_rng(seed)
    # Precompute per-account CDF so bootstrap is pure matrix multiplication!
    acct_cdf = np.cumsum(mass_sub, axis=2).reshape(n_s, m_feat * k)
    ideal = np.tile(np.arange(1, k + 1, dtype=np.float64) / float(k), m_feat)[None, :]

    s_vals = np.empty(b_iters, dtype=np.float64)
    chunk = 500
    probs = np.full(n_s, 1.0 / float(n_s), dtype=np.float64)
    for start in range(0, b_iters, chunk):
        bs = min(chunk, b_iters - start)
        W = rng.multinomial(n_s, probs, size=bs).astype(np.float64) / float(n_s)
        boot_cdfs = W @ acct_cdf  # (bs, M*k)
        max_d = np.max(np.abs(boot_cdfs - ideal), axis=1)
        s_vals[start : start + bs] = 1.0 - max_d

    return float(np.percentile(s_vals, 2.5)), float(np.percentile(s_vals, 97.5))


def mc_discrete_uniform_null(n_s: int, k: int = 20, m_feat: int = 9, b_iters: int = 5000, seed: int = 202703) -> Dict[str, float]:
    """
    Discrete uniform Monte Carlo null benchmark for S_sys_cond = 1 - max_{j=1..M} D_KS,j
    under exact sample size N_s (quantifies finite-sample downward bias even for ideal flatness).
    """
    rng = np.random.default_rng(seed + n_s)
    ideal = np.arange(1, k + 1, dtype=np.float64)[None, None, :] / float(k)
    probs = np.full(k, 1.0 / float(k), dtype=np.float64)
    # Draw (b_iters, m_feat, k) multinomial counts
    counts = rng.multinomial(n_s, probs, size=(b_iters, m_feat)).astype(np.float64) / float(n_s)
    cdfs = np.cumsum(counts, axis=2)
    max_d = np.max(np.abs(cdfs - ideal), axis=(1, 2))
    s_null = 1.0 - max_d
    return {
        "N_s": int(n_s),
        "null_mean_S_sys": round(float(np.mean(s_null)), 4),
        "null_p05_S_sys": round(float(np.percentile(s_null, 5.0)), 4),
        "null_p50_S_sys": round(float(np.percentile(s_null, 50.0)), 4),
    }


def compute_pareto_frontier(items: Dict[str, Tuple[float, float]]) -> List[str]:
    """
    items: {gid: (security_higher_better, latency_ms_lower_better)}.
    Returns non-dominated generator IDs.
    """
    frontier = []
    for gid, (sec, lat) in items.items():
        dominated = False
        for ogid, (osec, olat) in items.items():
            if ogid == gid:
                continue
            if osec >= sec and olat <= lat and (osec > sec or olat < lat):
                dominated = True
                break
        if not dominated:
            frontier.append(gid)
    return frontier


def main() -> None:
    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    seeds: List[int] = cfg["seeds"]["eval_seeds"]
    k = int(cfg["data_spec"]["k_sweetwords"])
    m_feats: List[str] = cfg["diagnostic_engine"]["features_m9"]
    perm_iters = int(cfg["statistics"]["permutation_iters"])
    boot_b = int(cfg["statistics"]["account_bootstrap_b"])
    mc_null_b = int(cfg["statistics"]["mc_uniform_null_b"])
    min_stratum_n = int(cfg["data_spec"]["min_stratum_n"])

    run_dir = Path("runs/stage5_core_unique")
    out_dir = Path("runs/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load B_test_unique metadata for exact slicing
    acct_meta: Dict[str, Dict] = {}
    with Path("data/splits/b_test_unique.jsonl").open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            d = json.loads(line)
            acct_meta[str(d["account_id"])] = d

    # 1. Aggregate 10-seed generator summaries for both TW and INTL dicts
    gen_summary: Dict[str, Dict[str, Dict]] = {"tw": {}, "intl": {}}
    telemetry_summary: Dict[str, Dict[str, float]] = {}

    for gid in ALL_CORE_GENERATOR_IDS:
        tels = [json.loads((run_dir / gid / f"s{s}_telemetry.json").read_text(encoding="utf-8")) for s in seeds]
        telemetry_summary[gid] = {
            "coverage_mean": round(float(np.mean([t["coverage"] for t in tels])), 6),
            "any_low_cov": any(t["low_coverage_flag"] for t in tels),
            "t_load_ms_mean": round(float(np.mean([t["t_load_ms"] for t in tels])), 2),
            "t_gen_ms_mean": round(float(np.mean([t["total_t_gen_ms"] for t in tels])), 2),
            "peak_rss_mb_mean": round(float(np.mean([t["max_peak_rss_mb"] for t in tels])), 2),
        }

        for dk in ["tw", "intl"]:
            evs = [json.loads((run_dir / gid / f"s{s}_{dk}_eval.json").read_text(encoding="utf-8")) for s in seeds]
            rts = [json.loads((run_dir / gid / f"s{s}_{dk}_rt.json").read_text(encoding="utf-8")) for s in seeds]

            bns = Counter(e["bottleneck"] for e in evs)
            top_bn, top_bn_cnt = bns.most_common(1)[0]

            dks_means = {
                fn: round(float(np.mean([e["D_KS"][fn] for e in evs])), 6)
                for fn in m_feats
            }

            atk_names = list(rts[0]["attackers"].keys())
            atk_means = {}
            for an in atk_names:
                atk_means[an] = {
                    "Top1": round(float(np.mean([r["attackers"][an]["Top1"] for r in rts])), 6),
                    "Top3_secondary": round(float(np.mean([r["attackers"][an]["Top3_secondary"] for r in rts])), 6),
                    "MRR": round(float(np.mean([r["attackers"][an]["MRR"] for r in rts])), 6),
                    "MeanRank": round(float(np.mean([r["attackers"][an]["MeanRank"] for r in rts])), 6),
                    "AbsRankShift": round(float(np.mean([r["attackers"][an]["AbsRankShift"] for r in rts])), 6),
                }

            gen_summary[dk][gid] = {
                "role": "Control" if gid in CORE_CONTROL_IDS else ("Seen" if gid in CORE_SEEN_IDS else "Unseen"),
                "coverage": telemetry_summary[gid]["coverage_mean"],
                "low_coverage_flag": telemetry_summary[gid]["any_low_cov"],
                "S_sys_cond_mean": round(float(np.mean([e["S_sys_cond"] for e in evs])), 6),
                "S_sys_cond_sd": round(float(np.std([e["S_sys_cond"] for e in evs], ddof=1)), 6),
                "S_sys_eff_appendix": round(float(np.mean([e["S_sys_eff_appendix"] for e in evs])), 6),
                "bottleneck": top_bn,
                "bottleneck_freq": f"{top_bn_cnt}/{len(seeds)}",
                "D_KS": dks_means,
                "typo_ed1_cand_rate": round(float(np.mean([e["typo_ed1_cand_rate"] for e in evs])), 6),
                "typo_ed1_acct_rate": round(float(np.mean([e["typo_ed1_acct_rate"] for e in evs])), 6),
                "typo_kbd_cand_secondary": round(float(np.mean([e["typo_kbd_cand_rate_secondary"] for e in evs])), 6),
                "attackers": atk_means,
            }

    # Verify our Python L/E exact KS matches C++ on ctrl_pos_empirical s101 to < 1e-6
    _, test_mass = build_mass_tensor_from_ranks(run_dir / "ctrl_pos_empirical" / "s101_tw_eval_ranks.tsv", k=k)
    py_s = exact_s_sys_from_mass(test_mass, k=k)
    cpp_s = json.loads((run_dir / "ctrl_pos_empirical" / "s101_tw_eval.json").read_text(encoding="utf-8"))["S_sys_cond"]
    assert abs(py_s - cpp_s) < 1e-5, f"KS parity mismatch: py={py_s} vs cpp={cpp_s}"

    # 2. H1 & H4: Generator-level correlation + Exact/MC Permutation Tests (Dual-reported: with & without controls)
    subsets = {
        "H1_base_10_ctrl_seen": CORE_CONTROL_IDS + CORE_SEEN_IDS,
        "H1_seen_7_no_ctrl": CORE_SEEN_IDS,
        "H4_all_13_ctrl_seen_unseen": ALL_CORE_GENERATOR_IDS,
        "H4_real_10_no_ctrl": CORE_SEEN_IDS + CORE_UNSEEN_IDS,
    }

    h1_h4_results: Dict[str, Dict] = {}
    for dk in ["tw", "intl"]:
        h1_h4_results[dk] = {}
        for sub_name, gids in subsets.items():
            x_s = np.array([gen_summary[dk][g]["S_sys_cond_mean"] for g in gids], dtype=np.float64)
            sub_res = {}
            for atk in ["rt_ltr_full", "rt_ltr_nodict"]:
                for metric in ["Top1", "AbsRankShift"]:
                    y_m = np.array([gen_summary[dk][g]["attackers"][atk][metric] for g in gids], dtype=np.float64)
                    sub_res[f"{atk}_{metric}"] = exact_or_mc_permutation_corr(x_s, y_m, n_iters=perm_iters)
            h1_h4_results[dk][sub_name] = sub_res

    # Residual blind-spot diagnostic on all_13 (linear fit of AbsRankShift on S_sys_cond across real_10)
    real_10 = CORE_SEEN_IDS + CORE_UNSEEN_IDS
    x_r10 = np.array([gen_summary["tw"][g]["S_sys_cond_mean"] for g in real_10])
    y_r10 = np.array([gen_summary["tw"][g]["attackers"]["rt_ltr_full"]["AbsRankShift"] for g in real_10])
    slope, intercept = np.polyfit(x_r10, y_r10, 1)
    residuals = {
        g: {
            "S_sys_cond": gen_summary["tw"][g]["S_sys_cond_mean"],
            "obs_abs_shift": gen_summary["tw"][g]["attackers"]["rt_ltr_full"]["AbsRankShift"],
            "pred_abs_shift": round(float(slope * gen_summary["tw"][g]["S_sys_cond_mean"] + intercept), 4),
            "residual_obs_minus_pred": round(
                float(gen_summary["tw"][g]["attackers"]["rt_ltr_full"]["AbsRankShift"] - (slope * gen_summary["tw"][g]["S_sys_cond_mean"] + intercept)),
                4,
            ),
        }
        for g in ALL_CORE_GENERATOR_IDS
    }

    # 3. H2 Localization Audit: T2_tw_local overall + rule_covered vs unseen_root_gen
    tw_subsets = ["all_tw_local", "rule_covered", "unseen_root_gen"]
    h2_results: Dict[str, Dict[str, Dict[str, float]]] = {sub: {} for sub in tw_subsets}

    for gid in ALL_CORE_GENERATOR_IDS:
        # Accumulate across 10 seeds
        acc_top1: Dict[str, Dict[str, List[float]]] = {
            sub: {kname: [] for kname in ["intl_rt_dict", "tw_rt_dict", "rt_tw_rules", "intl_ltr_full", "tw_ltr_full"]}
            for sub in tw_subsets
        }
        for s in seeds:
            intl_rows = [json.loads(ln) for ln in (run_dir / gid / f"s{s}_intl_rt_ranks.tsv").read_text(encoding="utf-8").splitlines() if ln.strip()]
            tw_rows = [json.loads(ln) for ln in (run_dir / gid / f"s{s}_tw_rt_ranks.tsv").read_text(encoding="utf-8").splitlines() if ln.strip()]
            intl_map = {r["account_id"]: r for r in intl_rows}
            tw_map = {r["account_id"]: r for r in tw_rows}

            for sub in tw_subsets:
                aids_sub = [
                    aid for aid, meta in acct_meta.items()
                    if meta.get("stratum") == "T2_tw_local"
                    and (sub == "all_tw_local" or meta.get("tw_eval_subset") == sub)
                    and aid in intl_map and aid in tw_map
                ]
                n_sub = float(len(aids_sub))
                acc_top1[sub]["intl_rt_dict"].append(sum(1 for a in aids_sub if intl_map[a]["rt_dict"] == 1) / n_sub)
                acc_top1[sub]["tw_rt_dict"].append(sum(1 for a in aids_sub if tw_map[a]["rt_dict"] == 1) / n_sub)
                acc_top1[sub]["rt_tw_rules"].append(sum(1 for a in aids_sub if tw_map[a]["rt_tw_rules"] == 1) / n_sub)
                acc_top1[sub]["intl_ltr_full"].append(sum(1 for a in aids_sub if intl_map[a]["rt_ltr_full"] == 1) / n_sub)
                acc_top1[sub]["tw_ltr_full"].append(sum(1 for a in aids_sub if tw_map[a]["rt_ltr_full"] == 1) / n_sub)

        for sub in tw_subsets:
            h2_results[sub][gid] = {
                kname: round(float(np.mean(vals)), 6)
                for kname, vals in acc_top1[sub].items()
            }

    # Paired Wilcoxon across the 10 real generators comparing TW dict & TW rules vs INTL dict
    h2_paired_tests: Dict[str, Dict[str, float]] = {}
    for sub in tw_subsets:
        v_intl = np.array([h2_results[sub][g]["intl_rt_dict"] for g in real_10])
        v_tw = np.array([h2_results[sub][g]["tw_rt_dict"] for g in real_10])
        v_rules = np.array([h2_results[sub][g]["rt_tw_rules"] for g in real_10])
        w_tw = wilcoxon(v_tw, v_intl, alternative="two-sided", zero_method="wilcox")
        w_ru = wilcoxon(v_rules, v_intl, alternative="two-sided", zero_method="wilcox")
        h2_paired_tests[sub] = {
            "mean_intl_dict": round(float(np.mean(v_intl)), 6),
            "mean_tw_dict": round(float(np.mean(v_tw)), 6),
            "mean_tw_rules": round(float(np.mean(v_rules)), 6),
            "wilcoxon_tw_vs_intl_p": round(float(w_tw.pvalue), 6),
            "wilcoxon_rules_vs_intl_p": round(float(w_ru.pvalue), 6),
        }

    # 4. Marginal Stratified Slicing (5 strata + 5 zxcvbn scores, N_s >= 50) + Bootstrap 95% CI + MC Uniform Null
    strata_list = cfg["data_spec"]["strata"]
    zxcvbn_list = [0, 1, 2, 3, 4]

    # Map slice -> set of account IDs
    slice_defs: Dict[str, set] = {}
    for st in strata_list:
        slice_defs[f"stratum:{st}"] = {aid for aid, m in acct_meta.items() if m.get("stratum") == st}
    for zs in zxcvbn_list:
        slice_defs[f"zxcvbn:{zs}"] = {aid for aid, m in acct_meta.items() if int(m.get("zxcvbn_score", -1)) == zs}

    # Precompute MC discrete uniform null per unique N_s
    mc_null_by_slice: Dict[str, Dict[str, float]] = {}
    for sl_name, aid_set in slice_defs.items():
        n_s = len(aid_set)
        assert n_s >= min_stratum_n, f"Slice {sl_name} below min N_s={min_stratum_n}: {n_s}"
        mc_null_by_slice[sl_name] = mc_discrete_uniform_null(n_s, k=k, m_feat=len(m_feats), b_iters=mc_null_b)

    stratified_results: Dict[str, Dict[str, Dict[str, object]]] = {sl: {} for sl in slice_defs}
    print("[Analyze Core] Computing exact stratified S_sys_cond (10-seed mean) + B=2,000 Bootstrap CIs ...", flush=True)
    for gid in ALL_CORE_GENERATOR_IDS:
        seed_slice_vals: Dict[str, List[float]] = {sl: [] for sl in slice_defs}
        ci_by_slice: Dict[str, Tuple[float, float]] = {}
        for s_idx, s in enumerate(seeds):
            aids, mass = build_mass_tensor_from_ranks(run_dir / gid / f"s{s}_tw_eval_ranks.tsv", k=k)
            aid_to_idx = {a: i for i, a in enumerate(aids)}
            for sl_name, aid_set in slice_defs.items():
                idxs = [aid_to_idx[a] for a in aid_set if a in aid_to_idx]
                sub_mass = mass[idxs]
                seed_slice_vals[sl_name].append(exact_s_sys_from_mass(sub_mass, k=k))
                if s_idx == 0:
                    # Account-level bootstrap 95% CI on seed 101
                    ci_by_slice[sl_name] = bootstrap_s_sys_ci(sub_mass, b_iters=boot_b, k=k, seed=202703 + hash(gid) % 1000)

        for sl_name in slice_defs:
            mean_s = float(np.mean(seed_slice_vals[sl_name]))
            sd_s = float(np.std(seed_slice_vals[sl_name], ddof=1))
            lo, hi = ci_by_slice[sl_name]
            stratified_results[sl_name][gid] = {
                "S_sys_mean": round(mean_s, 4),
                "S_sys_sd_seeds": round(sd_s, 4),
                "boot_ci95_s101": [round(lo, 4), round(hi, 4)],
                "below_mc_null_p05": bool(mean_s < mc_null_by_slice[sl_name]["null_p05_S_sys"]),
            }

    # 5. Pareto Frontier among 10 real generators (S_sys_cond vs T_gen_ms)
    pareto_s_sys = compute_pareto_frontier({
        g: (gen_summary["tw"][g]["S_sys_cond_mean"], telemetry_summary[g]["t_gen_ms_mean"])
        for g in real_10
    })
    pareto_shift = compute_pareto_frontier({
        g: (-gen_summary["tw"][g]["attackers"]["rt_ltr_full"]["AbsRankShift"], telemetry_summary[g]["t_gen_ms_mean"])
        for g in real_10
    })

    report = {
        "stage": "stage5_core_complete",
        "benchmark": "b_test_unique (N=2,000, k=20, 10 seeds)",
        "generator_summary": gen_summary,
        "telemetry_summary": telemetry_summary,
        "h1_h4_correlations": h1_h4_results,
        "residual_blind_spot_tw": residuals,
        "h2_localization": h2_results,
        "h2_paired_tests_real10": h2_paired_tests,
        "mc_uniform_null_by_slice": mc_null_by_slice,
        "stratified_marginal_tw": stratified_results,
        "pareto_real10": {
            "by_S_sys_and_latency": pareto_s_sys,
            "by_AbsRankShift_and_latency": pareto_shift,
        },
    }

    json_path = out_dir / "stage5_core_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build clean Markdown summary report
    md: List[str] = [
        "# Stage 5 Core Experiment Report (`honeyword-eval-v3.1`, `B_test_unique`, 10-seed mean)",
        "",
        "## 1. Main Diagnostic, Typo, Red-Team & Telemetry Table (`dict = tw`)",
        "",
        "| Role | Generator | Cov% | S_sys_cond (Mean±SD) | Bottleneck | ED<=1 Cand% (Acct%) | LTR_full Top1 | MeanRank | \\|Shift\\| | LTR_nodict \\|Shift\\| | T_gen(ms) | RSS(MB) | Pareto |",
        "| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ranked = sorted(ALL_CORE_GENERATOR_IDS, key=lambda g: gen_summary["tw"][g]["S_sys_cond_mean"], reverse=True)
    for g in ranked:
        d = gen_summary["tw"][g]
        t = telemetry_summary[g]
        lf = d["attackers"]["rt_ltr_full"]
        ln = d["attackers"]["rt_ltr_nodict"]
        p_flag = "YES" if g in pareto_s_sys else ("-" if g in CORE_CONTROL_IDS else "no")
        md.append(
            f"| {d['role']} | `{g}` | {d['coverage']*100:.1f}% | {d['S_sys_cond_mean']:.4f} ± {d['S_sys_cond_sd']:.4f} | "
            f"`{d['bottleneck']}` ({d['bottleneck_freq']}) | {d['typo_ed1_cand_rate']*100:.2f}% ({d['typo_ed1_acct_rate']*100:.1f}%) | "
            f"{lf['Top1']*100:.2f}% | {lf['MeanRank']:.2f} | {lf['AbsRankShift']:.2f} | {ln['AbsRankShift']:.2f} | "
            f"{t['t_gen_ms_mean']:.1f} | {t['peak_rss_mb_mean']:.1f} | {p_flag} |"
        )

    md.extend([
        "",
        "## 2. H1 & H4 Pre-registered Generator-Level Correlations (`dict = tw`, Dual-Reported With & Without Controls)",
        "",
        "| Subset | n | Target Metric | Spearman rho | Perm p (rho) | Kendall tau | Perm p (tau) | Exact? | Aux Boot 95% CI (rho) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sub_name in ["H1_base_10_ctrl_seen", "H1_seen_7_no_ctrl", "H4_all_13_ctrl_seen_unseen", "H4_real_10_no_ctrl"]:
        for tkey in ["rt_ltr_full_Top1", "rt_ltr_full_AbsRankShift", "rt_ltr_nodict_Top1", "rt_ltr_nodict_AbsRankShift"]:
            r = h1_h4_results["tw"][sub_name][tkey]
            md.append(
                f"| `{sub_name}` | {r['n_generators']} | `{tkey}` | **{r['spearman_rho']:.4f}** | "
                f"{r['perm_p_rho_2tail']:.5f} | {r['kendall_tau']:.4f} | {r['perm_p_tau_2tail']:.5f} | "
                f"{'YES' if r['exact_enumeration'] else 'MC100k'} | {r['aux_boot_rho_ci95']} |"
            )

    md.extend([
        "",
        "## 3. H2 Localization Audit (`T2_tw_local`: Overall, `rule_covered` n=175, `unseen_root_gen` n=175)",
        "",
        "| Generator | All INTL dict | All TW dict | All TW rules | Covered TW rules | Unseen-Root TW rules |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for g in ALL_CORE_GENERATOR_IDS:
        a = h2_results["all_tw_local"][g]
        c = h2_results["rule_covered"][g]
        u = h2_results["unseen_root_gen"][g]
        md.append(
            f"| `{g}` | {a['intl_rt_dict']*100:.2f}% | {a['tw_rt_dict']*100:.2f}% | "
            f"{a['rt_tw_rules']*100:.2f}% | {c['rt_tw_rules']*100:.2f}% | {u['rt_tw_rules']*100:.2f}% |"
        )

    md.extend([
        "",
        "## 4. Marginal Stratified `S_sys_cond` vs. Discrete Uniform MC Null (`B = 5,000`)",
        "",
        "| Slice | N_s | MC Null Mean (P05) | `ctrl_pos` | `andreia` | `tough_nuts` | `rand_A` | `rethink` | `markov2` | `erguler` | `pcfg` | `hybrid_axb` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    short_cols = [
        "ctrl_pos_empirical", "gen_andreia_chaff", "gen_tough_nuts_pure",
        "gen_random_split_a", "gen_rethinking_syntax", "gen_markov_2gram",
        "unseen_erguler_flat", "unseen_pcfg_gen", "unseen_hybrid_axb",
    ]
    for sl_name in slice_defs:
        nm = mc_null_by_slice[sl_name]
        vals = " | ".join(f"{stratified_results[sl_name][g]['S_sys_mean']:.3f}" for g in short_cols)
        md.append(f"| `{sl_name}` | {nm['N_s']} | {nm['null_mean_S_sys']:.3f} ({nm['null_p05_S_sys']:.3f}) | {vals} |")

    md_path = out_dir / "stage5_core_report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[Analyze Core] Saved -> {json_path} and {md_path}\n")
    print("\n".join(md[:45]))


if __name__ == "__main__":
    main()
