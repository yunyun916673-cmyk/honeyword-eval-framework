from __future__ import annotations

import json
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import chi2, kendalltau, rankdata

from src.generators.registry import (
    ALL_CORE_GENERATOR_IDS,
    CORE_SEEN_IDS,
    CORE_UNSEEN_IDS,
    build_core_generator,
)
from src.pipeline.contract_validator import ContractSpec
from src.pipeline.harness import run_generator_batch

OFAT_CONFIGS: List[Tuple[str, Dict[str, object]]] = [
    ("baseline", {"k_target": 20, "nn_mode": "nn1", "c_shift": 1.0, "markov_order": 3, "alpha_smooth": 0.001, "eps_pcfg": 1e-9}),
    ("k_target=10", {"k_target": 10, "nn_mode": "nn1", "c_shift": 1.0, "markov_order": 3, "alpha_smooth": 0.001, "eps_pcfg": 1e-9}),
    ("k_target=50", {"k_target": 50, "nn_mode": "nn1", "c_shift": 1.0, "markov_order": 3, "alpha_smooth": 0.001, "eps_pcfg": 1e-9}),
    ("nn_mode=nn2", {"k_target": 20, "nn_mode": "nn2", "c_shift": 1.0, "markov_order": 3, "alpha_smooth": 0.001, "eps_pcfg": 1e-9}),
    ("nn_mode=median", {"k_target": 20, "nn_mode": "median", "c_shift": 1.0, "markov_order": 3, "alpha_smooth": 0.001, "eps_pcfg": 1e-9}),
    ("c_shift=0.5", {"k_target": 20, "nn_mode": "nn1", "c_shift": 0.5, "markov_order": 3, "alpha_smooth": 0.001, "eps_pcfg": 1e-9}),
    ("c_shift=2.0", {"k_target": 20, "nn_mode": "nn1", "c_shift": 2.0, "markov_order": 3, "alpha_smooth": 0.001, "eps_pcfg": 1e-9}),
    ("markov_order=2", {"k_target": 20, "nn_mode": "nn1", "c_shift": 1.0, "markov_order": 2, "alpha_smooth": 0.001, "eps_pcfg": 1e-9}),
    ("markov_order=4", {"k_target": 20, "nn_mode": "nn1", "c_shift": 1.0, "markov_order": 4, "alpha_smooth": 0.001, "eps_pcfg": 1e-9}),
    ("alpha_smooth=1e-4", {"k_target": 20, "nn_mode": "nn1", "c_shift": 1.0, "markov_order": 3, "alpha_smooth": 0.0001, "eps_pcfg": 1e-9}),
    ("alpha_smooth=1e-2", {"k_target": 20, "nn_mode": "nn1", "c_shift": 1.0, "markov_order": 3, "alpha_smooth": 0.01, "eps_pcfg": 1e-9}),
    ("eps_pcfg=1e-10", {"k_target": 20, "nn_mode": "nn1", "c_shift": 1.0, "markov_order": 3, "alpha_smooth": 0.001, "eps_pcfg": 1e-10}),
    ("eps_pcfg=1e-8", {"k_target": 20, "nn_mode": "nn1", "c_shift": 1.0, "markov_order": 3, "alpha_smooth": 0.001, "eps_pcfg": 1e-8}),
]


def _run_eval_task(task: Tuple[str, str, int, str, Dict[str, object]]) -> Tuple[str, str, int, float]:
    cname, gid, seed, sw_path, params = task
    with tempfile.NamedTemporaryFile(suffix=".json", delete=True) as tf:
        out_path = tf.name
        cmd = [
            "build/hw_eval_engine",
            "--input", sw_path,
            "--dict", "data/dicts/Dict_TW_Hybrid_500K.tsv",
            "--assets", "data/assets/split_c",
            "--k-target", str(params["k_target"]),
            "--nn-mode", str(params["nn_mode"]),
            "--c-shift", str(params["c_shift"]),
            "--markov-order", str(params["markov_order"]),
            "--alpha-smooth", str(params["alpha_smooth"]),
            "--eps-pcfg", str(params["eps_pcfg"]),
            "--out", out_path,
        ]
        subprocess.run(cmd, check=True)
        ev = json.loads(Path(out_path).read_text(encoding="utf-8"))
        return cname, gid, seed, float(ev["S_sys_cond"])


def kendalls_w(score_matrix: np.ndarray) -> Tuple[float, float, float]:
    """
    score_matrix: shape (m_raters, n_items).
    Returns (W, chi2_stat, p_value).
    """
    m, n = score_matrix.shape
    ranks = np.array([rankdata(-row, method="average") for row in score_matrix], dtype=np.float64)
    # Tie correction
    tie_corr = 0.0
    for r in ranks:
        _, counts = np.unique(r, return_counts=True)
        tie_corr += float(np.sum(counts**3 - counts))
    R = ranks.sum(axis=0)
    R_bar = float(np.mean(R))
    S = float(np.sum((R - R_bar) ** 2))
    denom = (m**2 * (n**3 - n) - m * tie_corr) / 12.0
    W = (S / denom) if denom > 0 else 1.0
    chi2_stat = m * (n - 1) * W
    p_val = float(chi2.sf(chi2_stat, df=n - 1))
    return W, chi2_stat, p_val


def simulate_kendall_w_null(m_raters: int, n_items: int, n_iters: int, seed: int = 202703) -> Dict[str, float]:
    """Simulate random uninformative permutations null distribution for Kendall's W."""
    rng = np.random.default_rng(seed)
    denom = (m_raters**2 * (n_items**3 - n_items)) / 12.0
    mean_r = m_raters * (n_items + 1) / 2.0
    w_vals = np.empty(n_iters, dtype=np.float64)
    base = np.arange(1, n_items + 1, dtype=np.float64)
    for b in range(n_iters):
        # Generate m_raters independent random permutations of 1..n_items
        rank_sum = np.zeros(n_items, dtype=np.float64)
        for _ in range(m_raters):
            rank_sum += rng.permutation(base)
        S = float(np.sum((rank_sum - mean_r) ** 2))
        w_vals[b] = S / denom
    return {
        "n_iters": int(n_iters),
        "null_mean": round(float(np.mean(w_vals)), 6),
        "null_p95": round(float(np.percentile(w_vals, 95)), 6),
        "null_p99": round(float(np.percentile(w_vals, 99)), 6),
        "null_max": round(float(np.max(w_vals)), 6),
    }


def main() -> None:
    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    # Use 3 representative seeds averaged per generator for low-jitter OFAT stability
    ofat_seeds = cfg["seeds"]["eval_seeds"][:3]  # [101, 202, 303]
    null_iters = int(cfg["statistics"]["kendall_w_null_b"])
    w_target = float(cfg["statistics"]["kendall_w_target"])

    unique_dir = Path("runs/stage5_core_unique")
    accounts = [
        json.loads(line)
        for line in Path("data/splits/b_test_unique.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_spec = ContractSpec.from_config("config/experiment_config.json")

    scores: Dict[str, Dict[str, List[float]]] = {
        cname: {gid: [] for gid in ALL_CORE_GENERATOR_IDS}
        for cname, _ in OFAT_CONFIGS
    }

    # 1. Read baseline directly from Stage 5A outputs
    for gid in ALL_CORE_GENERATOR_IDS:
        for s in ofat_seeds:
            ev = json.loads((unique_dir / gid / f"s{s}_tw_eval.json").read_text(encoding="utf-8"))
            scores["baseline"][gid].append(float(ev["S_sys_cond"]))

    # 2. Generate temporary sweetwords for k=10 and k=50, then dispatch all 12 non-baseline configs in parallel
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        k_sw_paths: Dict[Tuple[int, str, int], str] = {}
        for k_val in [10, 50]:
            print(f"[OFAT H3] Generating sweetwords for k={k_val} (3 seeds x 13 models) ...", flush=True)
            k_spec = ContractSpec(
                k_sweetwords=k_val,
                min_len=base_spec.min_len,
                max_len=base_spec.max_len,
                ascii_min=base_spec.ascii_min,
                ascii_max=base_spec.ascii_max,
                coverage_threshold=base_spec.coverage_threshold,
                timeout_ms_per_account=base_spec.timeout_ms_per_account,
            )
            for gid in ALL_CORE_GENERATOR_IDS:
                gen = build_core_generator(gid, accounts=accounts)
                for s in ofat_seeds:
                    p = tmp / f"k{k_val}_{gid}_s{s}.jsonl"
                    run_generator_batch(gen, accounts, seed=s, spec=k_spec, output_jsonl=p)
                    k_sw_paths[(k_val, gid, s)] = str(p)

        tasks: List[Tuple[str, str, int, str, Dict[str, object]]] = []
        for cname, params in OFAT_CONFIGS:
            if cname == "baseline":
                continue
            k_val = int(params["k_target"])
            for gid in ALL_CORE_GENERATOR_IDS:
                for s in ofat_seeds:
                    if k_val == 20:
                        sw_path = str(unique_dir / gid / "sweetwords" / f"s{s}.jsonl")
                    else:
                        sw_path = k_sw_paths[(k_val, gid, s)]
                    tasks.append((cname, gid, s, sw_path, params))

        print(f"[OFAT H3] Dispatching {len(tasks)} hw_eval_engine jobs across 4 workers ...", flush=True)
        with ProcessPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_run_eval_task, t) for t in tasks]
            done = 0
            for fut in as_completed(futs):
                cname, gid, _, s_val = fut.result()
                scores[cname][gid].append(s_val)
                done += 1
                if done % 100 == 0 or done == len(tasks):
                    print(f"[OFAT H3] Completed {done}/{len(tasks)} evaluations", flush=True)

    # Aggregate 3-seed means per (config, generator)
    config_names = [c for c, _ in OFAT_CONFIGS]
    mean_table: Dict[str, Dict[str, float]] = {
        cname: {gid: round(float(np.mean(scores[cname][gid])), 6) for gid in ALL_CORE_GENERATOR_IDS}
        for cname in config_names
    }

    subsets = {
        "all_13": ALL_CORE_GENERATOR_IDS,
        "real_10_no_controls": CORE_SEEN_IDS + CORE_UNSEEN_IDS,
        "seen_7": CORE_SEEN_IDS,
    }

    concordance: Dict[str, object] = {}
    for sub_name, gids in subsets.items():
        mat = np.array([[mean_table[cname][gid] for gid in gids] for cname in config_names], dtype=np.float64)
        W, chi2_stat, p_val = kendalls_w(mat)
        null_dist = simulate_kendall_w_null(len(config_names), len(gids), null_iters, seed=202703)
        # Pairwise Kendall tau against baseline
        base_vec = mat[0]
        taus = {}
        for idx, cname in enumerate(config_names[1:], 1):
            t_val, _ = kendalltau(base_vec, mat[idx])
            taus[cname] = round(float(t_val), 6)
        concordance[sub_name] = {
            "n_generators": len(gids),
            "n_configs": len(config_names),
            "kendall_W": round(W, 6),
            "chi2": round(chi2_stat, 4),
            "p_value": p_val,
            "meets_target_0_85": (W >= w_target),
            "exceeds_null_p99": (W > null_dist["null_p99"]),
            "null_distribution": null_dist,
            "tau_vs_baseline": taus,
            "min_tau_vs_baseline": round(min(taus.values()), 6),
        }

    # Max absolute score delta per generator across k=20 structural params
    k20_configs = [c for c in config_names if not c.startswith("k_target=")]
    max_delta_k20 = {
        gid: round(max(abs(mean_table[c][gid] - mean_table["baseline"][gid]) for c in k20_configs), 6)
        for gid in ALL_CORE_GENERATOR_IDS
    }

    report = {
        "stage": "stage5_ofat_h3",
        "ofat_seeds": ofat_seeds,
        "configs": config_names,
        "mean_S_sys_cond": mean_table,
        "max_delta_k20_params": max_delta_k20,
        "concordance": concordance,
    }

    out_dir = Path("runs/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stage5_ofat_h3.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Stage 5C: H3 OFAT Structural Sensitivity & Random-Null Kendall's W",
        "",
        f"Seeds averaged per configuration: `{ofat_seeds}` (`B_test_unique`, N=2,000, dict=TW).",
        "",
        "## 1. Kendall's W vs. 10,000-Iteration Random Permutation Null",
        "",
        "| Subset | n | Configs | Observed W | chi2 | p-value | Null Mean | Null P95 | Null P99 | Min tau vs Base | Pass (`W >= 0.85` & `> P99`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sub_name, d in concordance.items():
        nd = d["null_distribution"]
        passed = d["meets_target_0_85"] and d["exceeds_null_p99"]
        lines.append(
            f"| `{sub_name}` | {d['n_generators']} | {d['n_configs']} | **{d['kendall_W']:.4f}** | "
            f"{d['chi2']:.2f} | {d['p_value']:.3e} | {nd['null_mean']:.4f} | {nd['null_p95']:.4f} | "
            f"{nd['null_p99']:.4f} | {d['min_tau_vs_baseline']:.4f} | {'PASS' if passed else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## 2. Generator S_sys_cond Across Key OFAT Settings (incl. `k=10, 20, 50` Convergence)",
        "",
        "| Generator | k=10 | Baseline (k=20) | k=50 | Max Delta (k=20 params) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for gid in ALL_CORE_GENERATOR_IDS:
        lines.append(
            f"| `{gid}` | {mean_table['k_target=10'][gid]:.4f} | {mean_table['baseline'][gid]:.4f} | "
            f"{mean_table['k_target=50'][gid]:.4f} | {max_delta_k20[gid]:.4f} |"
        )

    md_path = out_dir / "stage5_ofat_h3.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OFAT H3] Saved -> {json_path} and {md_path}")
    for sub_name, d in concordance.items():
        print(
            f"  [{sub_name}] W={d['kendall_W']:.4f} (p={d['p_value']:.3e}), "
            f"null_p99={d['null_distribution']['null_p99']:.4f}, min_tau={d['min_tau_vs_baseline']:.4f}"
        )


if __name__ == "__main__":
    main()
