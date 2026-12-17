from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import spearmanr

from src.generators.registry import (
    CORE_CONTROL_IDS,
    CORE_SEEN_IDS,
    CORE_UNSEEN_IDS,
    build_core_generator,
)
from src.pipeline.contract_validator import ContractSpec
from src.pipeline.harness import run_generator_batch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_within_group_rank_vif(feat_chunks: List[np.ndarray], k: int, feature_names: List[str]) -> Dict[str, object]:
    """Compute VIF on within-sweetword-set percentile ranks (the actual input space of hw_eval_engine)."""
    rank_blocks = []
    for mat in feat_chunks:
        n_rows, m = mat.shape
        n_groups = n_rows // k
        if n_groups == 0:
            continue
        G = mat[: n_groups * k].reshape(n_groups, k, m)
        # Mid-rank within each k-sweetword group for each feature
        R = np.empty_like(G, dtype=np.float64)
        for j in range(m):
            vals = G[:, :, j]
            # Vectorized average tie rank via (rank_less + rank_le) / 2
            less = (vals[:, :, None] > vals[:, None, :]).sum(axis=2)
            le = (vals[:, :, None] >= vals[:, None, :]).sum(axis=2)
            R[:, :, j] = 0.5 * (less + le + 1.0) / float(k)
        rank_blocks.append(R.reshape(-1, m))
    all_r = np.vstack(rank_blocks)
    corr_r = np.corrcoef(all_r, rowvar=False)
    inv_r = np.linalg.pinv(corr_r)
    vif_wg = {fn: round(float(inv_r[i, i]), 4) for i, fn in enumerate(feature_names)}
    return {
        "vif_within_group_rank": vif_wg,
        "max_vif_within_group_rank": round(max(vif_wg.values()), 4),
    }


def compute_collinearity(feat_rows: np.ndarray, feature_names: List[str]) -> Dict[str, object]:
    """Compute Spearman correlation matrix and Pearson/Rank VIF for M=9 features."""
    mask = np.all(np.isfinite(feat_rows), axis=1)
    X = feat_rows[mask]
    n_rows, m = X.shape

    rho_mat, _ = spearmanr(X, axis=0)
    rho_mat = np.asarray(rho_mat, dtype=np.float64)

    std = X.std(axis=0)
    valid_std = np.where(std > 1e-12, std, 1.0)
    Z = (X - X.mean(axis=0)) / valid_std
    corr_p = np.corrcoef(Z, rowvar=False)
    inv_p = np.linalg.pinv(corr_p)
    vif_pearson = {fn: round(float(inv_p[i, i]), 4) for i, fn in enumerate(feature_names)}

    inv_s = np.linalg.pinv(rho_mat)
    vif_spearman = {fn: round(float(inv_s[i, i]), 4) for i, fn in enumerate(feature_names)}

    pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            pairs.append({
                "pair": f"{feature_names[i]} vs {feature_names[j]}",
                "spearman_rho": round(float(rho_mat[i, j]), 4),
            })
    pairs.sort(key=lambda d: abs(d["spearman_rho"]), reverse=True)

    return {
        "n_feature_rows": int(n_rows),
        "features": feature_names,
        "vif_pearson": vif_pearson,
        "vif_spearman": vif_spearman,
        "max_vif_pearson": round(max(vif_pearson.values()), 4),
        "max_vif_spearman": round(max(vif_spearman.values()), 4),
        "top_abs_spearman_pairs": pairs[:10],
        "spearman_matrix": {
            fn: {feature_names[j]: round(float(rho_mat[i, j]), 4) for j in range(m)}
            for i, fn in enumerate(feature_names)
        },
    }


def main() -> None:
    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    feature_names: List[str] = cfg["diagnostic_engine"]["features_m9"]
    spec = ContractSpec.from_config("config/experiment_config.json")

    calib = [
        json.loads(line)
        for line in Path("data/splits/b_calib.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(calib) == cfg["data_spec"]["b_calib_n"]

    calib_report: Dict[str, object] = {
        "stage": "stage4_calibration",
        "benchmark": "b_calib (N=400, seed=101, dict=TW)",
        "unseen_blind_policy": "Unseen models undergo contract/coverage/telemetry verification ONLY; diagnostic and red-team scores remain blind prior to v3.0-core-frozen.",
        "controls_and_seen": {},
        "unseen_contract_smoke": {},
        "gates": {},
    }

    dumped_feature_chunks: List[np.ndarray] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Controls + Seen: full B_calib diagnostic, red-team, and feature dump for VIF
        for gid in CORE_CONTROL_IDS + CORE_SEEN_IDS:
            gen = build_core_generator(gid, accounts=calib)
            sw_path = tmp / f"{gid}.jsonl"
            ev_path = tmp / f"{gid}_eval.json"
            rt_path = tmp / f"{gid}_rt.json"
            feat_path = tmp / f"{gid}_feats.tsv"

            batch = run_generator_batch(gen, calib, seed=101, spec=spec, output_jsonl=sw_path)

            subprocess.run([
                "build/hw_eval_engine",
                "--input", str(sw_path),
                "--dict", "data/dicts/Dict_TW_Hybrid_500K.tsv",
                "--assets", "data/assets/split_c",
                "--out", str(ev_path),
                "--dump-features", str(feat_path),
            ], check=True)

            subprocess.run([
                "build/rt_engine",
                "--input", str(sw_path),
                "--dict", "data/dicts/Dict_TW_Hybrid_500K.tsv",
                "--assets", "data/assets/split_c",
                "--tw-lexicon", "data/assets/tw_attack_lexicon.json",
                "--ltr-weights", "data/assets/split_c/ltr_weights_tw.json",
                "--out", str(rt_path),
            ], check=True)

            ev = json.loads(ev_path.read_text(encoding="utf-8"))
            rt = json.loads(rt_path.read_text(encoding="utf-8"))

            mat = np.loadtxt(feat_path, delimiter="\t", skiprows=1, usecols=tuple(range(3, 3 + len(feature_names))))
            dumped_feature_chunks.append(mat)

            calib_report["controls_and_seen"][gid] = {
                "coverage": round(batch.coverage, 4),
                "low_coverage_flag": batch.low_coverage_flag,
                "t_load_ms": round(batch.t_load_ms, 2),
                "total_t_gen_ms": round(batch.total_t_gen_ms, 2),
                "S_sys_cond": ev["S_sys_cond"],
                "bottleneck": ev["bottleneck"],
                "typo_ed1_cand_rate": ev["typo_ed1_cand_rate"],
                "typo_ed1_acct_rate": ev["typo_ed1_acct_rate"],
                "rt_ltr_full_top1": rt["attackers"]["rt_ltr_full"]["Top1"],
                "rt_ltr_full_mean_rank": rt["attackers"]["rt_ltr_full"]["MeanRank"],
                "rt_ltr_full_abs_shift": rt["attackers"]["rt_ltr_full"]["AbsRankShift"],
                "rt_ltr_nodict_abs_shift": rt["attackers"]["rt_ltr_nodict"]["AbsRankShift"],
            }

        # 2. Unseen: STRICTLY contract + coverage + speed smoke test only (no score peeking)
        for gid in CORE_UNSEEN_IDS:
            gen = build_core_generator(gid, accounts=calib)
            sw_path = tmp / f"{gid}.jsonl"
            batch = run_generator_batch(gen, calib, seed=101, spec=spec, output_jsonl=sw_path)
            calib_report["unseen_contract_smoke"][gid] = {
                "coverage": round(batch.coverage, 4),
                "ok_count": batch.ok_count,
                "total_accounts": batch.total_accounts,
                "low_coverage_flag": batch.low_coverage_flag,
                "t_load_ms": round(batch.t_load_ms, 2),
                "total_t_gen_ms": round(batch.total_t_gen_ms, 2),
                "blind_to_calibration": True,
            }

    all_feats = np.vstack(dumped_feature_chunks)
    vif_report = compute_collinearity(all_feats, feature_names)
    vif_report.update(compute_within_group_rank_vif(dumped_feature_chunks, spec.k_sweetwords, feature_names))
    Path("docs/stage4_vif_report.json").write_text(
        json.dumps(vif_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    all_cov_ok = all(
        d["coverage"] >= spec.coverage_threshold
        for d in list(calib_report["controls_and_seen"].values()) + list(calib_report["unseen_contract_smoke"].values())
    )
    markov_cov = calib_report["controls_and_seen"]["gen_markov_2gram"]["coverage"]
    dist_typo = calib_report["controls_and_seen"]["gen_dist_tweaking"]["typo_ed1_cand_rate"]

    calib_report["gates"] = {
        "all_13_coverage_ge_95pct": all_cov_ok,
        "markov_2gram_coverage": markov_cov,
        "dist_tweaking_typo_ed1_zero": (dist_typo == 0.0),
        "max_vif_pearson": vif_report["max_vif_pearson"],
        "max_vif_spearman": vif_report["max_vif_spearman"],
    }

    Path("docs/stage4_calib_report.json").write_text(
        json.dumps(calib_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    split_a_files = sorted(Path("data/assets/split_a").glob("*"))
    sha_lines = [f"{sha256_file(p)}  {p.as_posix()}" for p in split_a_files if p.is_file()]
    Path("data/phase4_assets.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print("=== STAGE 4 B_CALIB SUMMARY (CONTROLS + SEEN) ===")
    print(f"{'Generator':<24} {'Cov':>6} {'S_sys':>7} {'Bottleneck':<12} {'ED<=1':>7} {'Top1':>7} {'|Shift|':>7} {'Gen(ms)':>8}")
    for gid, d in calib_report["controls_and_seen"].items():
        print(
            f"{gid:<24} {d['coverage']*100:5.1f}% {d['S_sys_cond']:7.4f} {d['bottleneck']:<12} "
            f"{d['typo_ed1_cand_rate']*100:6.2f}% {d['rt_ltr_full_top1']*100:6.2f}% "
            f"{d['rt_ltr_full_abs_shift']:7.3f} {d['total_t_gen_ms']:8.1f}"
        )
    print("\n=== STAGE 4 UNSEEN CONTRACT SMOKE (BLIND TO SCORES) ===")
    for gid, d in calib_report["unseen_contract_smoke"].items():
        print(
            f"{gid:<24} Cov={d['coverage']*100:5.1f}% ({d['ok_count']}/{d['total_accounts']}) "
            f"T_load={d['t_load_ms']:.1f}ms T_gen={d['total_t_gen_ms']:.1f}ms [BLIND]"
        )
    print("\n=== M=9 COLLINEARITY (VIF) ===")
    print("Pearson VIF :", vif_report["vif_pearson"])
    print("Spearman VIF:", vif_report["vif_spearman"])
    print("Within-Group Rank VIF:", vif_report["vif_within_group_rank"])
    print("Top pairs   :", vif_report["top_abs_spearman_pairs"][:5])
    print("\n=== GATES ===")
    print(json.dumps(calib_report["gates"], indent=2))


if __name__ == "__main__":
    main()
