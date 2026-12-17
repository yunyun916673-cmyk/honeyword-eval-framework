from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.generators.registry import ALL_CORE_GENERATOR_IDS, build_core_generator
from src.pipeline.contract_validator import ContractSpec, STATUS_OK
from src.pipeline.harness import run_generator_batch


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def evaluate_single_site_breach(records: List[Dict], k: int = 20) -> Dict[str, float]:
    """Compute Level 2 single-site cross-account frequency collision & D_KS_gfreq."""
    valid = [
        r for r in records
        if r.get("status") == STATUS_OK
        and isinstance(r.get("sweetwords"), list)
        and len(r["sweetwords"]) == k
        and isinstance(r.get("real_index"), int)
        and 0 <= r["real_index"] < k
    ]
    n_ok = len(valid)
    if n_ok == 0:
        return {}

    global_counts: Counter[str] = Counter()
    decoy_counts: Counter[str] = Counter()
    total_decoys = 0

    for r in valid:
        ridx = r["real_index"]
        for i, w in enumerate(r["sweetwords"]):
            global_counts[w] += 1
            if i != ridx:
                decoy_counts[w] += 1
                total_decoys += 1

    unique_decoys = len(decoy_counts)
    decoy_unique_rate = unique_decoys / float(total_decoys) if total_decoys > 0 else 0.0
    max_decoy_freq = max(decoy_counts.values()) if decoy_counts else 0

    acct_shared_decoy = 0
    sum_min_freq_top1 = 0.0
    sum_max_freq_top1 = 0.0
    sum_excl_ge3_top1 = 0.0
    sum_excl_ge3_rem = 0.0
    sum_u_mid = 0.0
    rank_mass = np.zeros(k, dtype=np.float64)

    for r in valid:
        sw = r["sweetwords"]
        ridx = r["real_index"]
        freqs = [global_counts[w] for w in sw]
        real_f = freqs[ridx]

        if any(freqs[i] >= 2 for i in range(k) if i != ridx):
            acct_shared_decoy += 1

        # 1. min_freq filter (exact expectation under uniform tie-breaking)
        min_f = min(freqs)
        if real_f == min_f:
            n_min = sum(1 for f in freqs if f == min_f)
            sum_min_freq_top1 += 1.0 / n_min

        # 2. max_freq reverse filter
        max_f = max(freqs)
        if real_f == max_f:
            n_max = sum(1 for f in freqs if f == max_f)
            sum_max_freq_top1 += 1.0 / n_max

        # 3. Conservative exclude high-duplicate (freq >= 3)
        surv = [i for i, f in enumerate(freqs) if f < 3]
        if not surv:
            # All 20 candidates have freq >= 3 -> fallback to full set
            sum_excl_ge3_rem += float(k)
            sum_excl_ge3_top1 += 1.0 / float(k)
        else:
            sum_excl_ge3_rem += float(len(surv))
            if ridx in surv:
                sum_excl_ge3_top1 += 1.0 / float(len(surv))

        # 4. Direction-free two-sided exchangeability D_KS_gfreq (deterministic tie-spreading)
        less = sum(1 for f in freqs if f < real_f)
        eq = sum(1 for f in freqs if f == real_f)
        mass = 1.0 / float(eq)
        rank_mass[less : less + eq] += mass
        u_mid = (less + 0.5 * eq) / float(k)
        sum_u_mid += u_mid

    cdf = np.cumsum(rank_mass / float(n_ok))
    ideal = np.arange(1, k + 1, dtype=np.float64) / float(k)
    d_ks_gfreq = float(np.max(np.abs(cdf - ideal)))

    return {
        "n_ok": float(n_ok),
        "decoy_unique_rate": decoy_unique_rate,
        "acct_shared_decoy_rate": acct_shared_decoy / float(n_ok),
        "max_decoy_freq": float(max_decoy_freq),
        "min_freq_top1": sum_min_freq_top1 / float(n_ok),
        "excl_ge3_top1": sum_excl_ge3_top1 / float(n_ok),
        "excl_ge3_rem_cands": sum_excl_ge3_rem / float(n_ok),
        "max_freq_top1": sum_max_freq_top1 / float(n_ok),
        "D_KS_gfreq": d_ks_gfreq,
        "Mean_u_mid": sum_u_mid / float(n_ok),
    }


def evaluate_cross_site_intersection(
    site_records_list: Sequence[List[Dict]],
    k: int = 20,
) -> Dict[str, float]:
    """Cross-site sweetword intersection across m independent breaches (100% password reuse)."""
    m = len(site_records_list)
    # Index by account_id
    by_acct: List[Dict[str, Tuple[str, set]]] = []
    for recs in site_records_list:
        d: Dict[str, Tuple[str, set]] = {}
        for r in recs:
            if r.get("status") == STATUS_OK and isinstance(r.get("sweetwords"), list) and len(r["sweetwords"]) == k:
                d[str(r["account_id"])] = (str(r["real_password"]), set(r["sweetwords"]))
        by_acct.append(d)

    common_ids = set(by_acct[0].keys())
    for d in by_acct[1:]:
        common_ids &= set(d.keys())

    n = len(common_ids)
    if n == 0:
        return {}

    sum_size = 0.0
    exact_lock = 0
    sum_exp_top1 = 0.0
    for aid in common_ids:
        real_pw = by_acct[0][aid][0]
        inter = set(by_acct[0][aid][1])
        for s_idx in range(1, m):
            inter &= by_acct[s_idx][aid][1]
        sz = len(inter)
        sum_size += float(sz)
        if sz == 1 and real_pw in inter:
            exact_lock += 1
        if sz > 0 and real_pw in inter:
            sum_exp_top1 += 1.0 / float(sz)

    return {
        "n_accounts": float(n),
        "mean_inter_size": sum_size / float(n),
        "exact_lock_rate": exact_lock / float(n),
        "expected_top1": sum_exp_top1 / float(n),
    }


def mean_dicts(dicts: List[Dict[str, float]]) -> Dict[str, float]:
    keys = list(dicts[0].keys())
    return {k: round(float(np.mean([d[k] for d in dicts])), 6) for k in keys}


def main() -> None:
    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    seeds: List[int] = cfg["seeds"]["eval_seeds"]
    k = int(cfg["data_spec"]["k_sweetwords"])
    spec = ContractSpec.from_config("config/experiment_config.json")

    zipf_accounts = load_jsonl(Path("data/splits/b_test_zipf.jsonl"))
    unique_dir = Path("runs/stage5_core_unique")
    out_dir = Path("runs/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint seed groupings for cross-site intersection (using the 10 independent seeds)
    m_groups = {
        2: [(seeds[0], seeds[1]), (seeds[2], seeds[3]), (seeds[4], seeds[5]), (seeds[6], seeds[7]), (seeds[8], seeds[9])],
        3: [(seeds[0], seeds[1], seeds[2]), (seeds[3], seeds[4], seeds[5]), (seeds[6], seeds[7], seeds[8])],
        5: [(seeds[0], seeds[1], seeds[2], seeds[3], seeds[4]), (seeds[5], seeds[6], seeds[7], seeds[8], seeds[9])],
    }

    results: Dict[str, object] = {
        "stage": "stage5_level2_h5",
        "seeds": seeds,
        "k_sweetwords": k,
        "single_site_unique": {},
        "single_site_zipf": {},
        "dual_pool_delta_zipf_minus_unique": {},
        "cross_site_unique": {},
    }

    for gid in ALL_CORE_GENERATOR_IDS:
        print(f"[Level 2] Evaluating {gid} (unique + zipf + cross-site) ...", flush=True)
        # 1. Load saved unique sweetwords across 10 seeds
        uniq_recs_by_seed: Dict[int, List[Dict]] = {}
        uniq_metrics: List[Dict[str, float]] = []
        for s in seeds:
            sw_path = unique_dir / gid / "sweetwords" / f"s{s}.jsonl"
            recs = load_jsonl(sw_path)
            uniq_recs_by_seed[s] = recs
            uniq_metrics.append(evaluate_single_site_breach(recs, k=k))
        uniq_avg = mean_dicts(uniq_metrics)
        results["single_site_unique"][gid] = uniq_avg

        # 2. Cross-site intersection on unique pool (m in {2, 3, 5})
        cs_out: Dict[str, Dict[str, float]] = {}
        for m, groups in m_groups.items():
            g_metrics = [
                evaluate_cross_site_intersection([uniq_recs_by_seed[s] for s in grp], k=k)
                for grp in groups
            ]
            cs_out[f"m={m}"] = mean_dicts(g_metrics)
        results["cross_site_unique"][gid] = cs_out

        # Free memory before running zipf pool
        uniq_recs_by_seed.clear()

        # 3. Run Zipf duplicate pool across 10 seeds (streamed via temp files to save disk)
        gen = build_core_generator(gid, accounts=zipf_accounts)
        zipf_metrics: List[Dict[str, float]] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for s in seeds:
                sw_path = tmp / f"s{s}.jsonl"
                run_generator_batch(gen, zipf_accounts, seed=s, spec=spec, output_jsonl=sw_path)
                recs = load_jsonl(sw_path)
                zipf_metrics.append(evaluate_single_site_breach(recs, k=k))
        zipf_avg = mean_dicts(zipf_metrics)
        results["single_site_zipf"][gid] = zipf_avg

        # 4. Dual-pool difference (Zipf - Unique)
        results["dual_pool_delta_zipf_minus_unique"][gid] = {
            metric: round(zipf_avg[metric] - uniq_avg[metric], 6)
            for metric in ["min_freq_top1", "excl_ge3_top1", "max_freq_top1", "D_KS_gfreq", "Mean_u_mid", "max_decoy_freq"]
        }

    json_path = out_dir / "stage5_level2_h5.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Markdown report
    lines = [
        "# Stage 5B: Level 2 Dual-Pool (Unique vs. Zipf) & Cross-Site Intersection (H5)",
        "",
        "## 1. Single-Site Cross-Account Collision: `B_test_unique` vs. `B_test_zipf` (10-seed mean)",
        "",
        "| Generator | Pool | Decoy Uniq% | Shared Acct% | Max Freq | min_freq Top1 | excl_ge3 Top1 (Rem) | max_freq Top1 | D_KS_gfreq | Mean u_mid |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gid in ALL_CORE_GENERATOR_IDS:
        for pname, store in [("Unique", results["single_site_unique"]), ("Zipf", results["single_site_zipf"])]:
            d = store[gid]
            lines.append(
                f"| `{gid}` | {pname} | {d['decoy_unique_rate']*100:.2f}% | {d['acct_shared_decoy_rate']*100:.2f}% | "
                f"{d['max_decoy_freq']:.1f} | {d['min_freq_top1']*100:.2f}% | "
                f"{d['excl_ge3_top1']*100:.2f}% ({d['excl_ge3_rem_cands']:.1f}) | "
                f"{d['max_freq_top1']*100:.2f}% | {d['D_KS_gfreq']:.4f} | {d['Mean_u_mid']:.3f} |"
            )

    lines.extend([
        "",
        "## 2. Cross-Site Sweetword Intersection (`B_test_unique`, 100% password reuse)",
        "",
        "| Generator | m=2 E[\\|I\\|] | m=2 Lock% | m=2 E[1/\\|I\\|] | m=3 Lock% | m=3 E[1/\\|I\\|] | m=5 Lock% | m=5 E[1/\\|I\\|] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for gid in ALL_CORE_GENERATOR_IDS:
        c2 = results["cross_site_unique"][gid]["m=2"]
        c3 = results["cross_site_unique"][gid]["m=3"]
        c5 = results["cross_site_unique"][gid]["m=5"]
        lines.append(
            f"| `{gid}` | {c2['mean_inter_size']:.2f} | {c2['exact_lock_rate']*100:.2f}% | {c2['expected_top1']*100:.2f}% | "
            f"{c3['exact_lock_rate']*100:.2f}% | {c3['expected_top1']*100:.2f}% | "
            f"{c5['exact_lock_rate']*100:.2f}% | {c5['expected_top1']*100:.2f}% |"
        )

    md_path = out_dir / "stage5_level2_h5.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Level 2] Saved -> {json_path} and {md_path}")


if __name__ == "__main__":
    main()
