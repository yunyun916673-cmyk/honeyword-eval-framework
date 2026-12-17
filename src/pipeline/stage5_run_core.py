from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

from src.generators.registry import ALL_CORE_GENERATOR_IDS, build_core_generator
from src.pipeline.contract_validator import ContractSpec
from src.pipeline.harness import run_generator_batch

DICT_PATHS = {
    "tw": "data/dicts/Dict_TW_Hybrid_500K.tsv",
    "intl": "data/dicts/Dict_INTL_500K.tsv",
}
LTR_PATHS = {
    "tw": "data/assets/split_c/ltr_weights_tw.json",
    "intl": "data/assets/split_c/ltr_weights_intl.json",
}


def load_accounts(path: Path, limit: int | None = None) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def run_worker(
    generator_id: str,
    benchmark_path: Path,
    out_dir: Path,
    seeds: List[int],
    dicts: List[str],
    k_target: int,
    limit: int | None,
    keep_sweetwords: bool,
    force: bool,
) -> None:
    """Isolated per-generator subprocess worker for unbiased T_load and Peak RSS."""
    accounts = load_accounts(benchmark_path, limit=limit)
    spec = ContractSpec.from_config("config/experiment_config.json")
    spec = ContractSpec(
        k_sweetwords=k_target,
        min_len=spec.min_len,
        max_len=spec.max_len,
        ascii_min=spec.ascii_min,
        ascii_max=spec.ascii_max,
        coverage_threshold=spec.coverage_threshold,
        timeout_ms_per_account=spec.timeout_ms_per_account,
    )

    gen = build_core_generator(generator_id, accounts=accounts)
    gen_dir = out_dir / generator_id
    gen_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        telemetry_path = gen_dir / f"s{seed}_telemetry.json"
        all_done = telemetry_path.exists() and all(
            (gen_dir / f"s{seed}_{dk}_eval.json").exists()
            and (gen_dir / f"s{seed}_{dk}_rt.json").exists()
            for dk in dicts
        )
        if all_done and not force:
            continue

        sw_dir = gen_dir / "sweetwords"
        if keep_sweetwords:
            sw_dir.mkdir(parents=True, exist_ok=True)
            sw_path = sw_dir / f"s{seed}.jsonl"
            tmp_ctx = None
        else:
            tmp_ctx = tempfile.TemporaryDirectory()
            sw_path = Path(tmp_ctx.name) / f"s{seed}.jsonl"

        try:
            batch = run_generator_batch(gen, accounts, seed=seed, spec=spec, output_jsonl=sw_path)
            telemetry = {
                "generator_id": generator_id,
                "seed": seed,
                "k_target": k_target,
                "total_accounts": batch.total_accounts,
                "ok_count": batch.ok_count,
                "insufficient_unique_count": batch.insufficient_unique_count,
                "format_error_count": batch.format_error_count,
                "timeout_count": batch.timeout_count,
                "coverage": round(batch.coverage, 6),
                "low_coverage_flag": batch.low_coverage_flag,
                "t_load_ms": round(batch.t_load_ms, 3),
                "total_t_gen_ms": round(batch.total_t_gen_ms, 3),
                "mean_t_gen_ms": round(batch.mean_t_gen_ms, 4),
                "max_peak_rss_mb": round(batch.max_peak_rss_mb, 2),
            }
            telemetry_path.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")

            for dk in dicts:
                ev_path = gen_dir / f"s{seed}_{dk}_eval.json"
                rt_path = gen_dir / f"s{seed}_{dk}_rt.json"
                ev_ranks_path = gen_dir / f"s{seed}_{dk}_eval_ranks.tsv"
                rt_ranks_path = gen_dir / f"s{seed}_{dk}_rt_ranks.tsv"

                subprocess.run([
                    "build/hw_eval_engine",
                    "--input", str(sw_path),
                    "--dict", DICT_PATHS[dk],
                    "--assets", "data/assets/split_c",
                    "--k-target", str(k_target),
                    "--out", str(ev_path),
                    "--dump-account-ranks", str(ev_ranks_path),
                ], check=True)

                subprocess.run([
                    "build/rt_engine",
                    "--input", str(sw_path),
                    "--dict", DICT_PATHS[dk],
                    "--assets", "data/assets/split_c",
                    "--tw-lexicon", "data/assets/tw_attack_lexicon.json",
                    "--ltr-weights", LTR_PATHS[dk],
                    "--k-target", str(k_target),
                    "--out", str(rt_path),
                    "--dump-ranks", str(rt_ranks_path),
                ], check=True)
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 Core Experiment Runner (supports --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="Safe pre-freeze dry-run on 20 B_calib accounts")
    parser.add_argument("--benchmark", type=str, default="data/splits/b_test_unique.jsonl")
    parser.add_argument("--out-dir", type=str, default="runs/stage5_core_unique")
    parser.add_argument("--generators", nargs="+", default=ALL_CORE_GENERATOR_IDS)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--dicts", nargs="+", choices=["tw", "intl"], default=["tw", "intl"])
    parser.add_argument("--k-target", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--keep-sweetwords", action="store_true", help="Retain sweetwords JSONL (needed for Level 2)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--worker", type=str, default=None, help="Internal flag: run single generator in isolated process")
    args = parser.parse_args()

    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))

    if args.dry_run:
        benchmark_path = Path("data/splits/b_calib.jsonl")
        out_dir = Path("runs/_stage4_dryrun")
        seeds = [101]
        dicts = ["tw", "intl"]
        limit = 20
        keep_sweetwords = False
        # Only dry-run Controls + Seen + 1 quick check (skip score printing on Unseen)
        generators = args.generators
    else:
        benchmark_path = Path(args.benchmark)
        out_dir = Path(args.out_dir)
        seeds = args.seeds if args.seeds is not None else cfg["seeds"]["eval_seeds"]
        dicts = args.dicts
        limit = args.limit
        keep_sweetwords = args.keep_sweetwords
        generators = args.generators

    if args.worker is not None:
        run_worker(
            generator_id=args.worker,
            benchmark_path=benchmark_path,
            out_dir=out_dir,
            seeds=seeds,
            dicts=dicts,
            k_target=args.k_target,
            limit=limit,
            keep_sweetwords=keep_sweetwords,
            force=args.force,
        )
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for gid in generators:
        cmd = [
            sys.executable, "-m", "src.pipeline.stage5_run_core",
            "--worker", gid,
            "--benchmark", str(benchmark_path),
            "--out-dir", str(out_dir),
            "--k-target", str(args.k_target),
            "--seeds", *[str(s) for s in seeds],
            "--dicts", *dicts,
        ]
        if limit is not None:
            cmd.extend(["--limit", str(limit)])
        if keep_sweetwords:
            cmd.append("--keep-sweetwords")
        if args.force:
            cmd.append("--force")
        print(f"[Orchestrator] Running isolated worker: {gid} (seeds={len(seeds)}, dicts={dicts}) ...", flush=True)
        subprocess.run(cmd, check=True)

    print(f"[Orchestrator] Completed {len(generators)} generators -> {out_dir}")


if __name__ == "__main__":
    main()
