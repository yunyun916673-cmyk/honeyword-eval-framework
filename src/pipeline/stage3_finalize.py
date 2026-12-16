from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from src.generators.controls import (
    CtrlNegRandAsciiGenerator,
    CtrlNegStar1Generator,
    CtrlPosEmpiricalGenerator,
)
from src.pipeline.contract_validator import ContractSpec
from src.pipeline.harness import run_generator_batch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    calib = [json.loads(line) for line in Path("data/splits/b_calib.jsonl").read_text(encoding="utf-8").splitlines()]
    spec = ContractSpec.from_config("config/experiment_config.json")

    generators = [
        CtrlPosEmpiricalGenerator(calib),
        CtrlNegStar1Generator(),
        CtrlNegRandAsciiGenerator(),
    ]

    report = {
        "stage": "stage3_closure",
        "benchmark": "b_calib (N=400, seed=101, dict=TW)",
        "controls": {},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for gen in generators:
            sw_path = tmp / f"{gen.generator_id}.jsonl"
            ev_path = tmp / f"{gen.generator_id}_eval.json"
            rt_path = tmp / f"{gen.generator_id}_rt.json"

            batch = run_generator_batch(gen, calib, seed=101, spec=spec, output_jsonl=sw_path)
            subprocess.run([
                "build/hw_eval_engine",
                "--input", str(sw_path),
                "--dict", "data/dicts/Dict_TW_Hybrid_500K.tsv",
                "--assets", "data/assets/split_c",
                "--out", str(ev_path),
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
            report["controls"][gen.generator_id] = {
                "coverage": round(batch.coverage, 4),
                "S_sys_cond": ev["S_sys_cond"],
                "bottleneck": ev["bottleneck"],
                "typo_ed1_cand_rate": ev["typo_ed1_cand_rate"],
                "typo_ed1_acct_rate": ev["typo_ed1_acct_rate"],
                "rt_ltr_full": rt["attackers"]["rt_ltr_full"],
                "rt_ltr_nodict": rt["attackers"]["rt_ltr_nodict"],
                "rt_geom": rt["attackers"]["rt_geom"],
            }

    Path("docs/stage3_calib_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Lock Split-C assets SHA-256
    split_c_files = [
        Path("data/assets/split_c/markov_o2.bin"),
        Path("data/assets/split_c/markov_o3.bin"),
        Path("data/assets/split_c/markov_o4.bin"),
        Path("data/assets/split_c/pcfg_struct.tsv"),
        Path("data/assets/split_c/pcfg_term.tsv"),
        Path("data/assets/split_c/ltr_weights_tw.json"),
        Path("data/assets/split_c/ltr_weights_intl.json"),
    ]
    lines = [f"{sha256_file(p)}  {p.as_posix()}" for p in split_c_files]
    Path("data/phase3_split_c.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
