from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Set


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tsv_pws(path: Path) -> Set[str]:
    out: Set[str] = set()
    with path.open("r", encoding="ascii") as fp:
        for line in fp:
            _, pw = line.rstrip("\n").split("\t", 1)
            out.add(pw)
    return out


def load_jsonl_pws(path: Path) -> list[str]:
    out: list[str] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            out.append(str(json.loads(line)["password"]))
    return out


def main() -> None:
    t0 = time.perf_counter()
    splits_dir = Path("data/splits")

    # 1. Exact cross-block zero-overlap verification
    set_b = load_tsv_pws(splits_dir / "split_b_pool.tsv")
    set_c = load_tsv_pws(splits_dir / "split_c_attack.tsv")

    ov_bc = len(set_b & set_c)
    ov_ab = 0
    ov_ac = 0
    count_a = 0
    with (splits_dir / "split_a_train.tsv").open("r", encoding="ascii") as fa:
        for line in fa:
            _, pw = line.rstrip("\n").split("\t", 1)
            count_a += 1
            if pw in set_b:
                ov_ab += 1
            if pw in set_c:
                ov_ac += 1

    # 2. Verify benchmark sets against A, C, and each other
    calib_list = load_jsonl_pws(splits_dir / "b_calib.jsonl")
    testu_list = load_jsonl_pws(splits_dir / "b_test_unique.jsonl")
    testz_list = load_jsonl_pws(splits_dir / "b_test_zipf.jsonl")

    set_calib = set(calib_list)
    set_testu = set(testu_list)
    set_testz = set(testz_list)

    ov_calib_testu = len(set_calib & set_testu)
    ov_testu_c = len(set_testu & set_c)
    ov_calib_c = len(set_calib & set_c)
    ov_testz_c = len(set_testz & set_c)
    # Whitelisted within-Split-B exception
    ov_testu_testz = len(set_testu & set_testz)

    # Also verify testu, calib, testz against Split A via streaming
    ov_testu_a = 0
    ov_calib_a = 0
    ov_testz_a = 0
    with (splits_dir / "split_a_train.tsv").open("r", encoding="ascii") as fa:
        for line in fa:
            _, pw = line.rstrip("\n").split("\t", 1)
            if pw in set_testu:
                ov_testu_a += 1
            if pw in set_calib:
                ov_calib_a += 1
            if pw in set_testz:
                ov_testz_a += 1

    assert ov_ab == 0 and ov_bc == 0 and ov_ac == 0, f"Cross-split leakage! AB={ov_ab}, BC={ov_bc}, AC={ov_ac}"
    assert len(set_calib) == len(calib_list) == 400, f"B_calib uniqueness/size mismatch: {len(set_calib)}/{len(calib_list)}"
    assert len(set_testu) == len(testu_list) == 2000, f"B_test_unique uniqueness/size mismatch: {len(set_testu)}/{len(testu_list)}"
    assert len(testz_list) == 2000, f"B_test_zipf size mismatch: {len(testz_list)}"
    assert ov_calib_testu == 0, f"B_calib and B_test_unique overlap: {ov_calib_testu}"
    assert ov_testu_a == 0 and ov_testu_c == 0, f"B_test_unique leakage into A/C: A={ov_testu_a}, C={ov_testu_c}"
    assert ov_calib_a == 0 and ov_calib_c == 0, f"B_calib leakage into A/C: A={ov_calib_a}, C={ov_calib_c}"
    assert ov_testz_a == 0 and ov_testz_c == 0, f"B_test_zipf leakage into A/C: A={ov_testz_a}, C={ov_testz_c}"

    # 3. Generate data/phase2_data.sha256
    artifacts = [
        Path("data/splits/split_a_train.tsv"),
        Path("data/splits/split_b_pool.tsv"),
        Path("data/splits/split_c_attack.tsv"),
        Path("data/splits/b_calib.jsonl"),
        Path("data/splits/b_test_unique.jsonl"),
        Path("data/splits/b_test_zipf.jsonl"),
        Path("data/dicts/Dict_INTL_500K.tsv"),
        Path("data/dicts/Dict_TW_Hybrid_500K.tsv"),
        Path("data/assets/tw_attack_lexicon.json"),
        Path("docs/tw_independence_audit.json"),
    ]
    lines = []
    for p in artifacts:
        digest = sha256_file(p)
        lines.append(f"{digest}  {p.as_posix()}")
    Path("data/phase2_data.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "split_sizes": {"split_a": count_a, "split_b": len(set_b), "split_c": len(set_c)},
        "cross_block_overlaps": {"A_inter_B": ov_ab, "B_inter_C": ov_bc, "A_inter_C": ov_ac},
        "benchmark_leakage_checks": {
            "calib_inter_testu": ov_calib_testu,
            "testu_inter_A": ov_testu_a,
            "testu_inter_C": ov_testu_c,
            "calib_inter_A": ov_calib_a,
            "calib_inter_C": ov_calib_c,
            "testz_inter_A": ov_testz_a,
            "testz_inter_C": ov_testz_c,
        },
        "whitelisted_exceptions": {
            "within_split_b_testu_inter_testz": ov_testu_testz,
            "note": "Explicitly permitted per data_spec_v3.1 (separate Level 1 / Level 2 tracks within Split B).",
        },
        "sha256_locked_files": len(artifacts),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
