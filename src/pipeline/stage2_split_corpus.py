from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


def is_valid_ascii_bytes(pw: bytes, min_len: int, max_len: int, lo: int, hi: int) -> bool:
    n = len(pw)
    if n < min_len or n > max_len:
        return False
    for b in pw:
        if b < lo or b > hi:
            return False
    return True


def parse_withcount_line(raw: bytes) -> tuple[int, bytes] | None:
    line = raw.rstrip(b"\r\n").lstrip(b" ")
    if not line:
        return None
    parts = line.split(b" ", 1)
    if len(parts) != 2:
        return None
    cnt_b, pw_b = parts
    if not cnt_b.isdigit():
        return None
    return int(cnt_b), pw_b


def route_bucket(pw: bytes, seed_key: bytes) -> int:
    # Deterministic cryptographic hash -> [0, 999]
    digest = hashlib.blake2b(pw, digest_size=8, key=seed_key).digest()
    return int.from_bytes(digest, "big") % 1000


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    seed = int(cfg["seeds"]["data_split_seed"])
    ds = cfg["data_spec"]
    min_len, max_len = int(ds["min_len"]), int(ds["max_len"])
    lo, hi = int(ds["ascii_min"]), int(ds["ascii_max"])
    seed_key = f"hwv3_split_{seed}".encode("ascii")

    raw_phpbb = Path("data/raw/phpbb-withcount.txt")
    raw_rockyou = Path("data/raw/rockyou-withcount.txt")
    out_dir = Path("data/splits")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load smaller phpBB corpus into memory for exact count merging
    phpbb_counts: dict[bytes, int] = {}
    phpbb_raw_lines = 0
    phpbb_valid_lines = 0
    with raw_phpbb.open("rb") as fp:
        for raw in fp:
            phpbb_raw_lines += 1
            parsed = parse_withcount_line(raw)
            if parsed is None:
                continue
            cnt, pw = parsed
            if is_valid_ascii_bytes(pw, min_len, max_len, lo, hi):
                phpbb_counts[pw] = phpbb_counts.get(pw, 0) + cnt
                phpbb_valid_lines += 1

    print(f"[S2-1] Loaded phpBB: raw={phpbb_raw_lines:,}, valid_unique={len(phpbb_counts):,}")

    # 2. Stream RockYou, merge overlapping phpBB counts, and route deterministically
    stats = {
        "seed": seed,
        "split_ratios": {"split_a": 0.50, "split_b": 0.10, "split_c": 0.40},
        "rockyou_raw_lines": 0,
        "rockyou_valid_lines": 0,
        "phpbb_raw_lines": phpbb_raw_lines,
        "phpbb_valid_lines": phpbb_valid_lines,
        "phpbb_overlap_with_rockyou": 0,
        "splits": {
            "split_a": {"lines": 0, "total_count": 0},
            "split_b": {"lines": 0, "total_count": 0},
            "split_c": {"lines": 0, "total_count": 0},
        },
    }

    p_a = out_dir / "split_a_train.tsv"
    p_b = out_dir / "split_b_pool.tsv"
    p_c = out_dir / "split_c_attack.tsv"

    with p_a.open("wb", buffering=1 << 20) as fa, \
         p_b.open("wb", buffering=1 << 20) as fb, \
         p_c.open("wb", buffering=1 << 20) as fc:

        def write_entry(pw: bytes, cnt: int) -> None:
            bkt = route_bucket(pw, seed_key)
            row = f"{cnt}\t".encode("ascii") + pw + b"\n"
            if bkt < 500:
                fa.write(row)
                stats["splits"]["split_a"]["lines"] += 1
                stats["splits"]["split_a"]["total_count"] += cnt
            elif bkt < 600:
                fb.write(row)
                stats["splits"]["split_b"]["lines"] += 1
                stats["splits"]["split_b"]["total_count"] += cnt
            else:
                fc.write(row)
                stats["splits"]["split_c"]["lines"] += 1
                stats["splits"]["split_c"]["total_count"] += cnt

        with raw_rockyou.open("rb") as fp:
            for raw in fp:
                stats["rockyou_raw_lines"] += 1
                parsed = parse_withcount_line(raw)
                if parsed is None:
                    continue
                cnt, pw = parsed
                if not is_valid_ascii_bytes(pw, min_len, max_len, lo, hi):
                    continue
                stats["rockyou_valid_lines"] += 1
                extra = phpbb_counts.pop(pw, 0)
                if extra > 0:
                    stats["phpbb_overlap_with_rockyou"] += 1
                    cnt += extra
                write_entry(pw, cnt)

        # Remaining phpBB-only passwords
        for pw, cnt in phpbb_counts.items():
            write_entry(pw, cnt)

    elapsed = time.perf_counter() - t0
    stats["elapsed_sec"] = round(elapsed, 2)
    (out_dir / "split_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
