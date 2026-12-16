from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

from zxcvbn import zxcvbn


# Public MOI Taiwan top surnames (Romanized) & major Taiwan place names
MOI_SURNAMES = [
    "chen", "lin", "huang", "chang", "lee", "wang", "wu", "liu", "tsai", "yang",
    "hsu", "cheng", "hsieh", "kuo", "hung", "chiu", "tseng", "liao", "lai", "chou",
    "yeh", "su", "chuang", "lu", "chiang", "ho", "kao", "lo", "hsiao", "pan",
    "chu", "chien", "chung", "peng", "yu", "chan", "hu", "shih", "shen", "wei",
    "fang", "sung", "ma", "fan", "liang", "ko", "tsou", "tung", "tang", "hsueh",
    "fu", "yen", "yuan", "teng", "tu", "chao", "sun", "wen", "dai", "ku",
]

TW_MAJOR_PLACES = [
    "taiwan", "taipei", "taichung", "kaohsiung", "tainan", "hsinchu", "taoyuan",
    "keelung", "chiayi", "changhua", "nantou", "yunlin", "pingtung", "yilan",
    "hualien", "taitung", "penghu", "kinmen", "matsu", "formosa", "banqiao",
    "zhonghe", "yonghe", "xindian", "tamsui", "danshui", "beitou", "neihu",
    "daan", "xinyi", "shilin", "songshan", "wanhua", "fengyuan", "zuoying",
    "anping", "sunmoon", "alishan", "kenting", "taroko", "jiufen", "miaoli",
]

TW_CLASSIC_ZHUYIN_PATTERNS = (
    "ji394su3", "su3cl3", "rup4", "vul3", "au4a83", "2u04", "bj4", "dj4", "5j/",
)

RE_INTL_STRUCT = re.compile(r"^[A-Za-z]{4,14}[0-9]{2,4}[!@#$%^&*_?]?$")
RE_TW_MOBILE = re.compile(r"^09[0-9]{8}$")
RE_ZHUYIN_LIKE = re.compile(r"^[a-z0-9;,./-]{6,14}$")
RE_HAS_ZHUYIN_PUNCT = re.compile(r"[;,./-]")
RE_ALPHA_PREFIX = re.compile(r"^([A-Za-z]{4,14})")
RE_PURE_ALPHA = re.compile(r"^[a-z]{4,14}$")


def is_valid_ascii_str(s: str, min_len: int = 6, max_len: int = 32) -> bool:
    n = len(s)
    if n < min_len or n > max_len:
        return False
    return all(33 <= ord(ch) <= 126 for ch in s)


def hash_split_50_50(items: List[str], salt: str) -> Tuple[List[str], List[str]]:
    """Deterministic disjoint 50/50 split -> (synth_only, attack_only)."""
    uniq = sorted(set(items))
    synth, attack = [], []
    for item in uniq:
        h = hashlib.blake2b(f"{salt}:{item}".encode("utf-8"), digest_size=4).digest()
        if int.from_bytes(h, "big") % 2 == 0:
            synth.append(item)
        else:
            attack.append(item)
    return synth, attack


def load_tw_raw_sources() -> Dict[str, List[str]]:
    raw_dir = Path("data/raw/tw_sources")
    zhuyin_tokens: List[str] = []
    pinyin_places: List[str] = list(TW_MAJOR_PLACES)
    slang_tokens: List[str] = []

    official_path = raw_dir / "taiwan_official_data_lines.txt"
    if official_path.exists():
        for line in official_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            tok = line.strip().lower()
            if not tok or not all(33 <= ord(c) <= 126 for c in tok):
                continue
            if RE_PURE_ALPHA.match(tok) and 4 <= len(tok) <= 12:
                pinyin_places.append(tok)
            elif 4 <= len(tok) <= 12 and RE_HAS_ZHUYIN_PUNCT.search(tok) and any(c.isalpha() for c in tok):
                zhuyin_tokens.append(tok)

    slang_path = raw_dir / "taiwan_slang_words.txt"
    if slang_path.exists():
        for line in slang_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            for piece in re.findall(r"[A-Za-z][A-Za-z0-9]{3,11}", line):
                slang_tokens.append(piece.lower())

    for gfile in sorted(raw_dir.glob("*GoogleTrends*.txt")):
        for line in gfile.read_text(encoding="utf-8", errors="ignore").splitlines():
            for piece in re.findall(r"[A-Za-z][A-Za-z0-9]{3,11}", line):
                slang_tokens.append(piece.lower())

    # Deduplicate and cap massive raw pools deterministically
    return {
        "surnames": sorted(set(MOI_SURNAMES)),
        "places_pinyin": sorted(set(pinyin_places)),
        "zhuyin_tokens": sorted(set(zhuyin_tokens)),
        "slang_trends": sorted(set(slang_tokens)),
    }


def apply_synth_template(tpl_id: str, root: str, is_zhuyin: bool, rng: random.Random) -> str:
    # Synthetic-only templates (disjoint from attack templates)
    if tpl_id == "S1_roc_yymmdd":
        roc_yr = rng.randint(70, 114)
        mm = rng.randint(1, 12)
        dd = rng.randint(1, 28)
        return f"{root}{roc_yr:02d}{mm:02d}{dd:02d}"
    if tpl_id == "S2_underscore_mmdd":
        mm = rng.randint(1, 12)
        dd = rng.randint(1, 28)
        return f"{root}_{mm:02d}{dd:02d}"
    if tpl_id == "S3_even_year":
        yr = rng.randrange(1976, 2026, 2)
        return f"{root}{yr}"
    if tpl_id == "S4_bang_2d":
        return f"{root}!{rng.randint(10, 99)}"
    if tpl_id == "S5_cap_3d":
        return f"{root.capitalize()}{rng.randint(100, 999)}"
    if tpl_id == "S6_zhuyin_mmdd":
        mm = rng.randint(1, 12)
        dd = rng.randint(1, 28)
        return f"{root}{mm:02d}{dd:02d}"
    if tpl_id == "S7_mobile_even_op":
        # Even third digit (090, 092, 094, 096, 098)
        op = rng.choice([0, 2, 4, 6, 8])
        return f"09{op}{rng.randint(1000000, 9999999)}"
    return f"{root}{rng.randint(1000, 9999)}"


def expand_attack_templates(root: str, is_zhuyin: bool) -> List[str]:
    # Attack-only templates (strictly disjoint from synth templates)
    out: List[str] = []
    if is_zhuyin:
        for suf in ("123", "1234", "520", "888", "1995", "1997", "1999", "2001", "2003", "2005"):
            out.append(f"{root}{suf}")
        out.append(root)
    else:
        for yr in range(1975, 2026, 2):  # Odd years only (synth uses even years)
            out.append(f"{root}{yr}")
        for suf in ("123", "1234", "520", "1314", "888", "666", "007", "@88", "@99"):
            out.append(f"{root}{suf}")
        out.append(root)
    return [w for w in out if is_valid_ascii_str(w)]


def is_high_entropy_pw(pw: str) -> bool:
    if len(pw) < 12:
        return False
    classes = (
        any(c.islower() for c in pw)
        + any(c.isupper() for c in pw)
        + any(c.isdigit() for c in pw)
        + any(not c.isalnum() for c in pw)
    )
    if classes < 3:
        return False
    cnt = Counter(pw)
    n = len(pw)
    ent = -sum((v / n) * math.log2(v / n) for v in cnt.values())
    return ent >= 3.3


def make_strong_random_pw(rng: random.Random) -> str:
    lower = "abcdefghijklmnopqrstuvwxyz"
    upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    digits = "0123456789"
    syms = "!@#$%^&*()-_=+[]{}|;:,.<>?"
    alphabet = lower + upper + digits + syms
    length = rng.randint(13, 18)
    chars = [rng.choice(lower), rng.choice(upper), rng.choice(digits), rng.choice(syms)]
    chars += [rng.choice(alphabet) for _ in range(length - 4)]
    rng.shuffle(chars)
    return "".join(chars)


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    seed = int(cfg["seeds"]["data_split_seed"])
    rng = random.Random(seed)
    dict_size = int(cfg["data_spec"]["dict_size"])
    w_intl = float(cfg["data_spec"]["tw_hybrid_weights"]["intl"])
    w_tw = float(cfg["data_spec"]["tw_hybrid_weights"]["tw"])

    splits_dir = Path("data/splits")
    dicts_dir = Path("data/dicts")
    assets_dir = Path("data/assets")
    dicts_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. S2-2: Strict Disjoint Split of Taiwan Roots & Templates
    # ------------------------------------------------------------------
    raw_tw = load_tw_raw_sources()
    tw_synth_roots: Dict[str, List[str]] = {}
    tw_attack_roots: Dict[str, List[str]] = {}
    overlap_audit: Dict[str, Dict[str, float | int]] = {}

    for cat, items in raw_tw.items():
        s_list, a_list = hash_split_50_50(items, salt=f"tw_{seed}_{cat}")
        tw_synth_roots[cat] = s_list
        tw_attack_roots[cat] = a_list
        ov = len(set(s_list) & set(a_list))
        overlap_audit[cat] = {
            "total_unique": len(s_list) + len(a_list),
            "synth_only_count": len(s_list),
            "attack_only_count": len(a_list),
            "overlap_count": ov,
            "overlap_rate": ov / max(1, len(s_list) + len(a_list)),
        }

    synth_templates = [
        "S1_roc_yymmdd", "S2_underscore_mmdd", "S3_even_year",
        "S4_bang_2d", "S5_cap_3d", "S6_zhuyin_mmdd", "S7_mobile_even_op",
    ]
    attack_templates = [
        "A1_odd_year", "A2_suffix_123_1234", "A3_suffix_520_1314",
        "A4_suffix_888_666", "A5_at_2d", "A6_zhuyin_odd_year", "A7_mobile_odd_op",
    ]
    tpl_ov = len(set(synth_templates) & set(attack_templates))

    # Save attacker-side Taiwan lexicon ONLY (for rt_tw_rules & Dict_TW_Hybrid_500K)
    attack_lexicon = {
        "seed": seed,
        "roots": tw_attack_roots,
        "templates": attack_templates,
    }
    (assets_dir / "tw_attack_lexicon.json").write_text(
        json.dumps(attack_lexicon, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    attack_root_set: Set[str] = set()
    for cat in ("surnames", "places_pinyin", "zhuyin_tokens"):
        attack_root_set.update(tw_attack_roots[cat])
    synth_root_set: Set[str] = set()
    for cat in ("surnames", "places_pinyin", "zhuyin_tokens"):
        synth_root_set.update(tw_synth_roots[cat])
    all_major_tw_surnames_places = set(MOI_SURNAMES) | set(TW_MAJOR_PLACES)

    print(f"[S2-2] Taiwan disjoint split complete. Root categories: {list(overlap_audit.keys())}")

    # ------------------------------------------------------------------
    # 2. Load Split B pool & classify candidate pools
    # ------------------------------------------------------------------
    split_b_pws: List[str] = []
    split_b_counts: List[int] = []
    split_b_set: Set[str] = set()

    cand_weak: List[Tuple[int, str]] = []
    cand_intl_struct: List[Tuple[int, str]] = []
    cand_tw_nat_covered: List[str] = []
    cand_tw_nat_unseen_root: List[str] = []
    cand_strong: List[str] = []

    with (splits_dir / "split_b_pool.tsv").open("r", encoding="ascii") as fb:
        for line in fb:
            cnt_s, pw = line.rstrip("\n").split("\t", 1)
            cnt = int(cnt_s)
            split_b_pws.append(pw)
            split_b_counts.append(cnt)
            split_b_set.add(pw)

            pw_low = pw.lower()
            if cnt >= 25:
                cand_weak.append((cnt, pw))
            if RE_INTL_STRUCT.match(pw) and cnt >= 2:
                cand_intl_struct.append((cnt, pw))
            if is_high_entropy_pw(pw):
                cand_strong.append(pw)

            # Natural Taiwan pattern screening inside Split B
            matched_tw_nat = False
            uses_attack_root = False
            if RE_TW_MOBILE.match(pw):
                matched_tw_nat = True
                uses_attack_root = (pw[2] in "13579")
            elif any(pat in pw_low for pat in TW_CLASSIC_ZHUYIN_PATTERNS):
                matched_tw_nat = True
                uses_attack_root = False
            else:
                m = RE_ALPHA_PREFIX.match(pw_low)
                if m:
                    prefix = m.group(1)
                    rest = pw_low[len(prefix):]
                    has_num_tail = rest.isdigit() and len(rest) in (2, 3, 4, 6, 8)
                    if prefix in all_major_tw_surnames_places and (has_num_tail or prefix in TW_MAJOR_PLACES):
                        matched_tw_nat = True
                        uses_attack_root = (prefix in attack_root_set)

            if matched_tw_nat:
                if uses_attack_root:
                    cand_tw_nat_covered.append(pw)
                else:
                    cand_tw_nat_unseen_root.append(pw)

    print(
        f"[S2-3] Split B loaded ({len(split_b_pws):,}). "
        f"Pools: weak={len(cand_weak):,}, intl_struct={len(cand_intl_struct):,}, "
        f"tw_nat_covered={len(cand_tw_nat_covered):,}, tw_nat_unseen={len(cand_tw_nat_unseen_root):,}, "
        f"strong={len(cand_strong):,}"
    )

    # Load Split A & Split C sets ONLY to ensure any synthetic sample in B has ZERO collision with A or C
    # (never peeking at A/C to select or score anything; pure collision guard for synthetic strings)
    ac_guard: Set[str] = set()
    for fname in ("split_a_train.tsv", "split_c_attack.tsv"):
        with (splits_dir / fname).open("r", encoding="ascii") as fp:
            for line in fp:
                _, pw = line.rstrip("\n").split("\t", 1)
                ac_guard.add(pw)

    # ------------------------------------------------------------------
    # 3. Build B_calib (400) and B_test_unique (2,000) with disjoint passwords
    # ------------------------------------------------------------------
    used_b_pws: Set[str] = set()

    def build_benchmark_set(
        prefix_id: str,
        quotas: Dict[str, int],
        tw_covered_target: int,
        tw_nat_unseen_target: int,
    ) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
        records: List[Dict[str, object]] = []
        tw_meta_counts = {
            "natural_split_b_rule_covered": 0,
            "natural_split_b_unseen_root": 0,
            "synthetic_disjoint_unseen_root": 0,
            "strong_natural_split_b": 0,
            "strong_synthetic": 0,
        }

        def add_rec(pw: str, stratum: str, extra: Dict[str, object] | None = None) -> bool:
            if pw in used_b_pws or not is_valid_ascii_str(pw):
                return False
            used_b_pws.add(pw)
            z_score = int(zxcvbn(pw)["score"])
            rec: Dict[str, object] = {
                "account_id": f"{prefix_id}_{len(records)+1:04d}",
                "password": pw,
                "stratum": stratum,
                "zxcvbn_score": z_score,
            }
            if extra:
                rec.update(extra)
            records.append(rec)
            return True

        # (a) T2_weak (prefer zxcvbn <= 1 high-frequency Split B)
        cand_weak_sorted = [pw for _, pw in sorted(cand_weak, key=lambda x: -x[0])]
        rng.shuffle(cand_weak_sorted[: min(len(cand_weak_sorted), 8000)])
        added = 0
        for pw in cand_weak_sorted:
            if added >= quotas["T2_weak"]:
                break
            if pw in used_b_pws:
                continue
            if int(zxcvbn(pw)["score"]) <= 1:
                if add_rec(pw, "T2_weak"):
                    added += 1

        # (b) T2_intl_struct
        rng.shuffle(cand_intl_struct)
        added = 0
        for _, pw in cand_intl_struct:
            if added >= quotas["T2_intl_struct"]:
                break
            if add_rec(pw, "T2_intl_struct"):
                added += 1

        # (c) T2_tw_local: controlled mix of natural_split_b + synthetic_disjoint
        rng.shuffle(cand_tw_nat_covered)
        rng.shuffle(cand_tw_nat_unseen_root)

        added_tw = 0
        for pw in cand_tw_nat_covered:
            if tw_meta_counts["natural_split_b_rule_covered"] >= tw_covered_target:
                break
            if add_rec(pw, "T2_tw_local", {"tw_source": "natural_split_b", "tw_eval_subset": "rule_covered"}):
                tw_meta_counts["natural_split_b_rule_covered"] += 1
                added_tw += 1

        for pw in cand_tw_nat_unseen_root:
            if tw_meta_counts["natural_split_b_unseen_root"] >= tw_nat_unseen_target:
                break
            if add_rec(pw, "T2_tw_local", {"tw_source": "natural_split_b", "tw_eval_subset": "unseen_root_gen"}):
                tw_meta_counts["natural_split_b_unseen_root"] += 1
                added_tw += 1

        # Fill remaining T2_tw_local strictly from synth_only roots x synth_only templates
        synth_surnames = tw_synth_roots["surnames"]
        synth_places = tw_synth_roots["places_pinyin"]
        synth_zhuyin = tw_synth_roots["zhuyin_tokens"]
        synth_slang = tw_synth_roots["slang_trends"]
        attempts = 0
        while added_tw < quotas["T2_tw_local"] and attempts < 50000:
            attempts += 1
            mode = rng.random()
            if mode < 0.35 and synth_surnames:
                root = rng.choice(synth_surnames)
                tpl = rng.choice(["S1_roc_yymmdd", "S2_underscore_mmdd", "S3_even_year", "S4_bang_2d", "S5_cap_3d"])
                pw = apply_synth_template(tpl, root, False, rng)
            elif mode < 0.60 and synth_places:
                root = rng.choice(synth_places)
                tpl = rng.choice(["S1_roc_yymmdd", "S2_underscore_mmdd", "S3_even_year", "S5_cap_3d"])
                pw = apply_synth_template(tpl, root, False, rng)
            elif mode < 0.85 and synth_zhuyin:
                root = rng.choice(synth_zhuyin)
                pw = apply_synth_template("S6_zhuyin_mmdd", root, True, rng)
            elif mode < 0.93:
                pw = apply_synth_template("S7_mobile_even_op", "", False, rng)
            else:
                root = rng.choice(synth_slang if synth_slang else synth_surnames)
                pw = apply_synth_template("S3_even_year", root, False, rng)

            if not is_valid_ascii_str(pw) or pw in ac_guard or pw in used_b_pws:
                continue
            # Ensure synthesized password does not accidentally match any attacker root prefix
            m = RE_ALPHA_PREFIX.match(pw.lower())
            if m and m.group(1) in attack_root_set:
                continue
            if add_rec(pw, "T2_tw_local", {"tw_source": "synthetic_disjoint", "tw_eval_subset": "unseen_root_gen"}):
                tw_meta_counts["synthetic_disjoint_unseen_root"] += 1
                added_tw += 1

        # (d) T2_strong_rand (zxcvbn == 4)
        rng.shuffle(cand_strong)
        added_strong = 0
        for pw in cand_strong:
            if added_strong >= quotas["T2_strong_rand"]:
                break
            if pw in used_b_pws:
                continue
            if int(zxcvbn(pw)["score"]) == 4:
                if add_rec(pw, "T2_strong_rand", {"strong_source": "natural_split_b"}):
                    tw_meta_counts["strong_natural_split_b"] += 1
                    added_strong += 1
        while added_strong < quotas["T2_strong_rand"]:
            pw = make_strong_random_pw(rng)
            if pw in ac_guard or pw in used_b_pws:
                continue
            if int(zxcvbn(pw)["score"]) == 4:
                if add_rec(pw, "T2_strong_rand", {"strong_source": "synthetic_rand"}):
                    tw_meta_counts["strong_synthetic"] += 1
                    added_strong += 1

        # (e) T1_empirical (frequency-weighted random sample from Split B)
        total_w = sum(split_b_counts)
        added_emp = 0
        # Build prefix sums once via random.choices in chunks for speed
        while added_emp < quotas["T1_empirical"]:
            batch = rng.choices(split_b_pws, weights=split_b_counts, k=200)
            for pw in batch:
                if added_emp >= quotas["T1_empirical"]:
                    break
                if add_rec(pw, "T1_empirical"):
                    added_emp += 1

        # Shuffle final order and reassign sequential account_ids
        rng.shuffle(records)
        for idx, rec in enumerate(records, 1):
            rec["account_id"] = f"{prefix_id}_{idx:04d}"
        return records, tw_meta_counts

    b_calib, calib_tw_meta = build_benchmark_set(
        prefix_id="calib",
        quotas={"T1_empirical": 120, "T2_weak": 70, "T2_intl_struct": 70, "T2_tw_local": 70, "T2_strong_rand": 70},
        tw_covered_target=35,
        tw_nat_unseen_target=15,
    )
    b_test_unique, test_tw_meta = build_benchmark_set(
        prefix_id="testu",
        quotas={"T1_empirical": 600, "T2_weak": 350, "T2_intl_struct": 350, "T2_tw_local": 350, "T2_strong_rand": 350},
        tw_covered_target=175,
        tw_nat_unseen_target=75,
    )

    # Free ac_guard memory before building dicts
    del ac_guard

    # Build B_test_zipf (N = 2,000 sampled WITH replacement by empirical Split B count)
    zipf_pws = rng.choices(split_b_pws, weights=split_b_counts, k=int(cfg["data_spec"]["b_test_zipf_n"]))
    b_test_zipf = [
        {
            "account_id": f"testz_{idx:04d}",
            "password": pw,
            "stratum": "T1_zipf_pool",
        }
        for idx, pw in enumerate(zipf_pws, 1)
    ]
    zipf_unique_rate = len(set(zipf_pws)) / len(zipf_pws)
    overlap_u_z = len({r["password"] for r in b_test_unique} & set(zipf_pws))

    # Write benchmark JSONL files
    def write_jsonl(path: Path, rows: List[Dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8") as fp:
            for r in rows:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(splits_dir / "b_calib.jsonl", b_calib)
    write_jsonl(splits_dir / "b_test_unique.jsonl", b_test_unique)
    write_jsonl(splits_dir / "b_test_zipf.jsonl", b_test_zipf)

    # ------------------------------------------------------------------
    # 4. S2-2 Audit JSON (docs/tw_independence_audit.json)
    # ------------------------------------------------------------------
    zxcvbn_dist = Counter(int(r["zxcvbn_score"]) for r in b_test_unique)
    stratum_dist = Counter(str(r["stratum"]) for r in b_test_unique)
    tw_audit = {
        "seed": seed,
        "root_disjoint_split": overlap_audit,
        "template_disjoint_split": {
            "synth_templates": synth_templates,
            "attack_templates": attack_templates,
            "overlap_count": tpl_ov,
            "overlap_rate": tpl_ov / (len(synth_templates) + len(attack_templates)),
        },
        "b_calib_tw_composition": calib_tw_meta,
        "b_test_unique_tw_composition": test_tw_meta,
        "b_test_unique_tw_ratios": {
            "natural_split_b_count": test_tw_meta["natural_split_b_rule_covered"] + test_tw_meta["natural_split_b_unseen_root"],
            "synthetic_disjoint_count": test_tw_meta["synthetic_disjoint_unseen_root"],
            "natural_ratio": round((test_tw_meta["natural_split_b_rule_covered"] + test_tw_meta["natural_split_b_unseen_root"]) / 350.0, 4),
            "synthetic_ratio": round(test_tw_meta["synthetic_disjoint_unseen_root"] / 350.0, 4),
            "rule_covered_subset_n": test_tw_meta["natural_split_b_rule_covered"],
            "unseen_root_gen_subset_n": test_tw_meta["natural_split_b_unseen_root"] + test_tw_meta["synthetic_disjoint_unseen_root"],
        },
        "b_test_unique_stratum_counts": dict(sorted(stratum_dist.items())),
        "b_test_unique_zxcvbn_counts": {str(k): zxcvbn_dist[k] for k in range(5)},
        "b_test_zipf_summary": {
            "n_accounts": len(b_test_zipf),
            "unique_passwords": len(set(zipf_pws)),
            "unique_rate": round(zipf_unique_rate, 4),
            "whitelisted_overlap_with_b_test_unique": overlap_u_z,
        },
    }
    Path("docs/tw_independence_audit.json").write_text(
        json.dumps(tw_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[S2-3] Benchmarks & docs/tw_independence_audit.json written.")

    # ------------------------------------------------------------------
    # 5. S2-4: Build Dict_INTL_500K & Dict_TW_Hybrid_500K STRICTLY from Split C + Attack TW Lexicon
    # ------------------------------------------------------------------
    print("[S2-4] Building Dict_INTL_500K and Dict_TW_Hybrid_500K from Split C only...")
    c_raw_top: List[Tuple[int, str]] = []
    baseword_counts: Counter[str] = Counter()
    c_tw_counts: Counter[str] = Counter()

    with (splits_dir / "split_c_attack.tsv").open("r", encoding="ascii") as fc:
        for line in fc:
            cnt_s, pw = line.rstrip("\n").split("\t", 1)
            cnt = int(cnt_s)
            if cnt >= 2 or len(c_raw_top) < 600000:
                c_raw_top.append((cnt, pw))
            pw_low = pw.lower()
            m = RE_ALPHA_PREFIX.match(pw_low)
            if m:
                stem = m.group(1)
                if len(stem) >= 4:
                    baseword_counts[stem] += cnt
                if stem in attack_root_set:
                    c_tw_counts[pw] += cnt
            elif RE_TW_MOBILE.match(pw) and pw[2] in "13579":
                c_tw_counts[pw] += cnt

    # Merge raw Split C counts + rule-expanded Split C basewords (generalization without Split B leakage)
    intl_scores: Dict[str, float] = {}
    c_raw_top.sort(key=lambda x: -x[0])
    for cnt, pw in c_raw_top[:450000]:
        intl_scores[pw] = intl_scores.get(pw, 0.0) + float(cnt)

    mangle_suffixes = [
        ("", 0.18), ("1", 0.10), ("123", 0.12), ("1234", 0.06), ("12", 0.05),
        ("01", 0.03), ("07", 0.02), ("08", 0.02), ("09", 0.02), ("88", 0.02),
        ("99", 0.03), ("!", 0.04), ("1!", 0.02),
    ] + [(str(y), 0.012) for y in range(1980, 2026)]

    for stem, bcnt in baseword_counts.most_common(12000):
        base_weight = 0.20 * float(bcnt)
        for suf, sp in mangle_suffixes:
            w = f"{stem}{suf}"
            if is_valid_ascii_str(w):
                intl_scores[w] = intl_scores.get(w, 0.0) + base_weight * sp
            if suf in ("", "1", "123", "!"):
                wc = f"{stem.capitalize()}{suf}"
                if is_valid_ascii_str(wc):
                    intl_scores[wc] = intl_scores.get(wc, 0.0) + 0.35 * base_weight * sp

    intl_sorted = sorted(intl_scores.items(), key=lambda x: (-x[1], x[0]))[:dict_size]
    intl_total = sum(v for _, v in intl_sorted)
    p_intl: Dict[str, float] = {w: v / intl_total for w, v in intl_sorted}

    with (dicts_dir / "Dict_INTL_500K.tsv").open("w", encoding="ascii") as fout:
        for rank, (w, sc) in enumerate(intl_sorted, 1):
            fout.write(f"{rank}\t{sc / intl_total:.12e}\t{w}\n")

    # Build attacker-side P_TW strictly from Split C TW matches + attack_only roots x attack_only templates
    tw_scores: Dict[str, float] = {w: float(c) * 2.0 for w, c in c_tw_counts.items()}
    for root in tw_attack_roots["surnames"]:
        for w in expand_attack_templates(root, is_zhuyin=False):
            tw_scores[w] = tw_scores.get(w, 0.0) + 25.0
    for root in tw_attack_roots["places_pinyin"][:2500]:
        for w in expand_attack_templates(root, is_zhuyin=False):
            tw_scores[w] = tw_scores.get(w, 0.0) + 8.0
    for root in tw_attack_roots["zhuyin_tokens"][:3000]:
        for w in expand_attack_templates(root, is_zhuyin=True):
            tw_scores[w] = tw_scores.get(w, 0.0) + 10.0
    for root in tw_attack_roots["slang_trends"][:1000]:
        for w in expand_attack_templates(root, is_zhuyin=False):
            tw_scores[w] = tw_scores.get(w, 0.0) + 5.0

    tw_total = sum(tw_scores.values())
    p_tw: Dict[str, float] = {w: v / tw_total for w, v in tw_scores.items()}

    all_keys = set(p_intl.keys()) | set(p_tw.keys())
    hybrid_scores = [
        (w, w_intl * p_intl.get(w, 0.0) + w_tw * p_tw.get(w, 0.0))
        for w in all_keys
    ]
    hybrid_scores.sort(key=lambda x: (-x[1], x[0]))
    hybrid_top = hybrid_scores[:dict_size]
    hybrid_norm = sum(v for _, v in hybrid_top)

    with (dicts_dir / "Dict_TW_Hybrid_500K.tsv").open("w", encoding="ascii") as fout:
        for rank, (w, sc) in enumerate(hybrid_top, 1):
            fout.write(f"{rank}\t{sc / hybrid_norm:.12e}\t{w}\n")

    elapsed = time.perf_counter() - t0
    print(f"[S2-4] Built Dict_INTL_500K ({len(intl_sorted):,}) & Dict_TW_Hybrid_500K ({len(hybrid_top):,}) in {elapsed:.2f}s")
    print(json.dumps(tw_audit["b_test_unique_tw_ratios"], indent=2))
    print("b_test_unique zxcvbn distribution:", tw_audit["b_test_unique_zxcvbn_counts"])
    print("b_test_zipf summary:", tw_audit["b_test_zipf_summary"])


if __name__ == "__main__":
    main()
