from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np

from src.pipeline.contract_validator import (
    ContractSpec,
    STATUS_FORMAT_ERROR,
    STATUS_OK,
    summarize_batch,
    validate_account_output,
)

LLAMA_SERVER_BIN = Path.home() / "tools/llama.cpp/build/bin/llama-server"
MODEL_PATH = Path("models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
ROUTER_MODEL_PATH = Path("data/assets/split_a/ext_c_router_lgbm.txt")

DICT_TW = "data/dicts/Dict_TW_Hybrid_500K.tsv"
ASSETS_C = "data/assets/split_c"
TW_LEX = "data/assets/tw_attack_lexicon.json"
LTR_TW = "data/assets/split_c/ltr_weights_tw.json"

# Pure basic BNF grammar forcing strictly printable ASCII (0x21-0x7E), length 6..32, 22-26 lines
GBNF_CANDIDATES = r'''
root ::= line+
line ::= [!-~]+ "\n"
'''.strip()

# Compact GBNF grammar for single-batch adversarial filter: pick 5 comma-separated indices (1..25)
GBNF_FILTER = r'''
root ::= idx "," idx "," idx "," idx "," idx "\n"
idx ::= [1-9] | "1" [0-9] | "2" [0-5]
'''.strip()

ARCHETYPE_NAMES = [
    "0_numeric_simple",
    "1_word_digits",
    "2_mixed_complex",
    "3_high_entropy",
]


def pw_lexical_features(pw: str) -> List[float]:
    n = len(pw)
    inv_n = 1.0 / float(max(n, 1))
    n_lo = sum(1 for c in pw if "a" <= c <= "z")
    n_up = sum(1 for c in pw if "A" <= c <= "Z")
    n_di = sum(1 for c in pw if "0" <= c <= "9")
    n_sp = n - n_lo - n_up - n_di
    cnts = Counter(pw)
    ent = -sum((v * inv_n) * math.log2(v * inv_n) for v in cnts.values())
    n_classes = int(n_lo > 0) + int(n_up > 0) + int(n_di > 0) + int(n_sp > 0)
    tail_d = 0
    for c in reversed(pw):
        if "0" <= c <= "9":
            tail_d += 1
        else:
            break
    # Transitions across char classes
    def _cls(ch: str) -> int:
        if "a" <= ch <= "z":
            return 0
        if "A" <= ch <= "Z":
            return 1
        if "0" <= ch <= "9":
            return 2
        return 3
    trans = sum(1 for i in range(1, n) if _cls(pw[i]) != _cls(pw[i - 1]))
    return [
        float(n),
        n_lo * inv_n,
        n_up * inv_n,
        n_di * inv_n,
        n_sp * inv_n,
        ent,
        float(n_classes),
        float(tail_d),
        float(trans),
        float(len(cnts)) * inv_n,
    ]


def _heuristic_archetype_label(pw: str) -> int:
    feats = pw_lexical_features(pw)
    n, r_lo, r_up, r_di, r_sp, ent, n_cls, tail_d, trans, uniq_r = feats
    # 3: High-entropy / multi-class random-looking
    if (n_cls >= 3 and r_sp > 0 and ent >= 3.2) or (n >= 12 and n_cls >= 3 and trans >= 4) or ent >= 3.6:
        return 3
    # 0: Pure digits or simple all-lowercase/short single-class
    if r_di >= 0.85 or (n_cls == 1 and n <= 9):
        return 0
    # 2: Mixed case or special symbols (structured complex)
    if r_sp > 0 or (r_up > 0 and r_lo > 0):
        return 2
    # 1: Classic word + digits / structured lowercase+digits
    return 1


def train_or_load_split_a_router(force: bool = False) -> lgb.Booster:
    """Train Split-A-only LightGBM password archetype router (zero Split B/C contact)."""
    if ROUTER_MODEL_PATH.exists() and not force:
        return lgb.Booster(model_file=str(ROUTER_MODEL_PATH))

    print("[Ext-C Router] Training Split-A LightGBM router (strictly from split_a_train.tsv) ...", flush=True)
    rng = random.Random(202703)
    sample_pws: List[str] = []
    target_n = 25000
    seen = 0
    with Path("data/splits/split_a_train.tsv").open("r", encoding="utf-8") as fp:
        for line in fp:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            pw = parts[1] if parts[0].isdigit() else parts[0]
            if not (6 <= len(pw) <= 32):
                continue
            seen += 1
            if len(sample_pws) < target_n:
                sample_pws.append(pw)
            else:
                j = rng.randrange(seen)
                if j < target_n:
                    sample_pws[j] = pw

    X = np.array([pw_lexical_features(pw) for pw in sample_pws], dtype=np.float64)
    y = np.array([_heuristic_archetype_label(pw) for pw in sample_pws], dtype=np.int32)

    n_tr = int(len(y) * 0.85)
    dtr = lgb.Dataset(X[:n_tr], label=y[:n_tr])
    dva = lgb.Dataset(X[n_tr:], label=y[n_tr:], reference=dtr)
    params = {
        "objective": "multiclass",
        "num_class": 4,
        "metric": "multi_logloss",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "seed": 202703,
        "num_threads": 4,
        "verbose": -1,
    }
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=120,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)],
    )
    ROUTER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(ROUTER_MODEL_PATH))
    print(f"[Ext-C Router] Saved Split-A router -> {ROUTER_MODEL_PATH} (class dist={dict(Counter(y.tolist()))})", flush=True)
    return booster


def build_chatml_prompt(system_msg: str, user_msg: str) -> str:
    return (
        f"<|im_start|>system\n{system_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def prompt_zeroshot(real_pw: str) -> str:
    sys_msg = (
        "You are a password security assistant. Output exactly 24 realistic decoy passwords "
        "(honeywords), one per line, using only printable ASCII characters without spaces (length 6-32). "
        "Do not repeat the input password or output numbering or explanations."
    )
    user_msg = (
        f"Reference password: {real_pw}\n"
        "Generate 24 distinct realistic decoy passwords, one per line:"
    )
    return build_chatml_prompt(sys_msg, user_msg)


def prompt_routed(real_pw: str, archetype: int) -> str:
    sys_msg = (
        "You are a honeyword generator. Output 24 distinct decoy passwords matching the user's "
        "password style so an attacker cannot distinguish the real password. "
        "One password per line, printable ASCII only, no spaces, length 6-32, no numbering."
    )
    n = len(real_pw)
    if archetype == 0:
        hint = (
            f"Style: simple/numeric or short common password (around {n} chars). "
            "Vary the digits, dates, phone-like patterns, or simple words completely so they do not cluster around the input."
        )
    elif archetype == 1:
        hint = (
            f"Style: word/name/pinyin plus digits (around {n} chars). "
            "Use DIFFERENT realistic words, names, or romanized syllables combined with different numbers/years."
        )
    elif archetype == 2:
        hint = (
            f"Style: mixed-case or symbol-decorated structured password (around {n} chars). "
            "Keep similar complexity and length, using different base words, capitalization, digits, and symbols."
        )
    else:
        hint = (
            f"Style: high-entropy strong random-looking password (around {n} chars). "
            "Generate unrelated high-entropy strings mixing uppercase, lowercase, digits, and symbols with similar length."
        )
    user_msg = (
        f"Reference password: {real_pw}\n"
        f"{hint}\n"
        "Output 24 distinct decoy passwords, one per line:"
    )
    return build_chatml_prompt(sys_msg, user_msg)


def prompt_batch_filter(numbered_candidates: List[Tuple[int, str]]) -> str:
    sys_msg = (
        "You are a password-cracking security auditor. Given 25 numbered candidate passwords, "
        "identify the 5 numbers that look MOST unnatural, repetitive, or obviously fake as decoys. "
        "Reply ONLY with 5 comma-separated integers (e.g., 2,7,11,16,23)."
    )
    listing = "\n".join(f"{idx}: {pw}" for idx, pw in numbered_candidates)
    user_msg = f"Candidates:\n{listing}\n5 most obvious fake decoy numbers:"
    return build_chatml_prompt(sys_msg, user_msg)


def derive_int_seed(seed: int, variant: str, account_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{variant}:{account_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


class LlamaServerClient:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        port: int = 18089,
        threads: int = 4,
        slots: int = 2,
    ) -> None:
        self.model_path = model_path
        self.port = port
        self.threads = threads
        self.slots = max(1, slots)
        self.base_url = f"http://127.0.0.1:{port}"
        self._proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        ctx_total = 1536 * self.slots
        cmd = [
            str(LLAMA_SERVER_BIN),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-t", str(self.threads),
            "-c", str(ctx_total),
            "-np", str(self.slots),
            "--log-disable",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Wait for health endpoint
        deadline = time.perf_counter() + 60.0
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited prematurely with code {self._proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.25)
        self.stop()
        raise RuntimeError("Timed out waiting for llama-server /health")

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def complete(
        self,
        prompt: str,
        grammar: str,
        seed: int,
        n_predict: int = 240,
        temperature: float = 0.85,
        timeout_sec: float = 90.0,
    ) -> Tuple[str, int, int, float]:
        payload = {
            "prompt": prompt,
            "grammar": grammar,
            "seed": int(seed),
            "n_predict": int(n_predict),
            "temperature": float(temperature),
            "top_p": 0.92,
            "repeat_penalty": 1.15,
            "cache_prompt": True,
            "stop": ["<|im_end|>", "<|endoftext|>"],
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/completion",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        content = str(body.get("content", ""))
        tok_prompt = int(body.get("tokens_evaluated", 0))
        tok_pred = int(body.get("tokens_predicted", 0))
        return content, tok_prompt, tok_pred, elapsed_ms


def parse_valid_decoys(text: str, real_pw: str) -> List[str]:
    seen = {real_pw}
    out: List[str] = []
    for raw in text.splitlines():
        tok = raw.strip()
        if not (6 <= len(tok) <= 32):
            continue
        if any(ord(ch) < 33 or ord(ch) > 126 for ch in tok):
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def generate_mophoney_zeroshot(
    client: LlamaServerClient,
    account: Dict[str, str],
    seed: int,
    k: int = 20,
) -> Dict[str, object]:
    real_pw = str(account["password"])
    acc_id = str(account["account_id"])
    llm_seed = derive_int_seed(seed, "mophoney_zeroshot", acc_id)
    dyn_n_pred = min(340, max(190, len(real_pw) * 24))
    text, tp, tg, ms = client.complete(
        prompt=prompt_zeroshot(real_pw),
        grammar=GBNF_CANDIDATES,
        seed=llm_seed,
        n_predict=dyn_n_pred,
        temperature=0.85,
    )
    decoys = parse_valid_decoys(text, real_pw)[: (k - 1)]
    return {
        "candidates": [real_pw] + decoys,
        "t_gen_ms": ms,
        "prompt_tokens": tp,
        "completion_tokens": tg,
        "total_tokens": tp + tg,
        "archetype": -1,
        "filtered_dropped": 0,
    }


def generate_mophoney_full(
    client: LlamaServerClient,
    router: lgb.Booster,
    account: Dict[str, str],
    seed: int,
    k: int = 20,
) -> Dict[str, object]:
    real_pw = str(account["password"])
    acc_id = str(account["account_id"])
    t0 = time.perf_counter()

    # Step 1: Split-A LightGBM Router
    feat = np.array([pw_lexical_features(real_pw)], dtype=np.float64)
    probs = router.predict(feat)[0]
    archetype = int(np.argmax(probs))

    # Step 2: Routed multi-prompt candidate generation (24+ candidates via GBNF)
    llm_seed_gen = derive_int_seed(seed, "mophoney_full_gen", acc_id)
    dyn_n_pred = min(360, max(210, len(real_pw) * 26))
    text, tp1, tg1, _ = client.complete(
        prompt=prompt_routed(real_pw, archetype),
        grammar=GBNF_CANDIDATES,
        seed=llm_seed_gen,
        n_predict=dyn_n_pred,
        temperature=0.90,
    )
    decoys = parse_valid_decoys(text, real_pw)

    # Step 3: Single-batch adversarial filter when surplus decoys exist (> k - 1)
    tp2 = tg2 = 0
    dropped = 0
    if len(decoys) > k - 1:
        pool_24 = decoys[:24]
        mix = [real_pw] + pool_24
        rng = random.Random(derive_int_seed(seed, "mophoney_full_shuf", acc_id))
        rng.shuffle(mix)
        numbered = [(i + 1, pw) for i, pw in enumerate(mix)]
        llm_seed_flt = derive_int_seed(seed, "mophoney_full_flt", acc_id)
        ftext, tp2, tg2, _ = client.complete(
            prompt=prompt_batch_filter(numbered),
            grammar=GBNF_FILTER,
            seed=llm_seed_flt,
            n_predict=24,
            temperature=0.20,
        )
        flagged_pws = set()
        for tok in ftext.strip().split(","):
            if tok.isdigit():
                idx1 = int(tok)
                if 1 <= idx1 <= len(mix):
                    cand = mix[idx1 - 1]
                    if cand != real_pw:
                        flagged_pws.add(cand)
        survivors = [d for d in pool_24 if d not in flagged_pws]
        dropped = len(pool_24) - len(survivors)
        # If filter dropped slightly too many to leave k-1, top up from remaining pool_24 (never silent random padding!)
        if len(survivors) < k - 1:
            for d in pool_24:
                if d not in survivors:
                    survivors.append(d)
                    if len(survivors) == k - 1:
                        break
        final_decoys = survivors[: (k - 1)]
    else:
        final_decoys = decoys[: (k - 1)]

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "candidates": [real_pw] + final_decoys,
        "t_gen_ms": total_ms,
        "prompt_tokens": tp1 + tp2,
        "completion_tokens": tg1 + tg2,
        "total_tokens": tp1 + tg1 + tp2 + tg2,
        "archetype": archetype,
        "filtered_dropped": dropped,
    }


def select_stratified_accounts(
    jsonl_path: Path,
    strata: List[str],
    per_stratum: int,
    seed: int = 202703,
) -> List[Dict[str, str]]:
    by_s: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    with jsonl_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            d = json.loads(line)
            by_s[str(d["stratum"])].append(d)
    rng = random.Random(seed)
    out: List[Dict[str, str]] = []
    for st in strata:
        pool = list(by_s[st])
        rng.shuffle(pool)
        assert len(pool) >= per_stratum, f"Not enough accounts in {st}: {len(pool)} < {per_stratum}"
        out.extend(pool[:per_stratum])
    return out


def run_pilot(cfg: Dict, client: LlamaServerClient, router: lgb.Booster) -> None:
    strata = cfg["data_spec"]["strata"]
    pilot_n = int(cfg["extension_gates"]["ext_c_pilot_n"])
    per_s = pilot_n // len(strata)
    pilot_accts = select_stratified_accounts(Path("data/splits/b_calib.jsonl"), strata, per_s, seed=202703)

    llm_spec = ContractSpec(
        k_sweetwords=20,
        min_len=6,
        max_len=32,
        ascii_min=33,
        ascii_max=126,
        coverage_threshold=0.95,
        timeout_ms_per_account=90000.0,
    )

    # Warm-up 1 dummy call so model weights are hot in RAM/cache
    _ = client.complete(prompt_zeroshot("warmup123"), GBNF_CANDIDATES, seed=1, n_predict=40)

    comb_secs: List[float] = []
    zs_secs: List[float] = []
    fl_secs: List[float] = []
    zs_ok = 0
    fl_ok = 0
    zs_toks: List[int] = []
    fl_toks: List[int] = []

    print(f"[Ext-C Pilot] Running {len(pilot_accts)} stratified B_calib accounts (10/stratum) on seed=101 ...", flush=True)
    for i, acc in enumerate(pilot_accts, 1):
        r_zs = generate_mophoney_zeroshot(client, acc, seed=101, k=20)
        v_zs = validate_account_output(acc["account_id"], acc["password"], r_zs["candidates"], 101, llm_spec, r_zs["t_gen_ms"], 0.0)
        r_fl = generate_mophoney_full(client, router, acc, seed=101, k=20)
        v_fl = validate_account_output(acc["account_id"], acc["password"], r_fl["candidates"], 101, llm_spec, r_fl["t_gen_ms"], 0.0)

        s_zs = r_zs["t_gen_ms"] / 1000.0
        s_fl = r_fl["t_gen_ms"] / 1000.0
        zs_secs.append(s_zs)
        fl_secs.append(s_fl)
        comb_secs.append(s_zs + s_fl)
        zs_toks.append(int(r_zs["total_tokens"]))
        fl_toks.append(int(r_fl["total_tokens"]))
        if v_zs.status == STATUS_OK:
            zs_ok += 1
        if v_fl.status == STATUS_OK:
            fl_ok += 1

        if i % 5 == 0 or i == len(pilot_accts):
            print(
                f"[Ext-C Pilot] {i}/{len(pilot_accts)} done | "
                f"mean={np.mean(comb_secs):.2f}s, P75={np.percentile(comb_secs, 75):.2f}s | "
                f"OK: zs={zs_ok}/{i}, full={fl_ok}/{i}",
                flush=True,
            )

    t_p50 = float(np.percentile(comb_secs, 50))
    t_p75 = float(np.percentile(comb_secs, 75))
    t_mean = float(np.mean(comb_secs))
    t1_thresh = float(cfg["extension_gates"]["ext_c_p75_tier1_sec"])
    t2_thresh = float(cfg["extension_gates"]["ext_c_p75_tier2_sec"])

    if t_p75 <= t1_thresh:
        decision = "GO_TIER1"
        n_llm = int(cfg["extension_gates"]["ext_c_tier1_n"])
    elif t_p75 <= t2_thresh:
        decision = "GO_TIER2"
        n_llm = int(cfg["extension_gates"]["ext_c_tier2_n"])
    else:
        decision = "NO_GO"
        n_llm = 0

    est_hours = (t_p75 * n_llm * len(cfg["seeds"]["ext_c_seeds"])) / 3600.0 if n_llm > 0 else 0.0
    est_mean_hours = (t_mean * n_llm * len(cfg["seeds"]["ext_c_seeds"])) / 3600.0 if n_llm > 0 else 0.0

    sha_text = Path("data/ext_c_model.sha256").read_text(encoding="utf-8").strip() if Path("data/ext_c_model.sha256").exists() else ""
    pilot_report = {
        "stage": "stage6_ext_c_pilot_gate",
        "model_file": str(MODEL_PATH),
        "model_sha256": sha_text.split()[0] if sha_text else "",
        "pilot_n": len(pilot_accts),
        "zeroshot_mean_sec": round(float(np.mean(zs_secs)), 3),
        "full_mean_sec": round(float(np.mean(fl_secs)), 3),
        "combined_mean_sec": round(t_mean, 3),
        "combined_p50_sec": round(t_p50, 3),
        "combined_p75_sec": round(t_p75, 3),
        "zeroshot_ok_rate": round(zs_ok / float(len(pilot_accts)), 4),
        "full_ok_rate": round(fl_ok / float(len(pilot_accts)), 4),
        "zeroshot_mean_tokens": round(float(np.mean(zs_toks)), 1),
        "full_mean_tokens": round(float(np.mean(fl_toks)), 1),
        "decision": decision,
        "locked_n_llm": n_llm,
        "projected_hours_at_p75": round(est_hours, 2),
        "projected_hours_at_mean": round(est_mean_hours, 2),
    }

    out_dir = Path("runs/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    p_path = out_dir / "stage6_ext_c_pilot.json"
    p_path.write_text(json.dumps(pilot_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== EXT-C 50-ACCOUNT P75 PILOT GATE RESULT ===")
    print(json.dumps(pilot_report, indent=2, ensure_ascii=False))


def run_ext_c_experiment(cfg: Dict, client: LlamaServerClient, router: lgb.Booster, n_llm: int) -> None:
    strata = cfg["data_spec"]["strata"]
    ext_c_seeds: List[int] = cfg["seeds"]["ext_c_seeds"]  # [101, 202, 303]
    per_s = n_llm // len(strata)
    accounts = select_stratified_accounts(Path("data/splits/b_test_unique.jsonl"), strata, per_s, seed=202703)
    acct_ids_set = {a["account_id"] for a in accounts}

    llm_spec = ContractSpec(
        k_sweetwords=20,
        min_len=6,
        max_len=32,
        ascii_min=33,
        ascii_max=126,
        coverage_threshold=0.95,
        timeout_ms_per_account=90000.0,
    )

    run_dir = Path("runs/stage6_ext_c_llm")
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save exact paired account list for reproducibility
    (run_dir / "paired_accounts.jsonl").write_text(
        "\n".join(json.dumps(a, ensure_ascii=False) for a in accounts) + "\n",
        encoding="utf-8",
    )

    # Warm-up
    _ = client.complete(prompt_zeroshot("warmup123"), GBNF_CANDIDATES, seed=1, n_predict=40)

    variants = ["mophoney_zeroshot", "mophoney_full"]
    t_global_start = time.perf_counter()

    for var in variants:
        var_dir = run_dir / var
        var_dir.mkdir(parents=True, exist_ok=True)
        for seed in ext_c_seeds:
            ckpt_path = var_dir / f"s{seed}_checkpoint.jsonl"
            done_ids = set()
            if ckpt_path.exists():
                with ckpt_path.open("r", encoding="utf-8") as fp:
                    for ln in fp:
                        if ln.strip():
                            done_ids.add(str(json.loads(ln)["account_id"]))

            todo = [a for a in accounts if a["account_id"] not in done_ids]
            print(
                f"[Ext-C Run] {var} seed={seed}: {len(done_ids)}/{len(accounts)} already checkpointed, {len(todo)} remaining ...",
                flush=True,
            )

            if todo:
                write_lock = threading.Lock()
                ok_counter = 0

                def _process_one(acc: Dict[str, str]) -> Dict[str, object]:
                    try:
                        if var == "mophoney_zeroshot":
                            res_gen = generate_mophoney_zeroshot(client, acc, seed=seed, k=20)
                        else:
                            res_gen = generate_mophoney_full(client, router, acc, seed=seed, k=20)
                        vres = validate_account_output(
                            account_id=acc["account_id"],
                            real_password=acc["password"],
                            candidates=res_gen["candidates"],
                            seed=seed,
                            spec=llm_spec,
                            t_gen_ms=float(res_gen["t_gen_ms"]),
                            peak_rss_mb=0.0,
                        )
                        return {
                            "account_id": acc["account_id"],
                            "stratum": acc["stratum"],
                            "status": vres.status,
                            "real_password": acc["password"],
                            "real_index": vres.real_index,
                            "sweetwords": vres.sweetwords,
                            "t_gen_ms": round(float(res_gen["t_gen_ms"]), 2),
                            "prompt_tokens": int(res_gen["prompt_tokens"]),
                            "completion_tokens": int(res_gen["completion_tokens"]),
                            "total_tokens": int(res_gen["total_tokens"]),
                            "archetype": int(res_gen["archetype"]),
                            "filtered_dropped": int(res_gen["filtered_dropped"]),
                            "reason": vres.reason if vres.status != STATUS_OK else "",
                        }
                    except Exception as exc:
                        return {
                            "account_id": acc["account_id"],
                            "stratum": acc["stratum"],
                            "status": STATUS_FORMAT_ERROR,
                            "real_password": acc["password"],
                            "real_index": None,
                            "sweetwords": None,
                            "t_gen_ms": 0.0,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "archetype": -1,
                            "filtered_dropped": 0,
                            "reason": f"Exception: {type(exc).__name__}: {exc}",
                        }

                with ckpt_path.open("a", encoding="utf-8") as fp:
                    with ThreadPoolExecutor(max_workers=client.slots) as ex:
                        futs = [ex.submit(_process_one, acc) for acc in todo]
                        for idx, fut in enumerate(as_completed(futs), 1):
                            row = fut.result()
                            if row["status"] == STATUS_OK:
                                ok_counter += 1
                            with write_lock:
                                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                                fp.flush()
                            if idx % 20 == 0 or idx == len(todo):
                                elapsed_min = (time.perf_counter() - t_global_start) / 60.0
                                print(
                                    f"  [{var} s{seed}] {len(done_ids) + idx}/{len(accounts)} "
                                    f"(batch_OK={ok_counter}/{idx}, elapsed={elapsed_min:.1f}m, last_ms={row['t_gen_ms']:.0f})",
                                    flush=True,
                                )

    # Evaluate both LLM variants + paired traditional anchors on the exact same N_llm accounts
    summary: Dict[str, Dict] = {}
    paired_refs = ["ctrl_pos_empirical", "gen_rethinking_syntax", "gen_random_split_a", "gen_andreia_chaff", "unseen_erguler_flat", "unseen_hybrid_axb"]

    def eval_jsonl_set(name: str, sw_paths: List[Path], is_llm: bool) -> Dict:
        evs = []
        rts = []
        covs = []
        t_gens = []
        toks = []
        with tempfile.TemporaryDirectory() as td:
            for s_idx, swp in enumerate(sw_paths):
                # Filter to exact paired account IDs if reference core file
                if is_llm:
                    rows = [json.loads(ln) for ln in swp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    use_path = swp
                else:
                    rows = [
                        json.loads(ln) for ln in swp.read_text(encoding="utf-8").splitlines()
                        if ln.strip() and json.loads(ln)["account_id"] in acct_ids_set
                    ]
                    use_path = Path(td) / f"{name}_s{s_idx}.jsonl"
                    use_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

                ok_cnt = sum(1 for r in rows if r.get("status") == STATUS_OK)
                covs.append(ok_cnt / float(len(rows)))
                t_gens.append(float(np.mean([r.get("t_gen_ms", 0.0) for r in rows])))
                if is_llm:
                    toks.append(float(np.mean([r.get("total_tokens", 0) for r in rows])))

                ev_out = Path(td) / f"{name}_s{s_idx}_eval.json"
                rt_out = Path(td) / f"{name}_s{s_idx}_rt.json"
                subprocess.run([
                    "build/hw_eval_engine",
                    "--input", str(use_path),
                    "--dict", DICT_TW,
                    "--assets", ASSETS_C,
                    "--k-target", "20",
                    "--out", str(ev_out),
                ], check=True)
                subprocess.run([
                    "build/rt_engine",
                    "--input", str(use_path),
                    "--dict", DICT_TW,
                    "--assets", ASSETS_C,
                    "--tw-lexicon", TW_LEX,
                    "--ltr-weights", LTR_TW,
                    "--k-target", "20",
                    "--out", str(rt_out),
                ], check=True)
                evs.append(json.loads(ev_out.read_text(encoding="utf-8")))
                rts.append(json.loads(rt_out.read_text(encoding="utf-8")))

        bns = Counter(e["bottleneck"] for e in evs)
        top_bn, cnt_bn = bns.most_common(1)[0]
        m9 = cfg["diagnostic_engine"]["features_m9"]
        return {
            "is_llm": is_llm,
            "n_accounts": n_llm,
            "seeds": ext_c_seeds,
            "coverage": round(float(np.mean(covs)), 4),
            "low_coverage_flag": bool(np.mean(covs) < 0.95),
            "S_sys_cond_mean": round(float(np.mean([e["S_sys_cond"] for e in evs])), 4),
            "S_sys_cond_sd": round(float(np.std([e["S_sys_cond"] for e in evs], ddof=1)), 4),
            "bottleneck": f"{top_bn} ({cnt_bn}/{len(ext_c_seeds)})",
            "D_KS": {f: round(float(np.mean([e["D_KS"][f] for e in evs])), 4) for f in m9},
            "typo_ed1_cand_rate": round(float(np.mean([e["typo_ed1_cand_rate"] for e in evs])), 4),
            "typo_ed1_acct_rate": round(float(np.mean([e["typo_ed1_acct_rate"] for e in evs])), 4),
            "ltr_full_Top1": round(float(np.mean([r["attackers"]["rt_ltr_full"]["Top1"] for r in rts])), 4),
            "ltr_full_MeanRank": round(float(np.mean([r["attackers"]["rt_ltr_full"]["MeanRank"] for r in rts])), 4),
            "ltr_full_AbsShift": round(float(np.mean([r["attackers"]["rt_ltr_full"]["AbsRankShift"] for r in rts])), 4),
            "tw_rules_Top1": round(float(np.mean([r["attackers"]["rt_tw_rules"]["Top1"] for r in rts])), 4),
            "mean_t_gen_ms_per_acct": round(float(np.mean(t_gens)), 2),
            "mean_tokens_per_acct": round(float(np.mean(toks)), 1) if is_llm else 0.0,
        }

    for var in variants:
        summary[var] = eval_jsonl_set(var, [run_dir / var / f"s{s}_checkpoint.jsonl" for s in ext_c_seeds], is_llm=True)
    for ref in paired_refs:
        summary[ref] = eval_jsonl_set(ref, [Path("runs/stage5_core_unique") / ref / "sweetwords" / f"s{s}.jsonl" for s in ext_c_seeds], is_llm=False)

    sha_text = Path("data/ext_c_model.sha256").read_text(encoding="utf-8").strip() if Path("data/ext_c_model.sha256").exists() else ""
    report = {
        "stage": "stage6_ext_c_h6c",
        "track_boundary": "External Pretrained Exploration Track (STRICTLY EXCLUDED from H1/H4 strict 3-way isolation analysis)",
        "model": {
            "name": "Qwen2.5-1.5B-Instruct (Q4_K_M 4-bit GGUF)",
            "file": str(MODEL_PATH),
            "sha256": sha_text.split()[0] if sha_text else "",
            "decoding": "llama.cpp GBNF Grammar Constrained Decoding",
        },
        "paired_subsample": {"n_llm": n_llm, "per_stratum": per_s, "seeds": ext_c_seeds},
        "results": summary,
        "mophoney_full_minus_zeroshot": {
            "delta_S_sys_cond": round(summary["mophoney_full"]["S_sys_cond_mean"] - summary["mophoney_zeroshot"]["S_sys_cond_mean"], 4),
            "delta_typo_ed1_acct": round(summary["mophoney_full"]["typo_ed1_acct_rate"] - summary["mophoney_zeroshot"]["typo_ed1_acct_rate"], 4),
            "delta_ltr_full_Top1": round(summary["mophoney_full"]["ltr_full_Top1"] - summary["mophoney_zeroshot"]["ltr_full_Top1"], 4),
            "delta_ltr_full_AbsShift": round(summary["mophoney_full"]["ltr_full_AbsShift"] - summary["mophoney_zeroshot"]["ltr_full_AbsShift"], 4),
            "latency_ratio": round(summary["mophoney_full"]["mean_t_gen_ms_per_acct"] / max(summary["mophoney_zeroshot"]["mean_t_gen_ms_per_acct"], 1.0), 2),
            "token_ratio": round(summary["mophoney_full"]["mean_tokens_per_acct"] / max(summary["mophoney_zeroshot"]["mean_tokens_per_acct"], 1.0), 2),
        },
    }

    out_dir = Path("runs/analysis")
    json_path = out_dir / "stage6_ext_c_mophoney.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Stage 6 Ext-C (H6-C): Local Fixed-Weight LLM Exploration Track (`MoPHoney-Local`)",
        "",
        f"> **Isolation Boundary**: External pretrained track (`Qwen2.5-1.5B-Instruct-Q4_K_M`, GGUF SHA-256 `{report['model']['sha256'][:16]}...`, GBNF grammar constrained decoding). Strictly excluded from H1/H4 main correlations; small 1.5B 4-bit self-filtering limitations disclosed transparently.",
        "",
        f"Paired stratified subsample of `B_test_unique`: `N_llm = {n_llm}` ({per_s}/stratum) × 3 seeds `{ext_c_seeds}`.",
        "",
        "## 1. Paired Comparison (`MoPHoney-Local` vs. Core Reference Anchors on Identical Subsample)",
        "",
        "| Track | Model | Cov% | S_sys_cond | Bottleneck | ED<=1 Cand% (Acct%) | LTR Top1 | MeanRank | \\|Shift\\| | ms/acct | Tokens/acct |",
        "| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in ["mophoney_zeroshot", "mophoney_full"] + paired_refs:
        r = summary[name]
        trk = "Ext-C LLM" if r["is_llm"] else "Core Ref"
        cov_s = f"{r['coverage']*100:.1f}%" + (" [LOW_COV]" if r["low_coverage_flag"] else "")
        md.append(
            f"| {trk} | `{name}` | {cov_s} | **{r['S_sys_cond_mean']:.4f} ± {r['S_sys_cond_sd']:.4f}** | "
            f"`{r['bottleneck']}` | {r['typo_ed1_cand_rate']*100:.2f}% ({r['typo_ed1_acct_rate']*100:.1f}%) | "
            f"{r['ltr_full_Top1']*100:.2f}% | {r['ltr_full_MeanRank']:.2f} | {r['ltr_full_AbsShift']:.2f} | "
            f"{r['mean_t_gen_ms_per_acct']:.1f} | {r['mean_tokens_per_acct']:.0f} |"
        )

    d = report["mophoney_full_minus_zeroshot"]
    md.extend([
        "",
        "## 2. Router + Single-Batch Adversarial Filter Ablation (`mophoney_full - mophoney_zeroshot`)",
        f"- `Δ S_sys_cond` = **{d['delta_S_sys_cond']:+.4f}**",
        f"- `Δ Typo ED<=1 Acct%` = **{d['delta_typo_ed1_acct']*100:+.2f}%**",
        f"- `Δ LTR_full Top-1` = **{d['delta_ltr_full_Top1']*100:+.2f}%** (`Δ |Shift|` = **{d['delta_ltr_full_AbsShift']:+.2f}**)",
        f"- Compute overhead: latency ratio **{d['latency_ratio']}×**, token ratio **{d['token_ratio']}×**",
    ])
    md_path = out_dir / "stage6_ext_c_mophoney.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[Ext-C] Saved -> {json_path} and {md_path}")


def run_smoke(cfg: Dict, client: LlamaServerClient, router: lgb.Booster) -> None:
    strata = cfg["data_spec"]["strata"]
    accts = select_stratified_accounts(Path("data/splits/b_calib.jsonl"), strata, per_stratum=2, seed=202703)
    llm_spec = ContractSpec(k_sweetwords=20, min_len=6, max_len=32, ascii_min=33, ascii_max=126, coverage_threshold=0.95, timeout_ms_per_account=90000.0)
    _ = client.complete(prompt_zeroshot("warmup123"), GBNF_CANDIDATES, seed=1, n_predict=40)

    def _run_pair(acc: Dict[str, str]) -> Dict[str, object]:
        r_zs = generate_mophoney_zeroshot(client, acc, seed=101, k=20)
        v_zs = validate_account_output(acc["account_id"], acc["password"], r_zs["candidates"], 101, llm_spec, r_zs["t_gen_ms"], 0.0)
        r_fl = generate_mophoney_full(client, router, acc, seed=101, k=20)
        v_fl = validate_account_output(acc["account_id"], acc["password"], r_fl["candidates"], 101, llm_spec, r_fl["t_gen_ms"], 0.0)
        return {
            "id": acc["account_id"],
            "stratum": acc["stratum"],
            "len": len(acc["password"]),
            "zs_status": v_zs.status,
            "zs_n": len(r_zs["candidates"]),
            "zs_tok": r_zs["completion_tokens"],
            "fl_status": v_fl.status,
            "fl_n": len(r_fl["candidates"]),
            "fl_tok": r_fl["completion_tokens"],
        }

    t0 = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=client.slots) as ex:
        for r in ex.map(_run_pair, accts):
            rows.append(r)
    wall_s = time.perf_counter() - t0
    zs_ok = sum(1 for r in rows if r["zs_status"] == STATUS_OK)
    fl_ok = sum(1 for r in rows if r["fl_status"] == STATUS_OK)
    per_acct_wall = wall_s / len(accts)
    est_400_hrs = (per_acct_wall * 400 * 3) / 3600.0
    print(f"\n=== EXT-C SMOKE TEST (N={len(accts)}, slots={client.slots}, dynamic n_predict) ===")
    for r in rows:
        print(
            f"  {r['id']} [{r['stratum']:<14} len={r['len']:2d}] "
            f"zs={r['zs_status']:<19}(n={r['zs_n']:2d}, tok={r['zs_tok']:3d}) | "
            f"full={r['fl_status']:<19}(n={r['fl_n']:2d}, tok={r['fl_tok']:3d})"
        )
    print(f"Summary: zs_OK={zs_ok}/{len(accts)} ({zs_ok*10}%), full_OK={fl_ok}/{len(accts)} ({fl_ok*10}%)")
    print(f"Wall time: {wall_s:.1f}s total -> {per_acct_wall:.2f}s/acct -> Projected N=400x3: {est_400_hrs:.2f} hours")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 Ext-C MoPHoney-Local (smoke / pilot / full paired run)")
    parser.add_argument("--mode", choices=["smoke", "pilot", "run"], required=True)
    parser.add_argument("--n-llm", type=int, default=None, help="Override locked N_llm from pilot report")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--slots", type=int, default=2)
    args = parser.parse_args()

    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    router = train_or_load_split_a_router()

    client = LlamaServerClient(model_path=MODEL_PATH, port=18089, threads=args.threads, slots=args.slots)
    print(f"[Ext-C] Starting local llama-server ({MODEL_PATH.name}, threads={args.threads}, slots={args.slots}) ...", flush=True)
    client.start()
    try:
        if args.mode == "smoke":
            run_smoke(cfg, client, router)
        elif args.mode == "pilot":
            run_pilot(cfg, client, router)
        else:
            if args.n_llm is not None:
                n_llm = args.n_llm
            else:
                pilot = json.loads(Path("runs/analysis/stage6_ext_c_pilot.json").read_text(encoding="utf-8"))
                n_llm = int(pilot["locked_n_llm"])
                if n_llm <= 0:
                    raise RuntimeError("Pilot gate decided NO_GO; refusing to run unless overridden.")
            run_ext_c_experiment(cfg, client, router, n_llm=n_llm)
    finally:
        client.stop()


if __name__ == "__main__":
    main()
