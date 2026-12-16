from __future__ import annotations

import json
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.optimize import minimize

from src.pipeline.contract_validator import ContractSpec, validate_account_output


ASCII_PRINTABLE = [chr(c) for c in range(33, 127)]
FEATURE_NAMES_10 = [
    "f_dict", "f_nn_lev", "f_nn_kbd", "f_grp_lev", "f_markov",
    "f_pcfg", "f_entropy", "f_charclass", "f_length", "f_tw_rule",
]


def mutate_local(pw: str, rng: random.Random, steps: int) -> str:
    chars = list(pw)
    for _ in range(steps):
        idx = rng.randrange(len(chars))
        old = chars[idx]
        new_c = rng.choice(ASCII_PRINTABLE)
        while new_c == old:
            new_c = rng.choice(ASCII_PRINTABLE)
        chars[idx] = new_c
    return "".join(chars)


def rand_ascii(rng: random.Random) -> str:
    n = rng.randint(8, 16)
    return "".join(rng.choice(ASCII_PRINTABLE) for _ in range(n))


def fit_listwise_ltr(
    X: np.ndarray,
    y_real_idx: np.ndarray,
    active_mask: np.ndarray,
    l2: float = 0.05,
) -> dict:
    # X shape: (N_groups, k, 10) -> Query-level within-group z-score normalization
    g_mean = X.mean(axis=1, keepdims=True)
    g_std = X.std(axis=1, keepdims=True)
    safe_std = np.where(g_std > 1e-12, g_std, 1.0)
    Xn = np.where(g_std > 1e-12, (X - g_mean) / safe_std, 0.0)
    mean = np.zeros(X.shape[-1], dtype=np.float64)
    std = np.ones(X.shape[-1], dtype=np.float64)
    N, k, d = Xn.shape

    def loss_and_grad(w_free: np.ndarray) -> Tuple[float, np.ndarray]:
        w = np.zeros(d, dtype=np.float64)
        w[active_mask] = w_free
        logits = np.einsum("nkd,d->nk", Xn, w)
        logits -= logits.max(axis=1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / exps.sum(axis=1, keepdims=True)
        real_probs = probs[np.arange(N), y_real_idx]
        nll = -np.mean(np.log(np.clip(real_probs, 1e-15, 1.0)))
        reg = 0.5 * l2 * float(np.dot(w_free, w_free))

        # Gradient of listwise softmax NLL
        probs[np.arange(N), y_real_idx] -= 1.0
        grad_full = np.einsum("nk,nkd->d", probs, Xn) / float(N)
        grad_free = grad_full[active_mask] + l2 * w_free
        return float(nll + reg), grad_free

    init = np.zeros(int(active_mask.sum()), dtype=np.float64)
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B")
    w_out = np.zeros(d, dtype=np.float64)
    w_out[active_mask] = res.x
    return {
        "feature_names": FEATURE_NAMES_10,
        "mean": [round(float(v), 8) for v in mean],
        "std": [round(float(v), 8) for v in std],
        "weights": [round(float(v), 8) for v in w_out],
        "bias": 0.0,
        "train_nll": round(float(res.fun), 6),
        "converged": bool(res.success),
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(Path("config/experiment_config.json").read_text(encoding="utf-8"))
    seed = int(cfg["seeds"]["data_split_seed"])
    rng = random.Random(seed + 777)
    k = int(cfg["data_spec"]["k_sweetwords"])
    spec = ContractSpec.from_config("config/experiment_config.json")

    # Stream Split C to collect empirical top pool, uniform tail reservoir, and TW-like Split C pool
    top_pool: List[Tuple[int, str]] = []
    tail_reservoir: List[str] = []
    tw_like_pool: List[str] = []
    tw_lex = json.loads(Path("data/assets/tw_attack_lexicon.json").read_text(encoding="utf-8"))
    tw_surnames = set(tw_lex["roots"]["surnames"])

    res_cap = 40000
    seen = 0
    with Path("data/splits/split_c_attack.tsv").open("r", encoding="ascii") as fc:
        for line in fc:
            cnt_s, pw = line.rstrip("\n").split("\t", 1)
            cnt = int(cnt_s)
            seen += 1
            if cnt >= 15:
                top_pool.append((cnt, pw))
            if len(tail_reservoir) < res_cap:
                tail_reservoir.append(pw)
            else:
                j = rng.randrange(seen)
                if j < res_cap:
                    tail_reservoir[j] = pw
            low = pw.lower()
            if len(tw_like_pool) < 4000 and (
                (len(pw) == 10 and pw.startswith("09") and pw.isdigit())
                or any(low.startswith(s) and len(low) > len(s) and low[len(s):].isdigit() for s in tw_surnames)
            ):
                tw_like_pool.append(pw)

    top_pws = [pw for _, pw in top_pool]
    top_wts = [cnt for cnt, _ in top_pool]

    # Sample 2,400 Split-C real passwords (1,800 empirical + 300 uniform tail + 300 TW-like)
    real_samples: List[str] = []
    real_samples.extend(rng.choices(top_pws, weights=top_wts, k=1800))
    real_samples.extend(rng.sample(tail_reservoir, 300))
    real_samples.extend(rng.choices(tw_like_pool, k=300) if tw_like_pool else rng.sample(tail_reservoir, 300))
    rng.shuffle(real_samples)

    # Construct generic textbook decoy sets strictly from Split C
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        train_jsonl = tmp / "split_c_ltr_train.jsonl"
        with train_jsonl.open("w", encoding="utf-8") as fout:
            for idx, real_pw in enumerate(real_samples):
                mode = idx % 4
                decoys = set()
                attempts = 0
                while len(decoys) < k - 1 and attempts < 500:
                    attempts += 1
                    if mode == 0:
                        cand = mutate_local(real_pw, rng, steps=rng.choice([1, 2]))
                    elif mode == 1:
                        cand = rand_ascii(rng)
                    elif mode == 2:
                        cand = rng.choice(tail_reservoir)
                    else:
                        r = rng.random()
                        if r < 0.30:
                            cand = mutate_local(real_pw, rng, steps=rng.choice([1, 2]))
                        elif r < 0.60:
                            cand = rand_ascii(rng)
                        else:
                            cand = rng.choice(tail_reservoir)
                    if cand != real_pw and 6 <= len(cand) <= 32:
                        decoys.add(cand)

                res = validate_account_output(
                    account_id=f"c_ltr_{idx:04d}",
                    real_password=real_pw,
                    candidates=[real_pw] + list(decoys),
                    seed=seed,
                    spec=spec,
                )
                if res.status == "OK":
                    fout.write(json.dumps({
                        "account_id": res.account_id,
                        "stratum": "split_c_train",
                        "status": res.status,
                        "real_password": real_pw,
                        "real_index": res.real_index,
                        "sweetwords": res.sweetwords,
                    }, ensure_ascii=False) + "\n")

        for tag, dict_path in [
            ("tw", "data/dicts/Dict_TW_Hybrid_500K.tsv"),
            ("intl", "data/dicts/Dict_INTL_500K.tsv"),
        ]:
            feat_tsv = tmp / f"feats_{tag}.tsv"
            subprocess.run([
                "build/dump_rt_features",
                "--input", str(train_jsonl),
                "--dict", dict_path,
                "--assets", "data/assets/split_c",
                "--tw-lexicon", "data/assets/tw_attack_lexicon.json",
                "--out", str(feat_tsv),
            ], check=True)

            rows = []
            labels = []
            with feat_tsv.open("r", encoding="ascii") as fp:
                for line in fp:
                    parts = line.rstrip("\n").split("\t")
                    labels.append(int(parts[1]))
                    rows.append([float(v) for v in parts[2:]])

            n_groups = len(rows) // k
            X = np.asarray(rows[: n_groups * k], dtype=np.float64).reshape(n_groups, k, 10)
            y_mat = np.asarray(labels[: n_groups * k], dtype=np.int64).reshape(n_groups, k)
            y_idx = y_mat.argmax(axis=1)

            mask_full = np.ones(10, dtype=bool)
            mask_nodict = np.ones(10, dtype=bool)
            mask_nodict[0] = False  # Exclude f_dict

            out_obj = {
                "dict_tag": tag,
                "train_groups": int(n_groups),
                "source": "split_c_attack.tsv ONLY (zero Split A/B leakage)",
                "rt_ltr_full": fit_listwise_ltr(X, y_idx, mask_full),
                "rt_ltr_nodict": fit_listwise_ltr(X, y_idx, mask_nodict),
            }
            out_path = Path(f"data/assets/split_c/ltr_weights_{tag}.json")
            out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
            print(f"[LTR-{tag}] groups={n_groups}, full_weights={dict(zip(FEATURE_NAMES_10, out_obj['rt_ltr_full']['weights']))}")

    print(f"[S3-2b] Completed Split-C LTR training in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
