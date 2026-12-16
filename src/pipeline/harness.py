from __future__ import annotations

import abc
import hashlib
import json
import random
import resource
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from src.pipeline.contract_validator import (
    AccountValidationResult,
    BatchTelemetrySummary,
    ContractSpec,
    STATUS_FORMAT_ERROR,
    STATUS_OK,
    summarize_batch,
    validate_account_output,
)


def current_peak_rss_mb() -> float:
    # Linux ru_maxrss is in kilobytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def derive_account_rng(seed: int, generator_id: str, account_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{generator_id}:{account_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


class BaseGenerator(abc.ABC):
    generator_id: str = "base"

    def load(self) -> None:
        """Load Split-A assets or model weights."""
        return None

    @abc.abstractmethod
    def generate_sweetwords(
        self,
        real_password: str,
        k: int,
        rng: random.Random,
        stratum: Optional[str] = None,
    ) -> Sequence[str]:
        """Return k candidate sweetwords containing real_password exactly once."""
        raise NotImplementedError


def run_generator_batch(
    generator: BaseGenerator,
    accounts: Iterable[Dict[str, str]],
    seed: int,
    spec: ContractSpec = ContractSpec(),
    output_jsonl: Optional[str | Path] = None,
) -> BatchTelemetrySummary:
    t0 = time.perf_counter()
    generator.load()
    t_load_ms = (time.perf_counter() - t0) * 1000.0

    results: List[AccountValidationResult] = []
    out_fp = None
    if output_jsonl is not None:
        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_fp = out_path.open("w", encoding="utf-8")

    try:
        for acc in accounts:
            acc_id = str(acc["account_id"])
            real_pw = str(acc["password"])
            stratum = acc.get("stratum")
            rng = derive_account_rng(seed, generator.generator_id, acc_id)

            g0 = time.perf_counter()
            try:
                cands = generator.generate_sweetwords(
                    real_password=real_pw,
                    k=spec.k_sweetwords,
                    rng=rng,
                    stratum=stratum,
                )
                t_gen_ms = (time.perf_counter() - g0) * 1000.0
                rss_mb = current_peak_rss_mb()
                res = validate_account_output(
                    account_id=acc_id,
                    real_password=real_pw,
                    candidates=cands,
                    seed=seed,
                    spec=spec,
                    t_gen_ms=t_gen_ms,
                    peak_rss_mb=rss_mb,
                )
            except Exception as exc:
                t_gen_ms = (time.perf_counter() - g0) * 1000.0
                rss_mb = current_peak_rss_mb()
                res = AccountValidationResult(
                    account_id=acc_id,
                    status=STATUS_FORMAT_ERROR,
                    sweetwords=None,
                    real_index=None,
                    t_gen_ms=t_gen_ms,
                    peak_rss_mb=rss_mb,
                    reason=f"Exception: {type(exc).__name__}: {exc}",
                )

            results.append(res)
            if out_fp is not None:
                row = {
                    "account_id": acc_id,
                    "stratum": stratum,
                    "status": res.status,
                    "real_password": real_pw,
                    "real_index": res.real_index,
                    "sweetwords": res.sweetwords,
                    "t_gen_ms": round(res.t_gen_ms, 4),
                    "peak_rss_mb": round(res.peak_rss_mb, 2),
                    "reason": res.reason if res.status != STATUS_OK else "",
                }
                out_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        if out_fp is not None:
            out_fp.close()

    return summarize_batch(
        generator_id=generator.generator_id,
        seed=seed,
        t_load_ms=t_load_ms,
        results=results,
        spec=spec,
    )
