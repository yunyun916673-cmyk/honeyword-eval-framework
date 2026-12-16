from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


STATUS_OK = "OK"
STATUS_INSUFFICIENT_UNIQUE = "INSUFFICIENT_UNIQUE"
STATUS_FORMAT_ERROR = "FORMAT_ERROR"
STATUS_TIMEOUT = "TIMEOUT"


@dataclass(frozen=True)
class ContractSpec:
    k_sweetwords: int = 20
    min_len: int = 6
    max_len: int = 32
    ascii_min: int = 33   # 0x21 '!'
    ascii_max: int = 126  # 0x7E '~'
    coverage_threshold: float = 0.95
    timeout_ms_per_account: float = 5000.0

    @classmethod
    def from_config(cls, config_path: str | Path = "config/experiment_config.json") -> "ContractSpec":
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        ds = data["data_spec"]
        ct = data["contract"]
        return cls(
            k_sweetwords=int(ds["k_sweetwords"]),
            min_len=int(ds["min_len"]),
            max_len=int(ds["max_len"]),
            ascii_min=int(ds["ascii_min"]),
            ascii_max=int(ds["ascii_max"]),
            coverage_threshold=float(ct["coverage_threshold"]),
            timeout_ms_per_account=float(ct["timeout_ms_per_account"]),
        )


@dataclass
class AccountValidationResult:
    account_id: str
    status: str
    sweetwords: Optional[List[str]]
    real_index: Optional[int]
    t_gen_ms: float
    peak_rss_mb: float
    reason: str = ""


@dataclass
class BatchTelemetrySummary:
    generator_id: str
    seed: int
    total_accounts: int
    ok_count: int
    insufficient_unique_count: int
    format_error_count: int
    timeout_count: int
    coverage: float
    low_coverage_flag: bool
    t_load_ms: float
    total_t_gen_ms: float
    mean_t_gen_ms: float
    max_peak_rss_mb: float
    total_tokens: Optional[int] = None
    results: List[AccountValidationResult] = field(default_factory=list)


def _deterministic_rng(seed: int, account_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{account_id}".encode("utf-8")).digest()
    sub_seed = int.from_bytes(digest[:8], "big")
    return random.Random(sub_seed)


def is_valid_token(token: object, spec: ContractSpec) -> bool:
    if not isinstance(token, str):
        return False
    n = len(token)
    if n < spec.min_len or n > spec.max_len:
        return False
    for ch in token:
        code = ord(ch)
        if code < spec.ascii_min or code > spec.ascii_max:
            return False
    return True


def validate_account_output(
    account_id: str,
    real_password: str,
    candidates: Optional[Sequence[str]],
    seed: int,
    spec: ContractSpec = ContractSpec(),
    t_gen_ms: float = 0.0,
    peak_rss_mb: float = 0.0,
    timed_out: bool = False,
) -> AccountValidationResult:
    if timed_out or t_gen_ms > spec.timeout_ms_per_account:
        return AccountValidationResult(
            account_id=account_id,
            status=STATUS_TIMEOUT,
            sweetwords=None,
            real_index=None,
            t_gen_ms=t_gen_ms,
            peak_rss_mb=peak_rss_mb,
            reason=f"Exceeded timeout ({t_gen_ms:.2f} ms > {spec.timeout_ms_per_account:.2f} ms)",
        )

    if candidates is None or not is_valid_token(real_password, spec):
        return AccountValidationResult(
            account_id=account_id,
            status=STATUS_FORMAT_ERROR,
            sweetwords=None,
            real_index=None,
            t_gen_ms=t_gen_ms,
            peak_rss_mb=peak_rss_mb,
            reason="Missing candidate sequence or invalid real_password format",
        )

    cand_list = list(candidates)
    for w in cand_list:
        if not is_valid_token(w, spec):
            return AccountValidationResult(
                account_id=account_id,
                status=STATUS_FORMAT_ERROR,
                sweetwords=None,
                real_index=None,
                t_gen_ms=t_gen_ms,
                peak_rss_mb=peak_rss_mb,
                reason="Invalid ASCII character or password length out of [6, 32]",
            )

    real_occurrences = sum(1 for w in cand_list if w == real_password)
    if real_occurrences != 1:
        return AccountValidationResult(
            account_id=account_id,
            status=STATUS_FORMAT_ERROR,
            sweetwords=None,
            real_index=None,
            t_gen_ms=t_gen_ms,
            peak_rss_mb=peak_rss_mb,
            reason=f"Real password must occur exactly once, got {real_occurrences}",
        )

    unique_words = list(dict.fromkeys(cand_list))
    if len(unique_words) < spec.k_sweetwords:
        return AccountValidationResult(
            account_id=account_id,
            status=STATUS_INSUFFICIENT_UNIQUE,
            sweetwords=None,
            real_index=None,
            t_gen_ms=t_gen_ms,
            peak_rss_mb=peak_rss_mb,
            reason=f"Only {len(unique_words)} unique sweetwords (< {spec.k_sweetwords})",
        )
    if len(unique_words) > spec.k_sweetwords:
        return AccountValidationResult(
            account_id=account_id,
            status=STATUS_FORMAT_ERROR,
            sweetwords=None,
            real_index=None,
            t_gen_ms=t_gen_ms,
            peak_rss_mb=peak_rss_mb,
            reason=f"Too many unique sweetwords ({len(unique_words)} > {spec.k_sweetwords})",
        )

    rng = _deterministic_rng(seed, account_id)
    rng.shuffle(unique_words)
    real_idx = unique_words.index(real_password)

    return AccountValidationResult(
        account_id=account_id,
        status=STATUS_OK,
        sweetwords=unique_words,
        real_index=real_idx,
        t_gen_ms=t_gen_ms,
        peak_rss_mb=peak_rss_mb,
        reason="OK",
    )


def summarize_batch(
    generator_id: str,
    seed: int,
    t_load_ms: float,
    results: Iterable[AccountValidationResult],
    spec: ContractSpec = ContractSpec(),
    total_tokens: Optional[int] = None,
) -> BatchTelemetrySummary:
    res_list = list(results)
    total = len(res_list)
    ok_cnt = sum(1 for r in res_list if r.status == STATUS_OK)
    insuf_cnt = sum(1 for r in res_list if r.status == STATUS_INSUFFICIENT_UNIQUE)
    fmt_cnt = sum(1 for r in res_list if r.status == STATUS_FORMAT_ERROR)
    to_cnt = sum(1 for r in res_list if r.status == STATUS_TIMEOUT)

    coverage = (ok_cnt / total) if total > 0 else 0.0
    total_gen = sum(r.t_gen_ms for r in res_list)
    mean_gen = (total_gen / total) if total > 0 else 0.0
    max_rss = max((r.peak_rss_mb for r in res_list), default=0.0)

    return BatchTelemetrySummary(
        generator_id=generator_id,
        seed=seed,
        total_accounts=total,
        ok_count=ok_cnt,
        insufficient_unique_count=insuf_cnt,
        format_error_count=fmt_cnt,
        timeout_count=to_cnt,
        coverage=coverage,
        low_coverage_flag=(coverage < spec.coverage_threshold),
        t_load_ms=t_load_ms,
        total_t_gen_ms=total_gen,
        mean_t_gen_ms=mean_gen,
        max_peak_rss_mb=max_rss,
        total_tokens=total_tokens,
        results=res_list,
    )
