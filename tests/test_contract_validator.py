from src.pipeline.contract_validator import (
    ContractSpec,
    STATUS_FORMAT_ERROR,
    STATUS_INSUFFICIENT_UNIQUE,
    STATUS_OK,
    STATUS_TIMEOUT,
    summarize_batch,
    validate_account_output,
)


def _make_valid_set(real_pw: str = "taipei2027!") -> list[str]:
    decoys = [f"decoy_{i:02d}_pw" for i in range(19)]
    return [real_pw] + decoys


def test_config_loads_cleanly():
    spec = ContractSpec.from_config("config/experiment_config.json")
    assert spec.k_sweetwords == 20
    assert spec.min_len == 6
    assert spec.max_len == 32
    assert spec.coverage_threshold == 0.95


def test_valid_set_and_deterministic_shuffle():
    spec = ContractSpec()
    real_pw = "taipei2027!"
    raw = _make_valid_set(real_pw)

    r1 = validate_account_output("acc_001", real_pw, raw, seed=101, spec=spec, t_gen_ms=1.2, peak_rss_mb=42.0)
    r2 = validate_account_output("acc_001", real_pw, raw, seed=101, spec=spec, t_gen_ms=1.2, peak_rss_mb=42.0)
    r3 = validate_account_output("acc_001", real_pw, raw, seed=202, spec=spec, t_gen_ms=1.2, peak_rss_mb=42.0)

    assert r1.status == STATUS_OK
    assert r1.sweetwords is not None
    assert len(r1.sweetwords) == 20
    assert r1.sweetwords[r1.real_index] == real_pw
    # Same (account, seed) -> identical order; different seed -> independent shuffle
    assert r1.sweetwords == r2.sweetwords
    assert r1.sweetwords != r3.sweetwords


def test_fault_injection_insufficient_unique():
    spec = ContractSpec()
    real_pw = "taipei2027!"
    # Only 18 unique decoys + 1 real = 19 unique items
    dup_list = [real_pw] + [f"decoy_{i:02d}_pw" for i in range(18)] + ["decoy_00_pw"]
    res = validate_account_output("acc_002", real_pw, dup_list, seed=101, spec=spec)
    assert res.status == STATUS_INSUFFICIENT_UNIQUE
    assert res.sweetwords is None


def test_fault_injection_missing_or_duplicate_real_password():
    spec = ContractSpec()
    real_pw = "taipei2027!"

    missing = [f"decoy_{i:02d}_pw" for i in range(20)]
    r_miss = validate_account_output("acc_003", real_pw, missing, seed=101, spec=spec)
    assert r_miss.status == STATUS_FORMAT_ERROR

    twice = [real_pw, real_pw] + [f"decoy_{i:02d}_pw" for i in range(18)]
    r_twice = validate_account_output("acc_004", real_pw, twice, seed=101, spec=spec)
    assert r_twice.status == STATUS_FORMAT_ERROR


def test_fault_injection_illegal_ascii_and_length():
    spec = ContractSpec()
    real_pw = "taipei2027!"

    # Space (0x20) is outside 0x21..0x7E
    has_space = _make_valid_set(real_pw)
    has_space[5] = "bad space1"
    assert validate_account_output("acc_005", real_pw, has_space, seed=101, spec=spec).status == STATUS_FORMAT_ERROR

    # Non-ASCII Chinese character
    has_utf8 = _make_valid_set(real_pw)
    has_utf8[5] = "密碼123456"
    assert validate_account_output("acc_006", real_pw, has_utf8, seed=101, spec=spec).status == STATUS_FORMAT_ERROR

    # Too short (len 5)
    too_short = _make_valid_set(real_pw)
    too_short[5] = "abc12"
    assert validate_account_output("acc_007", real_pw, too_short, seed=101, spec=spec).status == STATUS_FORMAT_ERROR

    # Too long (len 33)
    too_long = _make_valid_set(real_pw)
    too_long[5] = "a" * 33
    assert validate_account_output("acc_008", real_pw, too_long, seed=101, spec=spec).status == STATUS_FORMAT_ERROR


def test_fault_injection_timeout():
    spec = ContractSpec(timeout_ms_per_account=100.0)
    real_pw = "taipei2027!"
    raw = _make_valid_set(real_pw)

    r_flag = validate_account_output("acc_009", real_pw, raw, seed=101, spec=spec, timed_out=True)
    assert r_flag.status == STATUS_TIMEOUT

    r_slow = validate_account_output("acc_010", real_pw, raw, seed=101, spec=spec, t_gen_ms=150.5)
    assert r_slow.status == STATUS_TIMEOUT


def test_batch_coverage_threshold_and_low_cov_flag():
    spec = ContractSpec(coverage_threshold=0.95)
    real_pw = "taipei2027!"
    raw = _make_valid_set(real_pw)

    # 19 OK + 1 FAIL = 95.0% -> pass
    ok_results = [validate_account_output(f"ok_{i}", real_pw, raw, seed=101, spec=spec) for i in range(19)]
    fail_res = validate_account_output("fail_0", real_pw, ["short"], seed=101, spec=spec)

    summary_pass = summarize_batch("gen_test", 101, t_load_ms=12.5, results=ok_results + [fail_res], spec=spec)
    assert summary_pass.coverage == 0.95
    assert summary_pass.low_coverage_flag is False

    # 18 OK + 2 FAIL = 90.0% -> [LOW_COV]
    summary_low = summarize_batch("gen_test", 101, t_load_ms=12.5, results=ok_results[:18] + [fail_res, fail_res], spec=spec)
    assert summary_low.coverage == 0.90
    assert summary_low.low_coverage_flag is True
