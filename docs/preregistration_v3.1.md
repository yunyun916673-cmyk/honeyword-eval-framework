# Pre-Registration Protocol: honeyword-eval-v3.1 (2027 TISF)

- **Freeze Tag**: `v3.0-core-frozen` (end of Stage 4)
- **Final Tag**: `v3.1-final` (end of Stage 6/7)
- **Data Split Seed**: `202703` (strict disjoint Split A / Split B / Split C)
- **Zipf Pool Exception**: `B_test_unique` and `B_test_zipf` both belong to Split B and are separate evaluation tracks; string overlap between them is explicitly permitted and whitelisted in isolation audit.
- **Core Suite**: 13 generators (3 Control + 7 Seen + 3 Unseen) x 10 seeds x 2 dicts (`Dict_INTL_500K`, `Dict_TW_Hybrid_500K`).
- **Frozen Features (`M = 9`)**: `f_dict`, `f_nn_lev`, `f_nn_kbd`, `f_grp_lev`, `f_markov`, `f_pcfg`, `f_entropy`, `f_charclass`, `f_length`.
- **Coverage Gate**: `Coverage >= 95.0%`; below threshold flagged `[LOW_COV]`; dual-axis reporting (`Coverage` vs `S_sys_cond`).
- **Statistical Primaries**: Generator-level seed averaging (`n = 13` all core & `n = 10` real-only dual reporting), effect sizes (`rho`, `tau`), exact permutation test (`100,000` perms), H3 Kendall's `W >= 0.85` vs `10,000` random-null permutations, marginal slicing (`N_s >= 50`) with account bootstrap (`B = 2,000`) & discrete uniform MC null (`B = 5,000`).
- **Extension Gates**:
  - Ext-A (`rt_informed`): Core done & `>= 14` days remaining.
  - Ext-B (`adv_bees_opt`): Ext-A done & `>= 10` days remaining.
  - Ext-C (`MoPHoney-Local`): Ext-B done/skipped & 50-account stratified pilot `t_p75 <= 45s` (`<= 25s -> N=400`, `26-45s -> N=250`, `> 45s -> NO-GO`).
- **Cross-Version Statement**: Absolute scores from v3.1 are NOT directly comparable to v2 due to fresh split seed and benchmark sets; only qualitative trend consistency is checked.
