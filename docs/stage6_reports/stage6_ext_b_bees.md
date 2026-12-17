# Stage 6 Ext-B (H6-B): Adversarial Stress Test Against `M = 9` (`adv_bees_opt`)

Fixed Bees budget: `pop = 40`, `iters = 50` (strictly Split-A surrogate, zero Split-B/C leakage; excluded from H1/H4 main correlations).

## 1. Headline Stress-Test Outcome (`B_test_unique`, 10-seed mean, `dict = tw`)

| Metric | `adv_bees_opt` Result | Interpretation |
| :--- | :---: | :--- |
| **Coverage** | 100.0% | 2,000 accounts T_gen = 2607 ms (4 threads) |
| **Frozen `S_sys_cond`** | **0.8770 ± 0.0031** | Bottleneck: `f_length` (10/10) |
| **Typo `ED <= 1` Cand% (Acct%)** | 0.01% (0.1%) | Moderate-distance tweaks (`ED >= 2`) avoided typo blowup |
| **General Red Team `rt_ltr_full` Top-1** | 10.61% (\|Shift\|=2.35) | MeanRank = 8.15 |
| **White-Box `rt_informed` Top-1** | **63.03% ± 0.99%** | MeanRank = 1.96, \|Shift\| = 8.54, MRR = 0.7597 |
| **Expected WB Top-1 (from `real_10` trend)** | 10.80% | **Adversarial Residual = +52.23%** |

## 2. 9-Dimensional `D_KS` Profile of `adv_bees_opt`

| Feature | f_dict | f_nn_lev | f_nn_kbd | f_grp_lev | f_markov | f_pcfg | f_entropy | f_charclass | f_length |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D_KS` | 0.0278 | 0.0716 | 0.0338 | 0.0639 | 0.0961 | 0.1002 | 0.0997 | 0.1019 | 0.1230 |

## 3. Top White-Box Drivers Exploiting `adv_bees_opt` (LightGBM Gain)

| Rank | Feature | Gain |
| :---: | :--- | :---: |
| 1 | `luds_match_frac` | 29610.2 |
| 2 | `rank_f_nn_kbd` | 14148.2 |
| 3 | `rank_f_grp_lev` | 9060.3 |
| 4 | `rank_f_nn_lev` | 6224.4 |
| 5 | `raw_f_pcfg` | 5848.1 |
| 6 | `len_match_frac` | 5442.9 |
| 7 | `dmed_f_nn_lev` | 5101.1 |
| 8 | `raw_f_markov` | 3981.8 |

## 4. Level 2 Footprint (`B_test_unique`)
- Single-site: `decoy_unique_rate = 92.35%`, `D_KS_gfreq = 0.0667`, `max_decoy_freq = 251.3`
- Cross-site: `m=2 Lock = 92.14%` (`E[1/|I|] = 95.87%`), `m=5 Lock = 99.67%`
