# Stage 5 Core Experiment Report (`honeyword-eval-v3.1`, `B_test_unique`, 10-seed mean)

## 1. Main Diagnostic, Typo, Red-Team & Telemetry Table (`dict = tw`)

| Role | Generator | Cov% | S_sys_cond (Mean±SD) | Bottleneck | ED<=1 Cand% (Acct%) | LTR_full Top1 | MeanRank | \|Shift\| | LTR_nodict \|Shift\| | T_gen(ms) | RSS(MB) | Pareto |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Control | `ctrl_pos_empirical` | 100.0% | 0.9845 ± 0.0043 | `f_nn_kbd` (5/10) | 0.01% (0.1%) | 4.95% | 10.50 | 0.06 | 0.05 | 44.1 | 37.1 | - |
| Seen | `gen_rethinking_syntax` | 100.0% | 0.8805 ± 0.0032 | `f_pcfg` (10/10) | 0.06% (0.6%) | 4.24% | 11.17 | 0.67 | 1.25 | 174.3 | 68.0 | YES |
| Unseen | `unseen_erguler_flat` | 100.0% | 0.7807 ± 0.0024 | `f_grp_lev` (6/10) | 0.00% (0.1%) | 2.79% | 11.61 | 1.11 | 1.63 | 278.2 | 208.0 | no |
| Seen | `gen_random_split_a` | 100.0% | 0.7243 ± 0.0031 | `f_pcfg` (10/10) | 0.00% (0.0%) | 30.40% | 8.09 | 2.41 | 2.34 | 76.8 | 154.3 | YES |
| Unseen | `unseen_pcfg_gen` | 100.0% | 0.7194 ± 0.0048 | `f_pcfg` (10/10) | 0.01% (0.1%) | 1.08% | 13.36 | 2.86 | 3.42 | 144.6 | 75.0 | no |
| Seen | `gen_tough_nuts_pure` | 100.0% | 0.7057 ± 0.0047 | `f_pcfg` (10/10) | 0.00% (0.0%) | 30.70% | 7.13 | 3.37 | 3.58 | 100.8 | 154.4 | no |
| Seen | `gen_andreia_chaff` | 100.0% | 0.6708 ± 0.0049 | `f_pcfg` (10/10) | 0.00% (0.0%) | 24.10% | 8.26 | 2.24 | 2.52 | 219.4 | 53.8 | no |
| Unseen | `unseen_hybrid_axb` | 100.0% | 0.6095 ± 0.0043 | `f_pcfg` (10/10) | 2.43% (38.2%) | 37.19% | 6.01 | 4.49 | 4.38 | 198.4 | 154.4 | no |
| Seen | `gen_markov_2gram` | 100.0% | 0.5574 ± 0.0032 | `f_pcfg` (10/10) | 0.00% (0.0%) | 20.37% | 7.42 | 3.08 | 3.82 | 2947.7 | 53.5 | no |
| Seen | `gen_tweaking_classic` | 100.0% | 0.4467 ± 0.0044 | `f_markov` (10/10) | 40.51% (66.4%) | 58.24% | 3.14 | 7.36 | 7.58 | 86.6 | 41.7 | no |
| Control | `ctrl_neg_rand_ascii` | 100.0% | 0.0521 ± 0.0007 | `f_markov` (10/10) | 0.00% (0.0%) | 84.93% | 1.83 | 8.67 | 8.84 | 135.7 | 42.3 | - |
| Control | `ctrl_neg_star1` | 100.0% | 0.0500 ± 0.0000 | `f_grp_lev` (10/10) | 100.00% (100.0%) | 98.79% | 1.01 | 9.49 | 9.50 | 49.6 | 41.6 | - |
| Seen | `gen_dist_tweaking` | 100.0% | 0.0500 ± 0.0000 | `f_grp_lev` (10/10) | 0.00% (0.0%) | 99.76% | 1.00 | 9.50 | 9.50 | 2071.2 | 41.6 | no |

## 2. H1 & H4 Pre-registered Generator-Level Correlations (`dict = tw`, Dual-Reported With & Without Controls)

| Subset | n | Target Metric | Spearman rho | Perm p (rho) | Kendall tau | Perm p (tau) | Exact? | Aux Boot 95% CI (rho) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1_base_10_ctrl_seen` | 10 | `rt_ltr_full_Top1` | **-0.8754** | 0.00175 | -0.7191 | 0.00314 | MC100k | [-0.9969, -0.395] |
| `H1_base_10_ctrl_seen` | 10 | `rt_ltr_full_AbsRankShift` | **-0.9362** | 0.00017 | -0.8540 | 0.00015 | MC100k | [-1.0, -0.6233] |
| `H1_base_10_ctrl_seen` | 10 | `rt_ltr_nodict_Top1` | **-0.8875** | 0.00123 | -0.7641 | 0.00150 | MC100k | [-1.0, -0.4717] |
| `H1_base_10_ctrl_seen` | 10 | `rt_ltr_nodict_AbsRankShift` | **-0.9848** | 0.00001 | -0.9439 | 0.00001 | MC100k | [-1.0, -0.8113] |
| `H1_seen_7_no_ctrl` | 7 | `rt_ltr_full_Top1` | **-0.6786** | 0.10952 | -0.5238 | 0.13611 | YES | [-1.0, 0.1852] |
| `H1_seen_7_no_ctrl` | 7 | `rt_ltr_full_AbsRankShift` | **-0.8214** | 0.03413 | -0.7143 | 0.03016 | YES | [-1.0, 0.0435] |
| `H1_seen_7_no_ctrl` | 7 | `rt_ltr_nodict_Top1` | **-0.7143** | 0.08810 | -0.6190 | 0.06905 | YES | [-1.0, 0.0588] |
| `H1_seen_7_no_ctrl` | 7 | `rt_ltr_nodict_AbsRankShift` | **-0.9643** | 0.00278 | -0.9048 | 0.00278 | YES | [-1.0, -0.6981] |
| `H4_all_13_ctrl_seen_unseen` | 13 | `rt_ltr_full_Top1` | **-0.8391** | 0.00068 | -0.6581 | 0.00126 | MC100k | [-0.974, -0.4576] |
| `H4_all_13_ctrl_seen_unseen` | 13 | `rt_ltr_full_AbsRankShift` | **-0.9436** | 0.00002 | -0.8645 | 0.00001 | MC100k | [-1.0, -0.7077] |
| `H4_all_13_ctrl_seen_unseen` | 13 | `rt_ltr_nodict_Top1` | **-0.8501** | 0.00043 | -0.6839 | 0.00075 | MC100k | [-0.9773, -0.4971] |
| `H4_all_13_ctrl_seen_unseen` | 13 | `rt_ltr_nodict_AbsRankShift` | **-0.9766** | 0.00001 | -0.9161 | 0.00001 | MC100k | [-1.0, -0.8479] |
| `H4_real_10_no_ctrl` | 10 | `rt_ltr_full_Top1` | **-0.7333** | 0.01972 | -0.5556 | 0.02945 | MC100k | [-0.9861, -0.1445] |
| `H4_real_10_no_ctrl` | 10 | `rt_ltr_full_AbsRankShift` | **-0.8788** | 0.00152 | -0.7778 | 0.00106 | MC100k | [-1.0, -0.4615] |
| `H4_real_10_no_ctrl` | 10 | `rt_ltr_nodict_Top1` | **-0.7576** | 0.01489 | -0.6000 | 0.01716 | MC100k | [-0.987, -0.2075] |
| `H4_real_10_no_ctrl` | 10 | `rt_ltr_nodict_AbsRankShift` | **-0.9515** | 0.00010 | -0.8667 | 0.00016 | MC100k | [-1.0, -0.6875] |

## 3. H2 Localization Audit (`T2_tw_local`: Overall, `rule_covered` n=175, `unseen_root_gen` n=175)

| Generator | All INTL dict | All TW dict | All TW rules | Covered TW rules | Unseen-Root TW rules |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ctrl_pos_empirical` | 4.80% | 4.80% | 5.34% | 10.11% | 0.57% |
| `ctrl_neg_star1` | 4.80% | 5.49% | 34.17% | 46.74% | 21.60% |
| `ctrl_neg_rand_ascii` | 4.80% | 5.66% | 79.40% | 99.26% | 59.54% |
| `gen_tweaking_classic` | 4.77% | 5.57% | 69.57% | 78.00% | 61.14% |
| `gen_dist_tweaking` | 4.80% | 5.66% | 76.20% | 96.80% | 55.60% |
| `gen_markov_2gram` | 4.06% | 4.91% | 72.31% | 90.11% | 54.51% |
| `gen_rethinking_syntax` | 3.14% | 3.37% | 69.03% | 94.40% | 43.66% |
| `gen_andreia_chaff` | 3.26% | 4.17% | 85.66% | 99.37% | 71.94% |
| `gen_tough_nuts_pure` | 4.57% | 5.46% | 82.51% | 99.26% | 65.77% |
| `gen_random_split_a` | 4.46% | 5.31% | 85.40% | 98.86% | 71.94% |
| `unseen_erguler_flat` | 0.11% | 0.26% | 84.77% | 99.09% | 70.46% |
| `unseen_pcfg_gen` | 0.00% | 0.00% | 83.46% | 99.20% | 67.71% |
| `unseen_hybrid_axb` | 4.57% | 5.46% | 43.03% | 55.03% | 31.03% |

## 4. Marginal Stratified `S_sys_cond` vs. Discrete Uniform MC Null (`B = 5,000`)

| Slice | N_s | MC Null Mean (P05) | `ctrl_pos` | `andreia` | `tough_nuts` | `rand_A` | `rethink` | `markov2` | `erguler` | `pcfg` | `hybrid_axb` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stratum:T1_empirical` | 600 | 0.952 (0.935) | 0.972 | 0.671 | 0.712 | 0.731 | 0.748 | 0.642 | 0.868 | 0.712 | 0.611 |
| `stratum:T2_weak` | 350 | 0.937 (0.916) | 0.961 | 0.115 | 0.100 | 0.103 | 0.804 | 0.124 | 0.411 | 0.538 | 0.066 |
| `stratum:T2_intl_struct` | 350 | 0.937 (0.916) | 0.958 | 0.304 | 0.403 | 0.449 | 0.878 | 0.312 | 0.416 | 0.418 | 0.289 |
| `stratum:T2_tw_local` | 350 | 0.937 (0.916) | 0.968 | 0.593 | 0.654 | 0.618 | 0.752 | 0.839 | 0.477 | 0.379 | 0.604 |
| `stratum:T2_strong_rand` | 350 | 0.937 (0.916) | 0.963 | 0.230 | 0.281 | 0.144 | 0.754 | 0.692 | 0.120 | 0.117 | 0.306 |
| `zxcvbn:0` | 142 | 0.901 (0.868) | 0.821 | 0.132 | 0.111 | 0.111 | 0.796 | 0.161 | 0.407 | 0.531 | 0.085 |
| `zxcvbn:1` | 797 | 0.958 (0.944) | 0.847 | 0.295 | 0.345 | 0.372 | 0.887 | 0.339 | 0.748 | 0.815 | 0.248 |
| `zxcvbn:2` | 324 | 0.935 (0.912) | 0.814 | 0.725 | 0.758 | 0.861 | 0.702 | 0.689 | 0.706 | 0.513 | 0.650 |
| `zxcvbn:3` | 297 | 0.931 (0.908) | 0.800 | 0.484 | 0.596 | 0.520 | 0.781 | 0.806 | 0.371 | 0.359 | 0.546 |
| `zxcvbn:4` | 440 | 0.944 (0.923) | 0.838 | 0.239 | 0.293 | 0.199 | 0.719 | 0.732 | 0.156 | 0.132 | 0.339 |
