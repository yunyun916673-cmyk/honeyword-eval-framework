# Stage 6 Ext-A (H6-A): White-Box Algorithm-Aware Upper Bound (`rt_informed`, LightGBM)

Strict 3-way isolation: Split-A generators -> 3,000 Split-C accounts (2,500 train / 500 val, 0 overlap with Split B) -> 46-dim LightGBM -> `B_test_unique` (2,000 accounts × 10 seeds).

## 1. General Red Team (`rt_ltr_full`) vs. White-Box Informed Attacker (`rt_informed`)

| Role | Generator | S_sys_cond | LTR_full Top1 | **WhiteBox Top1** | Top1 Gap | LTR \|Shift\| | **WhiteBox \|Shift\|** | Top WhiteBox Driver |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Control | `ctrl_pos_empirical` | 0.9845 | 4.95% | **5.25%** | +0.30% | 0.06 | **0.11** | `z_f_markov` |
| Seen | `gen_rethinking_syntax` | 0.8805 | 4.24% | **17.47%** | +13.23% | 0.67 | **1.58** | `z_f_pcfg` |
| Unseen | `unseen_erguler_flat` | 0.7807 | 2.79% | **11.62%** | +8.82% | 1.11 | **1.92** | `raw_f_pcfg` |
| Seen | `gen_random_split_a` | 0.7243 | 30.40% | **20.16%** | -10.24% | 2.41 | **1.30** | `z_f_dict` |
| Unseen | `unseen_pcfg_gen` | 0.7194 | 1.08% | **17.80%** | +16.71% | 2.86 | **3.07** | `raw_f_pcfg` |
| Seen | `gen_tough_nuts_pure` | 0.7057 | 30.70% | **19.25%** | -11.45% | 3.37 | **2.50** | `z_f_dict` |
| Seen | `gen_andreia_chaff` | 0.6708 | 24.10% | **54.24%** | +30.14% | 2.24 | **7.30** | `raw_f_pcfg` |
| Unseen | `unseen_hybrid_axb` | 0.6095 | 37.19% | **51.64%** | +14.46% | 4.49 | **6.68** | `rank_f_pcfg` |
| Seen | `gen_markov_2gram` | 0.5574 | 20.37% | **49.88%** | +29.50% | 3.08 | **6.59** | `z_f_pcfg` |
| Seen | `gen_tweaking_classic` | 0.4467 | 58.24% | **63.30%** | +5.07% | 7.36 | **7.43** | `raw_f_grp_lev` |
| Control | `ctrl_neg_rand_ascii` *(Extreme Rand Bound)* | 0.0521 | 84.93% | **99.79%** | +14.86% | 8.67 | **9.49** | `rank_f_markov` |
| Control | `ctrl_neg_star1` | 0.0500 | 98.79% | **100.00%** | +1.21% | 9.49 | **9.50** | `raw_f_grp_lev` |
| Seen | `gen_dist_tweaking` | 0.0500 | 99.76% | **100.00%** | +0.24% | 9.50 | **9.50** | `rank_f_grp_lev` |

## 2. H6-A Cross-Mechanism Predictive Validity (`S_sys_cond` vs. `rt_informed`)

| Subset | n | Target Metric | Spearman rho | Perm p (rho) | Kendall tau | Perm p (tau) | Aux Boot 95% CI |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `all_13` | 13 | `rt_informed_Top1` | **-0.9559** | 0.00001 | -0.8442 | 0.00002 | [-1.0, -0.7479] |
| `all_13` | 13 | `rt_informed_MRR` | **-0.9559** | 0.00001 | -0.8442 | 0.00001 | [-1.0, -0.7557] |
| `all_13` | 13 | `rt_informed_AbsRankShift` | **-0.9559** | 0.00001 | -0.8442 | 0.00001 | [-1.0, -0.7577] |
| `all_12_excl_rand_ascii` | 12 | `rt_informed_Top1` | **-0.9439** | 0.00003 | -0.8154 | 0.00003 | [-1.0, -0.7186] |
| `all_12_excl_rand_ascii` | 12 | `rt_informed_MRR` | **-0.9439** | 0.00001 | -0.8154 | 0.00004 | [-1.0, -0.7241] |
| `all_12_excl_rand_ascii` | 12 | `rt_informed_AbsRankShift` | **-0.9439** | 0.00004 | -0.8154 | 0.00003 | [-1.0, -0.75] |
| `real_10_no_ctrl` | 10 | `rt_informed_Top1` | **-0.9030** | 0.00074 | -0.7333 | 0.00214 | [-1.0, -0.6024] |
| `real_10_no_ctrl` | 10 | `rt_informed_MRR` | **-0.9030** | 0.00071 | -0.7333 | 0.00212 | [-1.0, -0.5998] |
| `real_10_no_ctrl` | 10 | `rt_informed_AbsRankShift` | **-0.9030** | 0.00084 | -0.7333 | 0.00220 | [-1.0, -0.5849] |

## 3. Residual Blind-Spot Analysis (`real_10_no_ctrl`, Positive Residual = More Vulnerable Under White-Box Than `S_sys_cond` Predicts)

| Generator | S_sys_cond | Obs WB Top1 | Pred WB Top1 | Residual (Obs-Pred) | Top WhiteBox Driver |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gen_andreia_chaff` | 0.6708 | 54.24% | 34.16% | **+20.09%** | `raw_f_pcfg` |
| `unseen_hybrid_axb` | 0.6095 | 51.64% | 41.10% | **+10.54%** | `rank_f_pcfg` |
| `gen_rethinking_syntax` | 0.8805 | 17.47% | 10.41% | **+7.06%** | `z_f_pcfg` |
| `gen_tweaking_classic` | 0.4467 | 63.30% | 59.54% | **+3.77%** | `raw_f_grp_lev` |
| `gen_markov_2gram` | 0.5574 | 49.88% | 47.00% | **+2.87%** | `z_f_pcfg` |
| `gen_dist_tweaking` | 0.0500 | 100.00% | 104.48% | **-4.48%** | `rank_f_grp_lev` |
| `gen_random_split_a` | 0.7243 | 20.16% | 28.10% | **-7.94%** | `z_f_dict` |
| `unseen_erguler_flat` | 0.7807 | 11.62% | 21.71% | **-10.09%** | `raw_f_pcfg` |
| `unseen_pcfg_gen` | 0.7194 | 17.80% | 28.65% | **-10.85%** | `raw_f_pcfg` |
| `gen_tough_nuts_pure` | 0.7057 | 19.25% | 30.21% | **-10.96%** | `z_f_dict` |
