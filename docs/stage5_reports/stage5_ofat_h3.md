# Stage 5C: H3 OFAT Structural Sensitivity & Random-Null Kendall's W

Seeds averaged per configuration: `[101, 202, 303]` (`B_test_unique`, N=2,000, dict=TW).

## 1. Kendall's W vs. 10,000-Iteration Random Permutation Null

| Subset | n | Configs | Observed W | chi2 | p-value | Null Mean | Null P95 | Null P99 | Min tau vs Base | Pass (`W >= 0.85` & `> P99`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `all_13` | 13 | 13 | **0.9978** | 155.66 | 4.008e-27 | 0.0769 | 0.1320 | 0.1598 | 0.9678 | PASS |
| `real_10_no_controls` | 10 | 13 | **0.9983** | 116.80 | 6.035e-21 | 0.0772 | 0.1405 | 0.1782 | 0.9556 | PASS |
| `seen_7` | 7 | 13 | **1.0000** | 78.00 | 9.244e-15 | 0.0770 | 0.1572 | 0.2025 | 1.0000 | PASS |

## 2. Generator S_sys_cond Across Key OFAT Settings (incl. `k=10, 20, 50` Convergence)

| Generator | k=10 | Baseline (k=20) | k=50 | Max Delta (k=20 params) |
| :--- | :---: | :---: | :---: | :---: |
| `ctrl_pos_empirical` | 0.9832 | 0.9872 | 0.9785 | 0.0040 |
| `ctrl_neg_star1` | 0.1000 | 0.0500 | 0.0200 | 0.0000 |
| `ctrl_neg_rand_ascii` | 0.1015 | 0.0523 | 0.0230 | 0.0382 |
| `gen_tweaking_classic` | 0.4738 | 0.4492 | 0.4295 | 0.0557 |
| `gen_dist_tweaking` | 0.1019 | 0.0500 | 0.0200 | 0.0000 |
| `gen_markov_2gram` | 0.5742 | 0.5542 | 0.5511 | 0.0068 |
| `gen_rethinking_syntax` | 0.8815 | 0.8806 | 0.8798 | 0.0036 |
| `gen_andreia_chaff` | 0.7127 | 0.6685 | 0.6433 | 0.0333 |
| `gen_tough_nuts_pure` | 0.7262 | 0.7028 | 0.6921 | 0.0030 |
| `gen_random_split_a` | 0.7467 | 0.7245 | 0.7153 | 0.0004 |
| `unseen_erguler_flat` | 0.7881 | 0.7784 | 0.7706 | 0.0011 |
| `unseen_pcfg_gen` | 0.7277 | 0.7185 | 0.7164 | 0.0053 |
| `unseen_hybrid_axb` | 0.6003 | 0.6084 | 0.5956 | 0.0480 |
