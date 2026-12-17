# Stage 6 Ext-C (H6-C): Local Fixed-Weight LLM Exploration Track (`MoPHoney-Local`)

> **Isolation Boundary**: External pretrained track (`Qwen2.5-1.5B-Instruct-Q4_K_M`, GGUF SHA-256 `6a1a2eb6d15622bf...`, GBNF grammar constrained decoding). Strictly excluded from H1/H4 main correlations; small 1.5B 4-bit self-filtering limitations disclosed transparently.

Paired stratified subsample of `B_test_unique`: `N_llm = 400` (80/stratum) × 3 seeds `[101, 202, 303]`.

## 1. Paired Comparison (`MoPHoney-Local` vs. Core Reference Anchors on Identical Subsample)

| Track | Model | Cov% | S_sys_cond | Bottleneck | ED<=1 Cand% (Acct%) | LTR Top1 | MeanRank | \|Shift\| | ms/acct | Tokens/acct |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ext-C LLM | `mophoney_zeroshot` | 75.9% [LOW_COV] | **0.3387 ± 0.0031** | `f_markov (3/3)` | 0.00% (0.0%) | 38.20% | 7.75 | 2.75 | 11842.4 | 305 |
| Ext-C LLM | `mophoney_full` | 74.8% [LOW_COV] | **0.4625 ± 0.0110** | `f_pcfg (3/3)` | 0.22% (2.8%) | 33.38% | 6.73 | 3.77 | 12960.8 | 637 |
| Core Ref | `ctrl_pos_empirical` | 100.0% | **0.9217 ± 0.0052** | `f_markov (3/3)` | 0.00% (0.1%) | 5.17% | 10.76 | 0.26 | 0.0 | 0 |
| Core Ref | `gen_rethinking_syntax` | 100.0% | **0.8748 ± 0.0073** | `f_pcfg (2/3)` | 0.11% (0.8%) | 4.08% | 11.15 | 0.65 | 0.1 | 0 |
| Core Ref | `gen_random_split_a` | 100.0% | **0.7240 ± 0.0075** | `f_pcfg (3/3)` | 0.00% (0.0%) | 32.25% | 8.54 | 1.96 | 0.0 | 0 |
| Core Ref | `gen_andreia_chaff` | 100.0% | **0.6649 ± 0.0052** | `f_pcfg (3/3)` | 0.00% (0.0%) | 27.00% | 8.56 | 1.94 | 0.1 | 0 |
| Core Ref | `unseen_erguler_flat` | 100.0% | **0.7306 ± 0.0214** | `f_length (2/3)` | 0.00% (0.1%) | 3.58% | 11.87 | 1.37 | 0.1 | 0 |
| Core Ref | `unseen_hybrid_axb` | 100.0% | **0.6040 ± 0.0133** | `f_pcfg (3/3)` | 2.22% (35.5%) | 37.00% | 6.47 | 4.03 | 0.1 | 0 |

## 2. Router + Single-Batch Adversarial Filter Ablation (`mophoney_full - mophoney_zeroshot`)
- `Δ S_sys_cond` = **+0.1238**
- `Δ Typo ED<=1 Acct%` = **+2.77%**
- `Δ LTR_full Top-1` = **-4.82%** (`Δ |Shift|` = **+1.01**)
- Compute overhead: latency ratio **1.09×**, token ratio **2.09×**
