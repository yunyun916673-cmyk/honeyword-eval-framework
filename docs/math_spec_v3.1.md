# Mathematical & Dual-Engine Specification (`math_spec_v3.1`)

## 1. Automated Non-Parametric Diagnostic Engine (`hw_eval_engine`, C++17)
- **Frozen Feature Set (`M = 9`)**:
  - Dictionary (1): `f_dict` (`-rank` in 500K dict, OOV = `-(dict_size + 1)`)
  - Geometric (3): `f_nn_lev`, `f_nn_kbd` (QWERTY 2D Euclidean + `c_shift`), `f_grp_lev` (mean pairwise Levenshtein)
  - Language (2): `f_markov` (mean per-step Laplace-smoothed n-gram log-prob, default order 3, `alpha = 1e-3`), `f_pcfg` (log-prob with floor `eps = 1e-9`)
  - Lexical (3): `f_entropy` (Shannon entropy), `f_charclass` (Euclidean distance to Split-C 4-class centroid), `f_length`
- **Deterministic Tie-Spreading**:
  - For account $i$ and feature $j$, let $L_{i,j} = |\{w \in W_i : f_j(w) < f_j(P_i)\}|$ and $E_{i,j} = |\{w \in W_i : |f_j(w) - f_j(P_i)| \le 10^{-12}\}|$.
  - Assign uniform probability mass $1 / E_{i,j}$ to discrete ranks $r \in \{L_{i,j}+1, \dots, L_{i,j}+E_{i,j}\}$.
- **Exact $O(k)$ Two-Sided KS & Bottleneck Score**:
  - $D_{\mathrm{KS}, j} = \max_{r \in \{1..k\}} |F_{\mathrm{emp}, j}(r/k) - r/k|$.
  - $S_{\mathrm{sys\_cond}} = 1 - \max_{j=1..M} D_{\mathrm{KS}, j}$, $\mathrm{bottleneck} = \arg\max_j D_{\mathrm{KS}, j}$.
- **Typo False-Alarm Proxy (Zero-Parameter)**:
  - Candidate rate: fraction of decoys $h \in W_i \setminus \{P_i\}$ with $\mathrm{Levenshtein}(h, P_i) \le 1$.
  - Account exposure rate: fraction of valid accounts with $\ge 1$ decoy satisfying $\mathrm{ED} \le 1$.
  - Secondary metric: keyboard-neighbor candidate rate ($\mathrm{kbd\_dist} \le 1.25$).

## 2. Independent General Red-Team Engine (`rt_engine`, C++17)
- **Data Isolation**: Trained strictly on `split_c_attack.tsv` and attacker-only `tw_attack_lexicon.json`.
- **6 General Attackers**: `rt_dict`, `rt_prob`, `rt_geom`, `rt_tw_rules`, `rt_ltr_full`, `rt_ltr_nodict`.
- **Query-Level Within-Group Standardization (LTR)**:
  - For each sweetword set $W_i$ ($|W_i| = k$), compute within-group mean $\mu_{i,d}$ and std $\sigma_{i,d}$ across the $k$ candidates for all 10 features ($M=9$ plus `f_tw_rule`), setting $z_{i,c,d} = (x_{i,c,d} - \mu_{i,d}) / \sigma_{i,d}$ if $\sigma_{i,d} > 10^{-12}$ else $0$.
  - Weights fitted by L2-regularized listwise softmax NLL strictly on Split-C synthetic groups (`ltr_weights_tw.json`, `ltr_weights_intl.json`).
- **Metrics**: `Top1`, `Top3_secondary`, `MRR`, `MeanRank`, and two-sided Kerckhoffs shift $|\mathrm{MeanRank} - (k+1)/2|$.
