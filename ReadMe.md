# Honeyword Evaluation Framework (`honeyword-eval-v3.1`)

本專案為「誘餌密碼生成演算法之脆弱性分析與評估框架設計」之官方原始碼、統計報表與實驗圖表倉儲。本框架結合 **C++17 高效能底層引擎**與 **Python 機器學習及統計管線**，在嚴格三向資料隔離與統一輸出契約下，對 16 支誘餌密碼（Honeywords）生成模型進行系統性安全評估與獨立紅隊驗證。

---

## 核心特色與方法論

* **嚴格三向資料隔離（Three-Way Data Isolation）**：
  * **Split A**：專供生成器訓練、對抗代理特徵（Ext-B）與 LLM 路由器（Ext-C）使用。
  * **Split B**：受測帳號池，包含校準集（`B_calib`）、五語系分層互異測試集（`B_test_unique`, $N = 2,000$）與真實重複分布測試集（`B_test_zipf`, $N = 2,000$）。
  * **Split C**：獨立建置診斷統計模型、Level 1 通用紅隊權重，以及 3,000 筆白箱知情敵手訓練帳號。
* **預註冊凍結機制**：於核心測試集 `B_test` 解鎖前凍結所有數學定義、超參數與紅隊權重（Git Tag: `v3.0-core-frozen`），全數實驗與圖表完成後封版於 `v3.1-final`。
* **統一輸出契約（Zero Silent Padding）**：每帳號必須輸出剛好 $k = 20$ 筆互不重複之可視 ASCII 字串（長度 $6\text{–}32$），禁止任何靜默隨機補齊；合法覆蓋率低於 $95\%$ 者標記 `[LOW_COV]`，打字誤觸風險（$\text{ED} \le 1$）獨立揭露。
* **九維無母數雙向平坦度診斷**：萃取字典常見度、群組幾何距離、馬可夫與 PCFG 機率及表面結構共 $M = 9$ 項特徵，計算真實密碼於組內排名之雙尾 Kolmogorov-Smirnov 距離 $D_{\text{KS}, j}$，並以瓶頸分數衡量雙向暴露風險：

  $$
  S_{\text{sys,cond}} = 1 - \max_{j \in \{1, \dots, 9\}} D_{\text{KS}, j}
  $$

---

## 受測模型總覽（共 16 支）

| 類別 | 數量 | 模型清單 |
| :--- | :---: | :--- |
| **上下界對照基準** | 3 | `ctrl_pos_empirical`, `ctrl_neg_star1`, `ctrl_neg_rand_ascii` |
| **經典生成演算法** | 7 | `gen_rethinking_syntax`, `gen_random_split_a`, `gen_tough_nuts_pure`, `gen_andreia_chaff`, `gen_markov_2gram`, `gen_tweaking_classic`, `gen_dist_tweaking` |
| **凍結後盲測模型** | 3 | `unseen_erguler_flat`, `unseen_pcfg_gen`, `unseen_hybrid_axb` |
| **對抗壓力測試（Ext-B）** | 1 | `adv_bees_opt`（蜜蜂演算法針對 $M=9$ 邊際偏態最佳化） |
| **本地 LLM 軌道（Ext-C）** | 2 | `mophoney_zeroshot`, `mophoney_full`（`Qwen2.5-1.5B-Instruct-Q4_K_M` + GBNF） |

---

## 核心實證結果摘要（`v3.1-final`）

| 驗證項目 | 關鍵實證結果 | 對應報表與圖表 |
| :--- | :--- | :--- |
| **H1 / H4 預測效度與盲測泛化** | $S_{\text{sys,cond}}$ 與通用紅隊 `rt_ltr_full` $\|\text{MeanRank} - 10.5\|$ 達 $\rho = -0.9436$（全 13 支, $p = 0.00002$）；排除對照組純實戰 10 支達 $\rho = -0.8788$（$p = 0.00152$）。實戰最佳為 `gen_rethinking_syntax`（$0.8805$, $0.1\text{ ms/acct}$）。 | `docs/stage5_reports/stage5_core_report.md`<br>`docs/figures/fig1_h1_h4_h6_validity.png` |
| **H2 台灣在地化稽核** | 於 `T2_tw_local`（$n=350$）上，國際 500K 字典 Top-1 僅 $0.00\%\text{–}4.80\%$；獨立台灣規則升至 $69.03\%\text{–}85.66\%$，於零詞根重疊子集（$n=175$）仍達 $43.66\%\text{–}71.94\%$。 | `docs/stage5_reports/stage5_core_report.md`<br>`docs/figures/fig2_h2_tw_localization.png` |
| **H3 超參數穩健性（OFAT）** | 6 項超參數 13 組單因子擾動下，Kendall's $W$ 達 $0.9978$（全 13 支）、$0.9983$（實戰 10 支）與 $1.0000$（已知 7 支），遠高於萬次隨機零基準 P99（$0.160\text{–}0.202$）。 | `docs/stage5_reports/stage5_ofat_h3.md`<br>`docs/figures/fig3_h3_ofat_sensitivity.png` |
| **H5 雙池跨帳號與跨站交集** | 揭露雙向頻次外洩：Unique 池 `min_freq` 達 $6.5\%\text{–}7.8\%$，Zipf 池 `max_freq` 暴增至 $15.33\%\text{–}17.64\%$；跨站 $m=2$ 外洩交集鎖定實戰模型 $73.4\%\text{–}100\%$。 | `docs/stage5_reports/stage5_level2_h5.md`<br>`docs/figures/fig4_h5_level2_dualpool.png` |
| **H6-A 白箱知情敵手（Ext-A）** | 46 維 LightGBM 白箱敵手與 $S_{\text{sys,cond}}$ 達 $\rho = -0.9559$（全 13 支）／$-0.9030$（實戰 10 支），並精準揭露 `gen_andreia_chaff` 之非線性殘差（WB Top-1 $54.24\%$, $+20.09\%$）。 | `docs/stage6_reports/stage6_ext_a_informed.md`<br>`docs/figures/fig1_h1_h4_h6_validity.png` |
| **H6-B 對抗繞過壓測（Ext-B）** | `adv_bees_opt` 將 $S_{\text{sys,cond}}$ 推升至 $0.8770 \pm 0.0031$（`LTR_full` Top-1 僅 $10.61\%$），但遭白箱敵手擊穿至 $63.03\% \pm 0.99\%$（$+52.23\%$ 繞過殘差）。 | `docs/stage6_reports/stage6_ext_b_bees.md`<br>`docs/figures/fig1_h1_h4_h6_validity.png` |
| **H6-C 本地 LLM 探索（Ext-C）** | 於 $N_{\text{llm}}=400 \times 3$ 種子配對子集上，`mophoney_full` 較 `zeroshot` 提升 $+0.1238$（$0.3387 \to 0.4625$），但覆蓋率僅 $74.8\%\text{–}75.9\%$ 且延遲達 $12.96\text{ s/acct}$（較傳統模型慢逾 $10^5$ 倍）。 | `docs/stage6_reports/stage6_ext_c_mophoney.md`<br>`docs/figures/fig6_pareto_and_extc.png` |

---

## 倉儲目錄結構

```text
honeyword-eval-v3/
├── config/
│   └── experiment_config.json      # 全域實驗規格、分層設定與隨機種子
├── data/
│   └── ext_c_model.sha256          # Ext-C 本地量化模型 SHA-256 鎖定檔
├── src/
│   ├── engine/                     # C++17 核心引擎（hw_eval_engine, rt_engine, adv_bees_opt）
│   ├── pipeline/                   # Python 實驗管線、ContractValidator、Ext-A/B/C 模組
│   └── analysis/
│       └── generate_figures.py     # 6 張 300-DPI 論文級圖表繪製腳本
└── docs/
    ├── stage5_reports/             # Stage 5 核心、OFAT 與 Level 2 報表（JSON / MD）
    ├── stage6_reports/             # Stage 6 Ext-A / Ext-B / Ext-C 報表（JSON / MD）
    └── figures/                    # 6 張 300-DPI 實證圖表（fig1 ~ fig6）
```

> **註**：大型外洩語料字典、`runs/` 執行快取與約 1.04 GB 之本地量化模型（`Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`）因容量與授權考量未納入 Git 追蹤，模型完整性可透過 `data/ext_c_model.sha256` 核對。

---

## 執行環境與重現指令

* **測試環境**：Ubuntu 24.04 (WSL2)、`g++`（C++17, `-O3 -pthread`）、Python 3.14（`numpy`, `scipy`, `lightgbm`, `zxcvbn`, `matplotlib`）、`llama.cpp`（Ext-C 選用）。

```bash
# 1. 執行 Ext-B 對抗壓力測試（10 組隨機種子）
python3 -m src.pipeline.stage6_ext_b_bees

# 2. 執行 Ext-C 本地 LLM 50 筆測速開閘與 400 筆配對評估（需預先配置 llama-server 與 GGUF 模型）
python3 -m src.pipeline.stage6_ext_c_mophoney --mode pilot --threads 4
python3 -m src.pipeline.stage6_ext_c_mophoney --mode run --n-llm 400 --threads 4 --slots 2

# 3. 依據 docs/stage5_reports 與 docs/stage6_reports 重新產出全套 6 張 300-DPI 圖表
python3 -m src.analysis.generate_figures
```

---

## 生成式 AI 輔助開發聲明

本倉儲中之評估引擎、實驗管線與繪圖程式碼，係由作者擬定研究問題、數學定義、三向資料隔離規範與輸出契約後，運用生成式 AI 工具（Google Gemini）輔助撰寫與重構。所有程式碼均經作者實際於本地環境編譯、執行單元測試、檢核資料隔離與雜湊值，並獨立核對實驗輸出數據；作者對本專案中所有程式碼邏輯與實驗結果負完全責任。
