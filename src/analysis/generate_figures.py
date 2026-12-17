from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
})

SHORT_NAME = {
    "ctrl_pos_empirical": "Ctrl-Pos (Empirical)",
    "ctrl_neg_star1": "Ctrl-Neg (Star-1)",
    "ctrl_neg_rand_ascii": "Ctrl-Neg (RandASCII)",
    "gen_rethinking_syntax": "Rethinking",
    "gen_random_split_a": "Random-SplitA",
    "gen_tough_nuts_pure": "ToughNuts-20%",
    "gen_andreia_chaff": "Andreia-Chaff",
    "gen_markov_2gram": "Markov-2gram",
    "gen_tweaking_classic": "Tweaking-Classic",
    "gen_dist_tweaking": "Dist-Tweaking",
    "unseen_erguler_flat": "Erguler-Flat*",
    "unseen_pcfg_gen": "PCFG-Gen*",
    "unseen_hybrid_axb": "Hybrid-4x5*",
    "adv_bees_opt": "Adv-Bees (Ext-B)",
    "mophoney_zeroshot": "MoPHoney-0shot",
    "mophoney_full": "MoPHoney-Full",
}

ROLE_COLORS = {
    "Control": "#5C6BC0",
    "Seen": "#00897B",
    "Unseen": "#FB8C00",
    "Adversarial": "#D32F2F",
    "Ext-C LLM": "#8E24AA",
}

ROLE_MARKERS = {
    "Control": "s",
    "Seen": "o",
    "Unseen": "^",
    "Adversarial": "D",
    "Ext-C LLM": "P",
}

LEADER = dict(arrowstyle="-", color="#999999", lw=0.75, shrinkA=1, shrinkB=3)


def load_reports() -> Dict[str, Dict]:
    s5 = Path("docs/stage5_reports")
    s6 = Path("docs/stage6_reports")
    return {
        "core": json.loads((s5 / "stage5_core_report.json").read_text(encoding="utf-8")),
        "ofat": json.loads((s5 / "stage5_ofat_h3.json").read_text(encoding="utf-8")),
        "l2": json.loads((s5 / "stage5_level2_h5.json").read_text(encoding="utf-8")),
        "ext_a": json.loads((s6 / "stage6_ext_a_informed.json").read_text(encoding="utf-8")),
        "ext_b": json.loads((s6 / "stage6_ext_b_bees.json").read_text(encoding="utf-8")),
        "ext_c": json.loads((s6 / "stage6_ext_c_mophoney.json").read_text(encoding="utf-8")),
    }


def fig1_validity_and_adversarial(R: Dict[str, Dict], out_dir: Path) -> None:
    """Fig 1: H1/H4 (S_sys vs LTR |Shift|) and H6-A/H6-B (S_sys vs White-Box Top-1 + Adv-Bees)."""
    core_tw = R["core"]["generator_summary"]["tw"]
    ext_a = R["ext_a"]["per_generator"]
    ext_b = R["ext_b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    gids = list(core_tw.keys())
    real_10 = [g for g in gids if core_tw[g]["role"] != "Control"]
    x_line = np.linspace(0.02, 1.0, 100)

    # --- Panel A: S_sys_cond vs rt_ltr_full |MeanRank - 10.5| ---
    # Explicit non-overlapping data coordinates: (tx, ty, ha, use_leader)
    labels_a = {
        "ctrl_neg_star1":        (0.13, 9.95, "left", True),
        "gen_dist_tweaking":     (0.13, 9.25, "left", True),
        "ctrl_neg_rand_ascii":   (0.13, 8.45, "left", True),
        "gen_tweaking_classic":  (0.49, 7.45, "left", False),
        "unseen_hybrid_axb":     (0.66, 5.10, "left", True),
        "gen_tough_nuts_pure":   (0.77, 4.30, "left", True),
        "unseen_pcfg_gen":       (0.80, 3.50, "left", True),
        "gen_markov_2gram":      (0.49, 3.15, "right", True),
        "gen_andreia_chaff":     (0.55, 2.25, "right", True),
        "gen_random_split_a":    (0.67, 1.55, "right", True),
        "unseen_erguler_flat":   (0.71, 0.85, "right", True),
        "gen_rethinking_syntax": (0.86, 1.38, "left", True),
        "ctrl_pos_empirical":    (1.03, -0.35, "right", True),
    }

    for g in gids:
        role = core_tw[g]["role"]
        x = core_tw[g]["S_sys_cond_mean"]
        y = core_tw[g]["attackers"]["rt_ltr_full"]["AbsRankShift"]
        ax1.scatter(x, y, c=ROLE_COLORS[role], marker=ROLE_MARKERS[role], s=70, zorder=4, edgecolors="white", linewidths=0.7)
        tx, ty, ha, use_ld = labels_a[g]
        ax1.annotate(
            SHORT_NAME[g], xy=(x, y), xytext=(tx, ty),
            ha=ha, va="center", fontsize=7.6, color="#222222",
            arrowprops=LEADER if use_ld else None,
        )

    bx = ext_b["diagnostic_tw"]["S_sys_cond_mean"]
    by_sh = ext_b["red_team_general_tw"]["rt_ltr_full"]["AbsRankShift"]
    ax1.scatter(bx, by_sh, c=ROLE_COLORS["Adversarial"], marker=ROLE_MARKERS["Adversarial"], s=95, zorder=5, edgecolors="black", linewidths=0.8)
    ax1.annotate(
        "Adv-Bees (Ext-B)", xy=(bx, by_sh), xytext=(0.90, 2.75),
        ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=ROLE_COLORS["Adversarial"],
        arrowprops=dict(arrowstyle="-", color=ROLE_COLORS["Adversarial"], lw=0.8, shrinkB=4),
    )

    xs = np.array([core_tw[g]["S_sys_cond_mean"] for g in gids])
    ys = np.array([core_tw[g]["attackers"]["rt_ltr_full"]["AbsRankShift"] for g in gids])
    m, b = np.polyfit(xs, ys, 1)
    ax1.plot(x_line, m * x_line + b, color="#555555", linestyle="--", linewidth=1.2, alpha=0.75, zorder=2)

    h4_all = R["core"]["h1_h4_correlations"]["tw"]["H4_all_13_ctrl_seen_unseen"]["rt_ltr_full_AbsRankShift"]
    h4_r10 = R["core"]["h1_h4_correlations"]["tw"]["H4_real_10_no_ctrl"]["rt_ltr_full_AbsRankShift"]
    ax1.text(
        0.03, 0.04,
        f"All 13 Core: rho = {h4_all['spearman_rho']:.3f} (p = {h4_all['perm_p_rho_2tail']:.5f})\n"
        f"Real 10 (no ctrl): rho = {h4_r10['spearman_rho']:.3f} (p = {h4_r10['perm_p_rho_2tail']:.5f})",
        transform=ax1.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#BBBBBB"),
    )
    ax1.set_title("(a) Core Predictive Validity: S_sys vs. General LTR |Rank Shift|")
    ax1.set_xlabel("Frozen Diagnostic Score (S_sys_cond, higher = flatter)")
    ax1.set_ylabel("General Red-Team |MeanRank - 10.5| (lower = safer)")
    ax1.set_xlim(-0.02, 1.07)
    ax1.set_ylim(-0.75, 10.55)

    # --- Panel B: S_sys_cond vs White-Box rt_informed Top-1 (%) + Adv-Bees Residual ---
    labels_b = {
        "ctrl_neg_star1":        (0.14, 104.5, "left", True),
        "gen_dist_tweaking":     (0.14, 97.5,  "left", True),
        "ctrl_neg_rand_ascii":   (0.14, 90.5,  "left", True),
        "gen_tweaking_classic":  (0.39, 63.3,  "right", True),
        "gen_markov_2gram":      (0.49, 45.5,  "right", True),
        "unseen_hybrid_axb":     (0.57, 36.5,  "right", True),
        "gen_andreia_chaff":     (0.71, 56.5,  "left", True),
        "gen_random_split_a":    (0.84, 36.0,  "right", True),
        "gen_tough_nuts_pure":   (0.65, 27.5,  "right", True),
        "unseen_pcfg_gen":       (0.64, 17.5,  "right", True),
        "unseen_erguler_flat":   (0.66, 7.5,   "right", True),
        "gen_rethinking_syntax": (0.91, 22.0,  "left", True),
        "ctrl_pos_empirical":    (1.02, -3.2,  "right", True),
    }

    for g in gids:
        role = ext_a[g]["role"]
        x = ext_a[g]["S_sys_cond"]
        y = ext_a[g]["Top1"] * 100.0
        ax2.scatter(x, y, c=ROLE_COLORS[role], marker=ROLE_MARKERS[role], s=70, zorder=4, edgecolors="white", linewidths=0.7)
        tx, ty, ha, use_ld = labels_b[g]
        ax2.annotate(
            SHORT_NAME[g], xy=(x, y), xytext=(tx, ty),
            ha=ha, va="center", fontsize=7.6, color="#222222",
            arrowprops=LEADER if use_ld else None,
        )

    xr = np.array([ext_a[g]["S_sys_cond"] for g in real_10])
    yr = np.array([ext_a[g]["Top1"] * 100.0 for g in real_10])
    mr, br = np.polyfit(xr, yr, 1)
    ax2.plot(x_line, np.clip(mr * x_line + br, 0, 105), color="#555555", linestyle="--", linewidth=1.2, alpha=0.75, zorder=2)

    by_wb = ext_b["whitebox_rt_informed"]["Top1"] * 100.0
    pred_wb = ext_b["adversarial_evasion_audit"]["predicted_wb_Top1_from_real10_trend"] * 100.0
    ax2.scatter(bx, by_wb, c=ROLE_COLORS["Adversarial"], marker=ROLE_MARKERS["Adversarial"], s=105, zorder=6, edgecolors="black", linewidths=0.9)
    ax2.annotate(
        "", xy=(bx, by_wb - 1.8), xytext=(bx, pred_wb + 1.5),
        arrowprops=dict(arrowstyle="<->", color=ROLE_COLORS["Adversarial"], lw=1.6),
    )
    ax2.text(
        bx + 0.02, (by_wb + pred_wb) / 2.0 + 3.0,
        f"+{by_wb - pred_wb:.1f}%",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color=ROLE_COLORS["Adversarial"],
    )
    ax2.annotate(
        f"Adv-Bees (Ext-B)\nWB Top-1 = {by_wb:.1f}%\n(+{by_wb - pred_wb:.1f}% evasion gap)",
        xy=(bx, by_wb + 1.5), xytext=(0.56, 84.0),
        ha="left", va="center", fontsize=8.0, fontweight="bold", color=ROLE_COLORS["Adversarial"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF5F5", edgecolor=ROLE_COLORS["Adversarial"], alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=ROLE_COLORS["Adversarial"], lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )

    h6a_all = R["ext_a"]["h6a_cross_mechanism_validity"]["all_13"]["rt_informed_Top1"]
    h6a_r10 = R["ext_a"]["h6a_cross_mechanism_validity"]["real_10_no_ctrl"]["rt_informed_Top1"]
    ax2.text(
        0.03, 0.04,
        f"All 13 Core: rho = {h6a_all['spearman_rho']:.3f} (p = {h6a_all['perm_p_rho_2tail']:.5f})\n"
        f"Real 10 (no ctrl): rho = {h6a_r10['spearman_rho']:.3f} (p = {h6a_r10['perm_p_rho_2tail']:.5f})",
        transform=ax2.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#BBBBBB"),
    )
    ax2.set_title("(b) Cross-Mechanism Validity (H6-A) & Adversarial Evasion (H6-B)")
    ax2.set_xlabel("Frozen Diagnostic Score (S_sys_cond, higher = flatter)")
    ax2.set_ylabel("White-Box LightGBM Top-1 Attack Rate (%)")
    ax2.set_xlim(-0.02, 1.09)
    ax2.set_ylim(-7.5, 110.0)

    handles = [
        plt.Line2D([0], [0], marker=ROLE_MARKERS[k], color="w", label=lbl, markerfacecolor=ROLE_COLORS[k], markersize=8, markeredgecolor="black" if k == "Adversarial" else "white")
        for k, lbl in [
            ("Control", "Control Bounds (n=3)"),
            ("Seen", "Seen Classic Generators (n=7)"),
            ("Unseen", "Unseen Blind-Test Generators* (n=3)"),
            ("Adversarial", "Adversarial Stress Test (Ext-B, excl. H1/H4)"),
        ]
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=8.8)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_dir / "fig1_h1_h4_h6_validity.png", bbox_inches="tight")
    plt.close(fig)


def fig2_h2_tw_localization(R: Dict[str, Dict], out_dir: Path) -> None:
    """Fig 2: H2 Taiwan Localization Audit (INTL Dict vs TW Dict vs TW Rules Covered vs Unseen-Root)."""
    h2 = R["core"]["h2_localization"]
    order = [
        "ctrl_pos_empirical",
        "unseen_hybrid_axb",
        "gen_rethinking_syntax",
        "gen_tweaking_classic",
        "gen_markov_2gram",
        "gen_dist_tweaking",
        "gen_tough_nuts_pure",
        "unseen_pcfg_gen",
        "unseen_erguler_flat",
        "gen_random_split_a",
        "gen_andreia_chaff",
    ]
    labels = [SHORT_NAME[g] for g in order]
    v_intl = [h2["all_tw_local"][g]["intl_rt_dict"] * 100.0 for g in order]
    v_twd = [h2["all_tw_local"][g]["tw_rt_dict"] * 100.0 for g in order]
    v_cov = [h2["rule_covered"][g]["rt_tw_rules"] * 100.0 for g in order]
    v_uns = [h2["unseen_root_gen"][g]["rt_tw_rules"] * 100.0 for g in order]

    x = np.arange(len(order))
    w = 0.20

    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    ax.bar(x - 1.5 * w, v_intl, width=w, label="INTL-500K Dict (All T2_tw_local)", color="#90A4AE")
    ax.bar(x - 0.5 * w, v_twd, width=w, label="TW-Hybrid-500K Dict (All T2_tw_local)", color="#42A5F5")
    ax.bar(x + 0.5 * w, v_cov, width=w, label="Independent TW Rules (rule_covered, n=175)", color="#E53935")
    ax.bar(x + 1.5 * w, v_uns, width=w, label="Independent TW Rules (unseen_root_gen, n=175; 0% overlap)", color="#FB8C00")

    ax.axhline(5.0, color="#333333", linestyle=":", linewidth=1.2, label="Ideal Random Guess Baseline (1/k = 5%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.8)
    ax.set_ylabel("Top-1 Attack Success Rate on T2_tw_local (%)")
    ax.set_ylim(0, 124)
    ax.set_title("H2: Taiwan Localization Vulnerability — International Dict Blindness vs. Zero-Overlap TW Rules")
    ax.legend(loc="upper center", ncol=2, fontsize=8.3)

    for idx in [2, 6, 8, 10]:
        ax.text(x[idx] + 1.5 * w + 0.05, v_uns[idx] + 1.6, f"{v_uns[idx]:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#BF360C", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_h2_tw_localization.png", bbox_inches="tight")
    plt.close(fig)


def fig3_h3_ofat_sensitivity(R: Dict[str, Dict], out_dir: Path) -> None:
    """Fig 3: H3 OFAT Kendall's W vs 10,000-Iter Random Null + k=10/20/50 Convergence."""
    ofat = R["ofat"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9))

    subs = [("all_13", "All 13 Core"), ("real_10_no_controls", "Real 10 (No Ctrl)"), ("seen_7", "Seen 7 Only")]
    x = np.arange(len(subs))
    w = 0.25
    obs_w = [ofat["concordance"][k]["kendall_W"] for k, _ in subs]
    null_m = [ofat["concordance"][k]["null_distribution"]["null_mean"] for k, _ in subs]
    null_99 = [ofat["concordance"][k]["null_distribution"]["null_p99"] for k, _ in subs]

    b1 = ax1.bar(x - w, obs_w, width=w, label="Observed Kendall's W (13 OFAT Configs)", color="#00897B")
    b2 = ax1.bar(x, null_99, width=w, label="Random Permutation Null P99 (B=10,000)", color="#EF5350")
    b3 = ax1.bar(x + w, null_m, width=w, label="Random Permutation Null Mean", color="#B0BEC5")
    ax1.axhline(0.85, color="#1565C0", linestyle="--", linewidth=1.3, label="Pre-registered Threshold (W >= 0.85)")

    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#004D40")
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0, color="#B71C1C")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in subs], fontsize=9.2)
    ax1.set_ylim(0, 1.13)
    ax1.set_ylabel("Kendall's Coefficient of Concordance (W)")
    ax1.set_title("(a) H3 Rank Stability Across 13 OFAT Perturbations")
    ax1.legend(loc="center right", fontsize=8.0)

    k_vals = [10, 20, 50]
    k_keys = ["k_target=10", "baseline", "k_target=50"]
    show_gens = [
        ("ctrl_pos_empirical", "#5C6BC0", "s"),
        ("gen_rethinking_syntax", "#00897B", "o"),
        ("unseen_erguler_flat", "#FB8C00", "^"),
        ("gen_random_split_a", "#26A69A", "v"),
        ("gen_andreia_chaff", "#8D6E63", "P"),
        ("unseen_hybrid_axb", "#FFA726", "D"),
        ("gen_tweaking_classic", "#AB47BC", "X"),
        ("gen_dist_tweaking", "#D32F2F", "*"),
    ]
    for gid, col, mk in show_gens:
        vals = [ofat["mean_S_sys_cond"][kk][gid] for kk in k_keys]
        ax2.plot(k_vals, vals, marker=mk, color=col, linewidth=1.8, markersize=6.5, label=SHORT_NAME[gid])

    ax2.plot(k_vals, [1.0 / k for k in k_vals], color="black", linestyle=":", linewidth=1.2, label="Theoretical Floor (1/k)")
    ax2.set_xticks(k_vals)
    ax2.set_xticklabels(["k = 10", "k = 20 (Base)", "k = 50"])
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Sweetword Set Size (k)")
    ax2.set_ylabel("S_sys_cond (3-seed mean)")
    ax2.set_title("(b) Convergence Under Sweetword Set Size Scaling (k = 10, 20, 50)")
    ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_h3_ofat_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def fig4_h5_level2_dualpool(R: Dict[str, Dict], out_dir: Path) -> None:
    """Fig 4: H5 Bidirectional Frequency Leakage (Unique vs Zipf) & Cross-Site Intersection."""
    l2 = R["l2"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    sel = [
        "ctrl_pos_empirical",
        "unseen_pcfg_gen",
        "unseen_erguler_flat",
        "gen_rethinking_syntax",
        "gen_markov_2gram",
        "gen_andreia_chaff",
        "gen_random_split_a",
        "gen_tough_nuts_pure",
        "unseen_hybrid_axb",
        "gen_dist_tweaking",
    ]
    y_pos = np.arange(len(sel))
    h = 0.34
    min_u = [l2["single_site_unique"][g]["min_freq_top1"] * 100.0 for g in sel]
    max_z = [l2["single_site_zipf"][g]["max_freq_top1"] * 100.0 for g in sel]

    ax1.barh(y_pos + h / 2, min_u, height=h, color="#1E88E5", label="Unique Pool: min_freq Filter (High-Collision)")
    ax1.barh(y_pos - h / 2, max_z, height=h, color="#E53935", label="Zipf Pool: max_freq Filter (Under-Collision)")
    ax1.axvline(5.0, color="#333333", linestyle=":", linewidth=1.2, label="Random Baseline (5%)")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([SHORT_NAME[g] for g in sel], fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Single-Site Cross-Account Top-1 Identification Rate (%)")
    ax1.set_xlim(0, 22.5)
    ax1.set_title("(a) H5 Dual-Pool Audit: Bidirectional Frequency Leakage")
    ax1.legend(loc="upper right", fontsize=7.8)

    m_list = [2, 3, 5]
    cs_gens = [
        ("gen_tweaking_classic", "#AB47BC", "o"),
        ("ctrl_pos_empirical", "#5C6BC0", "s"),
        ("gen_rethinking_syntax", "#00897B", "^"),
        ("unseen_pcfg_gen", "#FF7043", "v"),
        ("unseen_erguler_flat", "#FB8C00", "D"),
        ("gen_markov_2gram", "#8D6E63", "P"),
        ("gen_random_split_a", "#D32F2F", "*"),
    ]
    for gid, col, mk in cs_gens:
        locks = [l2["cross_site_unique"][gid][f"m={m}"]["exact_lock_rate"] * 100.0 for m in m_list]
        ax2.plot(m_list, locks, marker=mk, color=col, linewidth=2.0, markersize=7, label=SHORT_NAME[gid])

    ax2.set_xticks(m_list)
    ax2.set_xticklabels(["m = 2 breaches", "m = 3 breaches", "m = 5 breaches"])
    ax2.set_ylim(30, 105)
    ax2.set_ylabel("Exact Password Lock Rate (|Intersection| = 1, %)")
    ax2.set_title("(b) Cross-Site Sweetword Intersection Under Password Reuse")
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_h5_level2_dualpool.png", bbox_inches="tight")
    plt.close(fig)


def fig5_stratified_heatmap(R: Dict[str, Dict], out_dir: Path) -> None:
    """Fig 5: Marginal Stratified S_sys_cond Heatmap vs Discrete Uniform MC Null."""
    strat = R["core"]["stratified_marginal_tw"]
    mc_null = R["core"]["mc_uniform_null_by_slice"]

    slices = [
        ("stratum:T1_empirical", "T1 Empirical (n=600)"),
        ("stratum:T2_weak", "T2 Weak (n=350)"),
        ("stratum:T2_intl_struct", "T2 Intl-Struct (n=350)"),
        ("stratum:T2_tw_local", "T2 TW-Local (n=350)"),
        ("stratum:T2_strong_rand", "T2 Strong-Rand (n=350)"),
        ("zxcvbn:0", "zxcvbn = 0 (n=142)"),
        ("zxcvbn:1", "zxcvbn = 1 (n=797)"),
        ("zxcvbn:2", "zxcvbn = 2 (n=324)"),
        ("zxcvbn:3", "zxcvbn = 3 (n=297)"),
        ("zxcvbn:4", "zxcvbn = 4 (n=440)"),
    ]
    cols = [
        "MC_NULL",
        "ctrl_pos_empirical",
        "gen_rethinking_syntax",
        "unseen_erguler_flat",
        "gen_random_split_a",
        "gen_tough_nuts_pure",
        "unseen_pcfg_gen",
        "gen_andreia_chaff",
        "unseen_hybrid_axb",
        "gen_markov_2gram",
        "gen_tweaking_classic",
    ]
    col_labels = ["MC Null\n(Ideal)"] + [SHORT_NAME[c].replace(" (", "\n(") for c in cols[1:]]

    mat = np.zeros((len(slices), len(cols)), dtype=np.float64)
    for i, (sk, _) in enumerate(slices):
        mat[i, 0] = mc_null[sk]["null_mean_S_sys"]
        for j, g in enumerate(cols[1:], 1):
            mat[i, j] = strat[sk][g]["S_sys_mean"]

    fig, ax = plt.subplots(figsize=(12.6, 5.8))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.05, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(col_labels, rotation=26, ha="right", fontsize=8.4)
    ax.set_yticks(np.arange(len(slices)))
    ax.set_yticklabels([lbl for _, lbl in slices], fontsize=8.8)

    ax.axhline(4.5, color="white", linewidth=2.5)
    ax.axvline(0.5, color="white", linewidth=2.5)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val > 0.62 else "#111111"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=7.8, fontweight="bold" if j == 0 else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Stratified S_sys_cond (10-seed mean)", fontsize=9.2)
    ax.set_title("Marginal Stratified Diagnostic Flatness vs. Finite-Sample Discrete Uniform MC Null (B = 5,000)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_stratified_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def fig6_pareto_and_extc(R: Dict[str, Dict], out_dir: Path) -> None:
    """Fig 6: Security-Efficiency Pareto Frontier (Log Latency) & Ext-C Paired Ablation."""
    core_tw = R["core"]["generator_summary"]["tw"]
    tel = R["core"]["telemetry_summary"]
    ext_b = R["ext_b"]
    ext_c = R["ext_c"]["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5))

    # --- Panel A: Global Security-Efficiency Landscape (Log ms/acct vs S_sys_cond) ---
    real_10 = [g for g in core_tw if core_tw[g]["role"] != "Control"]
    pts = []
    for g in real_10:
        ms_acct = tel[g]["t_gen_ms_mean"] / 2000.0
        sec = core_tw[g]["S_sys_cond_mean"]
        pts.append((g, core_tw[g]["role"], ms_acct, sec))

    pts.append(("adv_bees_opt", "Adversarial", ext_b["telemetry"]["t_gen_ms_mean"] / 2000.0, ext_b["diagnostic_tw"]["S_sys_cond_mean"]))
    pts.append(("mophoney_zeroshot", "Ext-C LLM", ext_c["mophoney_zeroshot"]["mean_t_gen_ms_per_acct"], ext_c["mophoney_zeroshot"]["S_sys_cond_mean"]))
    pts.append(("mophoney_full", "Ext-C LLM", ext_c["mophoney_full"]["mean_t_gen_ms_per_acct"], ext_c["mophoney_full"]["S_sys_cond_mean"]))

    # All labels strictly inside plot bounds (zero y-axis collision, zero box collision)
    labels_p = {
        "gen_random_split_a":    (0.024, 0.945, "left",  True),
        "gen_rethinking_syntax": (0.16,  0.905, "left",  True),
        "adv_bees_opt":          (2.6,   0.885, "left",  True),
        "unseen_erguler_flat":   (0.45,  0.805, "left",  True),
        "unseen_pcfg_gen":       (0.45,  0.735, "left",  True),
        "gen_andreia_chaff":     (0.45,  0.668, "left",  True),
        "unseen_hybrid_axb":     (0.45,  0.602, "left",  True),
        "gen_tough_nuts_pure":   (0.032, 0.530, "left",  True),
        "gen_tweaking_classic":  (0.095, 0.445, "left",  False),
        "gen_markov_2gram":      (3.0,   0.555, "left",  True),
        "gen_dist_tweaking":     (2.2,   0.055, "left",  False),
        "mophoney_full":         (48000, 0.595, "right", True),
        "mophoney_zeroshot":     (48000, 0.165, "right", True),
    }

    for g, role, x_ms, y_s in pts:
        ax1.scatter(x_ms, y_s, c=ROLE_COLORS[role], marker=ROLE_MARKERS[role], s=82, zorder=5, edgecolors="black" if role in ("Adversarial", "Ext-C LLM") else "white", linewidths=0.8)
        tx, ty, ha, use_ld = labels_p[g]
        lbl = SHORT_NAME[g]
        if role == "Ext-C LLM":
            lbl += "\n[LOW_COV ~75%]"
        ax1.annotate(
            lbl, xy=(x_ms, y_s), xytext=(tx, ty),
            ha=ha, va="center", fontsize=7.6, color="#222222",
            fontweight="bold" if role in ("Adversarial", "Ext-C LLM") else "normal",
            arrowprops=LEADER if use_ld else None,
        )

    p_ids = sorted(R["core"]["pareto_real10"]["by_S_sys_and_latency"], key=lambda g: tel[g]["t_gen_ms_mean"])
    px = [tel[g]["t_gen_ms_mean"] / 2000.0 for g in p_ids]
    py = [core_tw[g]["S_sys_cond_mean"] for g in p_ids]
    ax1.plot(px, py, color="#00695C", linestyle="-", linewidth=2.0, zorder=3, label="Core Pareto Frontier (Real 10)")

    ax1.set_xscale("log")
    ax1.set_xlim(0.018, 75000)
    ax1.set_ylim(0.0, 1.03)
    ax1.set_xlabel("Generation Latency per Account (ms, log scale)")
    ax1.set_ylabel("Frozen Diagnostic Score (S_sys_cond)")
    ax1.set_title("(a) Security-Efficiency Frontier: 10^5x Latency Gap of Local LLM")
    ax1.annotate(
        "~130,000x slower\n& 0.41 lower S_sys",
        xy=(10000, 0.46), xytext=(12, 0.30),
        ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#6A1B9A", lw=1.4, connectionstyle="arc3,rad=-0.10"),
        fontsize=8.1, fontweight="bold", color="#6A1B9A",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F3E5F5", edgecolor="#8E24AA"),
    )

    # --- Panel B: Ext-C Paired Subsample (N_llm = 400 x 3 seeds) ---
    p_models = [
        "mophoney_zeroshot",
        "mophoney_full",
        "unseen_hybrid_axb",
        "gen_andreia_chaff",
        "gen_random_split_a",
        "unseen_erguler_flat",
        "gen_rethinking_syntax",
        "ctrl_pos_empirical",
    ]
    x = np.arange(len(p_models))
    w = 0.27
    s_vals = [ext_c[m]["S_sys_cond_mean"] * 100.0 for m in p_models]
    cov_vals = [ext_c[m]["coverage"] * 100.0 for m in p_models]
    ltr_vals = [ext_c[m]["ltr_full_Top1"] * 100.0 for m in p_models]

    ax2.bar(x - w, s_vals, width=w, label="S_sys_cond (×100, higher better)", color="#00897B")
    ax2.bar(x, cov_vals, width=w, label="Contract Coverage (%, higher better)", color="#5C6BC0")
    ax2.bar(x + w, ltr_vals, width=w, label="LTR_full Top-1 Attack (%, lower safer)", color="#E53935")

    ax2.axvline(1.5, color="#8E24AA", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(0.45, 104, "Ext-C LLM\n(1.5B 4-bit)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#6A1B9A")
    ax2.text(4.5, 104, "Paired Core Reference Anchors\n(Identical 400 Accounts)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#37474F")

    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_NAME[m] for m in p_models], rotation=25, ha="right", fontsize=8.3)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Percentage / Scaled Score (%)")
    ax2.set_title("(b) H6-C Paired Comparison (N_llm = 400 × 3 Seeds)")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_pareto_and_extc.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path("docs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    R = load_reports()

    fig1_validity_and_adversarial(R, out_dir)
    fig2_h2_tw_localization(R, out_dir)
    fig3_h3_ofat_sensitivity(R, out_dir)
    fig4_h5_level2_dualpool(R, out_dir)
    fig5_stratified_heatmap(R, out_dir)
    fig6_pareto_and_extc(R, out_dir)

    print("Regenerated 6 clean 300-DPI figures in docs/figures/:")
    for f in sorted(out_dir.glob("*.png")):
        print(f"  - {f} ({f.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
