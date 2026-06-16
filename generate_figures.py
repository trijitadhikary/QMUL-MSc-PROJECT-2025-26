"""Generate publication-quality thesis figures from experiment CSV data.

Usage:
    python generate_figures.py

Output: figures/ directory with .png files.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "PC": "#4C72B0",
    "GES": "#DD8452",
    "NOTEARS": "#55A868",
    "SoftPriorGES": "#C44E52",
    "SoftPriorNOTEARS": "#8172B2",
}
ALG_ORDER = ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"]
ALG_MARKERS = {"PC": "o", "GES": "s", "NOTEARS": "D", "SoftPriorGES": "^", "SoftPriorNOTEARS": "v"}

DATA = Path("data")
OUT = Path("figures")
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / path)
    df["snr"] = df["snr"].fillna("clean").astype(str).replace("nan", "clean")
    return df


def snr_sort_key(snr_val):
    if snr_val == "clean":
        return (-1, 0)
    return (0, -float(snr_val))


def alg_filter(df):
    return df[df["algorithm"].isin(ALG_ORDER) & (df["algorithm"].isin(COLORS))]


def clean_labels(ax):
    ax.set_xlabel(ax.get_xlabel(), fontweight="bold")
    ax.set_ylabel(ax.get_ylabel(), fontweight="bold")


# =====================================================================
# Fig 1: F1 vs SNR — Fine Noise Sweep
# =====================================================================

def fig1_f1_vs_snr():
    df = load("noise_fine_sweep_results.csv")
    df = df[df["success"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    for idx, mech in enumerate(["linear", "tanh"]):
        ax = axes[idx]
        sub = df[df["mechanism"] == mech]
        snr_order = sorted(sub["snr"].unique(), key=snr_sort_key)

        for alg in ALG_ORDER:
            if alg not in sub["algorithm"].values:
                continue
            means, stds = [], []
            for s in snr_order:
                vals = sub[(sub["algorithm"] == alg) & (sub["snr"] == s)]["adjacency_f1"]
                means.append(vals.mean())
                stds.append(vals.std())
            # Map clean -> "∞" for display
            x_labels = [s if s != "clean" else "∞" for s in snr_order]
            x_pos = range(len(snr_order))
            ax.errorbar(
                x_pos, means, yerr=stds,
                color=COLORS[alg], marker=ALG_MARKERS[alg],
                label=alg, capsize=3, linewidth=1.5, markersize=6,
            )

        ax.set_title(f"Mechanism: {mech}")
        ax.set_xticks(range(len(snr_order)))
        ax.set_xticklabels(["∞" if s == "clean" else str(s) for s in snr_order])
        ax.set_xlabel("SNR")
        if idx == 0:
            ax.set_ylabel("Adjacency F1")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(frameon=False)

    fig.suptitle("Figure 1: Adjacency F1 vs. Noise Level", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_f1_vs_snr.png")
    print("  -> figures/fig1_f1_vs_snr.png")
    plt.close(fig)


# =====================================================================
# Fig 2: Algorithm Comparison at each Node Size
# =====================================================================

def fig2_algorithm_comparison():
    df = load("scale_sweep_results.csv")
    df = df[df["success"] & (df["snr"] == "2.0")]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)

    for idx, mech in enumerate(["linear", "tanh"]):
        ax = axes[idx]
        sub = df[df["mechanism"] == mech]

        # Group by algorithm and n_nodes
        piv = sub.pivot_table(
            index="algorithm", columns="n_nodes",
            values="adjacency_f1", aggfunc="mean",
        )
        piv = piv.reindex([a for a in ALG_ORDER if a in piv.index])

        x = np.arange(len(piv.index))
        width = 0.25
        colors = [COLORS.get(a, "#333") for a in piv.index]

        for j, nn in enumerate(piv.columns):
            offset = (j - 1) * width
            bars = ax.bar(x + offset, piv[nn], width, label=f"{int(nn)} nodes",
                          color=plt.cm.Blues(0.3 + j * 0.3), edgecolor="k", linewidth=0.5)
            # Add value labels on bars
            for bar, val in zip(bars, piv[nn]):
                if val > 0.01:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                            f"{val:.2f}", ha="center", fontsize=7)

        ax.set_xticks(x)
        ax.set_xticklabels(piv.index, rotation=30, ha="right")
        ax.set_title(f"Mechanism: {mech}")
        ax.set_ylabel("Adjacency F1" if idx == 0 else "")
        ax.set_ylim(0, 1.1)
        ax.legend(frameon=False, title="Node count")

    fig.suptitle("Figure 2: Algorithm Comparison by Graph Size (SNR=2)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_algorithm_comparison.png")
    print("  -> figures/fig2_algorithm_comparison.png")
    plt.close(fig)


# =====================================================================
# Fig 3: Threshold Sweep — F1 vs w_threshold
# =====================================================================

def fig3_threshold_sweep():
    df = load("threshold_sweep_results.csv")
    df = df[df["success"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    for idx, mech in enumerate(["linear", "tanh"]):
        ax = axes[idx]
        sub = df[df["mechanism"] == mech]

        for alg in ["NOTEARS", "SoftPriorNOTEARS"]:
            grp = sub[sub["algorithm"] == alg].groupby("notears_w_threshold")["adjacency_f1"]
            thresholds = sorted(grp.groups.keys())
            means = [grp.mean()[t] for t in thresholds]
            stds = [grp.std()[t] for t in thresholds]
            ax.errorbar(
                thresholds, means, yerr=stds,
                color=COLORS[alg], marker=ALG_MARKERS[alg],
                label=alg, capsize=3, linewidth=1.5, markersize=6,
            )

        ax.set_title(f"Mechanism: {mech}")
        ax.set_xlabel("$w_{threshold}$")
        if idx == 0:
            ax.set_ylabel("Adjacency F1")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(frameon=False)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    fig.suptitle("Figure 3: NOTEARS Threshold Optimization", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_threshold_sweep.png")
    print("  -> figures/fig3_threshold_sweep.png")
    plt.close(fig)


# =====================================================================
# Fig 4: Sample Size Effect
# =====================================================================

def fig4_sample_size():
    df = load("sample_sweep_results.csv")
    df = df[df["success"]]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for alg in ALG_ORDER:
        if alg not in df["algorithm"].values:
            continue
        grp = df[df["algorithm"] == alg].groupby("n_samples")["adjacency_f1"]
        ns = sorted(grp.groups.keys())
        means = [grp.mean()[n] for n in ns]
        stds = [grp.std()[n] for n in ns]
        ax.errorbar(
            ns, means, yerr=stds,
            color=COLORS[alg], marker=ALG_MARKERS[alg],
            label=alg, capsize=3, linewidth=1.5, markersize=6,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Number of Samples")
    ax.set_ylabel("Adjacency F1")
    ax.set_ylim(0, 1.1)
    ax.set_xticks([100, 300, 1000, 5000])
    ax.set_xticklabels(["100", "300", "1K", "5K"])
    ax.legend(frameon=False, ncol=2)
    ax.set_title("Figure 4: Effect of Sample Size (linear, SNR=2)", fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT / "fig4_sample_size.png")
    print("  -> figures/fig4_sample_size.png")
    plt.close(fig)


# =====================================================================
# Fig 5: Prior Quality × Scale Trade-off
# =====================================================================

def fig5_prior_quality():
    df = load("prior_quality_scale_sweep_results_fixed.csv")
    df = df[df["success"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.5, 1]})

    # ― Panel A: SoftPriorGES by prior_scale × error_rate ―
    ax = axes[0]
    spg = df[df["algorithm"] == "SoftPriorGES"]
    scales = sorted(spg["prior_scale"].unique())
    err_rates = sorted(spg["prior_error_rate"].unique())
    x = np.arange(len(scales))
    width = 0.2
    err_colors = ["#2d6a4f", "#52b788", "#d4a373", "#bc4749"]

    for i, err in enumerate(err_rates):
        means = []
        for s in scales:
            vals = spg[(spg["prior_scale"] == s) & (spg["prior_error_rate"] == err)]["adjacency_f1"]
            means.append(vals.mean())
        offset = (i - 1.5) * width
        ax.bar(x + offset, means, width, color=err_colors[i],
               label=f"Error {int(err*100)}%", edgecolor="k", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in scales])
    ax.set_xlabel("Prior Scale")
    ax.set_ylabel("Adjacency F1")
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.381, color=COLORS["GES"], linestyle="--", linewidth=1, alpha=0.7, label="GES (no prior)")
    ax.legend(frameon=False, fontsize=8, title="Prior error rate")
    ax.set_title("SoftPriorGES by Scale × Error Rate", fontweight="bold", fontsize=11)

    # ― Panel B: Comparison at default scale=1.0 ―
    ax = axes[1]
    algs = ["PC", "GES", "SoftPriorGES"]
    at_default = df[df["prior_scale"] == 1.0]
    err_rates = sorted(at_default["prior_error_rate"].unique())
    x = np.arange(len(err_rates))
    width = 0.25

    for i, alg in enumerate(algs):
        means = []
        for err in err_rates:
            vals = at_default[(at_default["algorithm"] == alg) & (at_default["prior_error_rate"] == err)]["adjacency_f1"]
            means.append(vals.mean())
        offset = (i - 1) * width
        ax.bar(x + offset, means, width, color=COLORS[alg],
               label=alg, edgecolor="k", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(e*100)}%" for e in err_rates])
    ax.set_xlabel("Prior Error Rate")
    ax.set_ylabel("Adjacency F1")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("At Default Scale (prior_scale=1.0)", fontweight="bold", fontsize=11)

    fig.suptitle("Figure 5: Prior Quality × Scale Trade-off (linear, SNR=2)",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_prior_quality.png")
    print("  -> figures/fig5_prior_quality.png")
    plt.close(fig)


# =====================================================================
# Fig 6: Noise × Mechanism — 5-node, 4 mechanisms
# =====================================================================

def fig6_noise_mechanism():
    df = load("noise_sweep_results.csv")
    df = df[df["success"]]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    mechanisms = ["linear", "tanh", "quadratic", "cubic"]

    for idx, mech in enumerate(mechanisms):
        ax = axes[idx // 2, idx % 2]
        sub = df[df["mechanism"] == mech]
        snr_order = sorted(sub["snr"].unique(), key=snr_sort_key)

        x = np.arange(len(snr_order))
        bar_width = 0.22

        for i, alg in enumerate(["PC", "GES", "SoftPriorGES"]):
            if alg not in sub["algorithm"].values:
                continue
            means = []
            for s in snr_order:
                vals = sub[(sub["algorithm"] == alg) & (sub["snr"] == s)]["adjacency_f1"]
                means.append(vals.mean())
            offset = (i - 1) * bar_width
            ax.bar(x + offset, means, bar_width, color=COLORS[alg],
                   label=alg if idx == 0 else "", edgecolor="k", linewidth=0.5)

        ax.set_title(mech, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["∞" if s == "clean" else str(s) for s in snr_order])
        ax.set_ylim(0, 1.15)
        if idx >= 2:
            ax.set_xlabel("SNR")
        if idx % 2 == 0:
            ax.set_ylabel("Adjacency F1")

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[a]) for a in ["PC", "GES", "SoftPriorGES"]]
    fig.legend(handles, ["PC", "GES", "SoftPriorGES"], loc="lower center",
               ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Figure 6: Noise × Mechanism (5-node DAGs)", fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    fig.savefig(OUT / "fig6_noise_mechanism.png")
    print("  -> figures/fig6_noise_mechanism.png")
    plt.close(fig)


# =====================================================================
# Fig 7: Scale Comparison — Adj F1 vs n_nodes
# =====================================================================

def fig7_scale_comparison():
    df = load("scale_sweep_results.csv")
    df = df[df["success"] & (df["snr"] == "2.0")]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    for idx, mech in enumerate(["linear", "tanh"]):
        ax = axes[idx]
        sub = df[df["mechanism"] == mech]

        for alg in ALG_ORDER:
            if alg not in sub["algorithm"].values:
                continue
            grp = sub[sub["algorithm"] == alg].groupby("n_nodes")["adjacency_f1"]
            ns = sorted(grp.groups.keys())
            means = [grp.mean()[n] for n in ns]
            stds = [grp.std()[n] for n in ns]
            ax.errorbar(
                ns, means, yerr=stds,
                color=COLORS[alg], marker=ALG_MARKERS[alg],
                label=alg, capsize=3, linewidth=1.5, markersize=6,
            )

        ax.set_title(f"Mechanism: {mech}")
        ax.set_xlabel("Number of Nodes")
        if idx == 0:
            ax.set_ylabel("Adjacency F1")
        ax.set_ylim(0, 1.1)
        ax.set_xticks([10, 15, 20])
        ax.legend(frameon=False)

    fig.suptitle("Figure 7: Scaling to Larger Graphs (SNR=2)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_scale_comparison.png")
    print("  -> figures/fig7_scale_comparison.png")
    plt.close(fig)


# =====================================================================
# Fig 8: Soft-Prior Improvement Heatmap
# =====================================================================

def fig8_improvement_heatmap():
    df_fine = load("noise_fine_sweep_results.csv")
    df_fine = df_fine[df_fine["success"]]
    df_scale = load("scale_sweep_results.csv")
    df_scale = df_scale[df_scale["success"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Panel A: Fine noise sweep improvement (10-node)
    ax = axes[0]
    sub = df_fine
    piv_spg = sub[sub["algorithm"] == "SoftPriorGES"].pivot_table(
        index="mechanism", columns="snr", values="adjacency_f1", aggfunc="mean"
    )
    piv_ges = sub[sub["algorithm"] == "GES"].pivot_table(
        index="mechanism", columns="snr", values="adjacency_f1", aggfunc="mean"
    )
    delta = (piv_spg - piv_ges).round(3)
    # Sort cols
    delta = delta[sorted(delta.columns, key=snr_sort_key)]

    im = ax.imshow(delta.values, cmap="RdYlGn", vmin=-0.3, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(delta.columns)))
    ax.set_xticklabels(["∞" if c == "clean" else str(c) for c in delta.columns])
    ax.set_yticks(range(len(delta.index)))
    ax.set_yticklabels(delta.index)
    ax.set_xlabel("SNR")
    ax.set_title("Δ adjF1: SoftPriorGES − GES")

    for i in range(len(delta.index)):
        for j in range(len(delta.columns)):
            val = delta.iloc[i, j]
            text_color = "white" if abs(val) > 0.4 and val > 0 else "black"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                    fontsize=8, color=text_color, fontweight="bold")

    # Panel B: Scale sweep improvement (SNR=2)
    ax = axes[1]
    sub = df_scale[df_scale["snr"] == "2.0"]
    piv_spg = sub[sub["algorithm"] == "SoftPriorGES"].pivot_table(
        index="mechanism", columns="n_nodes", values="adjacency_f1", aggfunc="mean"
    )
    piv_ges = sub[sub["algorithm"] == "GES"].pivot_table(
        index="mechanism", columns="n_nodes", values="adjacency_f1", aggfunc="mean"
    )
    delta2 = (piv_spg - piv_ges).round(3)

    im2 = ax.imshow(delta2.values, cmap="RdYlGn", vmin=-0.3, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(delta2.columns)))
    ax.set_xticklabels([str(int(c)) for c in delta2.columns])
    ax.set_yticks(range(len(delta2.index)))
    ax.set_yticklabels(delta2.index)
    ax.set_xlabel("Number of Nodes")
    ax.set_title("Δ adjF1: SoftPriorGES − GES (SNR=2)")

    for i in range(len(delta2.index)):
        for j in range(len(delta2.columns)):
            val = delta2.iloc[i, j]
            text_color = "white" if abs(val) > 0.4 and val > 0 else "black"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                    fontsize=8, color=text_color, fontweight="bold")

    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    fig.suptitle("Figure 8: Soft-Prior Improvement Over GES Baseline", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig8_improvement_heatmap.png")
    print("  -> figures/fig8_improvement_heatmap.png")
    plt.close(fig)


# =====================================================================
# Fig 9: Orientation F1 comparison (tanh, where SoftPriorNOTEARS shines)
# =====================================================================

def fig9_orientation_comparison():
    """Showcases orientation F1 — particularly where SoftPriorNOTEARS excels on tanh."""
    df = load("noise_fine_sweep_results.csv")
    df = df[df["success"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    for idx, mech in enumerate(["linear", "tanh"]):
        ax = axes[idx]
        sub = df[df["mechanism"] == mech]
        snr_order = sorted(sub["snr"].unique(), key=snr_sort_key)

        for alg in ALG_ORDER:
            if alg not in sub["algorithm"].values:
                continue
            means, stds = [], []
            for s in snr_order:
                vals = sub[(sub["algorithm"] == alg) & (sub["snr"] == s)]["orientation_f1"]
                means.append(vals.mean())
                stds.append(vals.std())
            x_pos = range(len(snr_order))
            ax.errorbar(
                x_pos, means, yerr=stds,
                color=COLORS[alg], marker=ALG_MARKERS[alg],
                label=alg, capsize=3, linewidth=1.5, markersize=6,
            )

        ax.set_title(f"Mechanism: {mech}")
        ax.set_xticks(range(len(snr_order)))
        ax.set_xticklabels(["∞" if s == "clean" else str(s) for s in snr_order])
        ax.set_xlabel("SNR")
        if idx == 0:
            ax.set_ylabel("Orientation F1")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Figure 9: Orientation F1 vs. Noise Level", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig9_orientation_comparison.png")
    print("  -> figures/fig9_orientation_comparison.png")
    plt.close(fig)


# =====================================================================
# Fig 10: Adjacency Precision vs Recall scatter
# =====================================================================

def fig10_precision_recall():
    """Scatter plot: precision vs recall for each algorithm, showing the trade-off."""
    df = load("noise_fine_sweep_results.csv")
    df = df[df["success"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    for idx, mech in enumerate(["linear", "tanh"]):
        ax = axes[idx]
        sub = df[df["mechanism"] == mech]

        for alg in ALG_ORDER:
            vals = sub[sub["algorithm"] == alg]
            ax.scatter(
                vals["adjacency_recall"], vals["adjacency_precision"],
                c=COLORS[alg], marker=ALG_MARKERS[alg],
                label=alg, alpha=0.4, s=15, edgecolors="none",
            )
            # Plot centroid
            mean_recall = vals["adjacency_recall"].mean()
            mean_precision = vals["adjacency_precision"].mean()
            ax.scatter(
                mean_recall, mean_precision,
                c=COLORS[alg], marker=ALG_MARKERS[alg],
                s=80, edgecolors="k", linewidths=1, zorder=5,
            )

        ax.set_title(f"Mechanism: {mech}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.2, linewidth=0.5)
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Figure 10: Precision–Recall Trade-off (all SNR levels)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig10_precision_recall.png")
    print("  -> figures/fig10_precision_recall.png")
    plt.close(fig)


# =====================================================================
# Main
# =====================================================================

def main():
    print("Generating thesis figures...\n")
    fig1_f1_vs_snr()
    fig2_algorithm_comparison()
    fig3_threshold_sweep()
    fig4_sample_size()
    fig5_prior_quality()
    fig6_noise_mechanism()
    fig7_scale_comparison()
    fig8_improvement_heatmap()
    fig9_orientation_comparison()
    fig10_precision_recall()
    print(f"\nAll figures saved to {OUT}/")


if __name__ == "__main__":
    main()
