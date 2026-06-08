"""Analyze noise impact sweep and print thesis-ready table."""
import pandas as pd
import numpy as np

df = pd.read_csv("data/noise_impact_results.csv")
success = df[df["success"]]

ALGORITHMS = ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"]

clean = success[success["snr"].isna()].groupby("algorithm").agg(
    clean_adj_f1=("adjacency_f1", "mean"),
    clean_ori_f1=("orientation_f1", "mean"),
    clean_adj_std=("adjacency_f1", "std"),
).reset_index()

rows = []
for snr in [2.0, 1.0, 0.5]:
    noisy = success[success["snr"] == snr].groupby("algorithm").agg(
        adj_f1=("adjacency_f1", "mean"),
        ori_f1=("orientation_f1", "mean"),
        adj_std=("adjacency_f1", "std"),
    ).reset_index()
    noisy = noisy.merge(clean, on="algorithm")
    noisy["delta"] = noisy["adj_f1"] - noisy["clean_adj_f1"]
    noisy["snr"] = snr
    rows.append(noisy)

summary = pd.concat(rows, ignore_index=True)

print("=" * 90)
print("  Noise Impact - Adjacency F1")
print("  n_nodes=10, edge_prob=0.3, n_samples=300, n_seeds=10")
print("=" * 90)
print()
print(f"{'Algorithm':<20} {'SNR':<6} {'Adj F1':<8} {'Clean':<8} {'Delta':<8} {'Ori F1':<8} {'Adj STD':<8}")
print("-" * 66)
for algo in ALGORITHMS:
    algo_rows = summary[summary["algorithm"] == algo]
    cv = clean[clean["algorithm"] == algo]
    cval = cv["clean_adj_f1"].values[0]
    coval = cv["clean_ori_f1"].values[0]
    first = True
    for _, r in algo_rows.iterrows():
        label = algo if first else ""
        sign = "" if r["delta"] >= 0 else ""
        print(f"{label:<20} {r['snr']:<6.1f} {r['adj_f1']:<8.3f} {cval:<8.3f} {sign}{r['delta']:<8.3f} {r['ori_f1']:<8.3f} {r['adj_std']:<8.3f}")
        first = False

print()
print("=" * 50)
print("  Delta Summary")
print("=" * 50)
print(f"{'Algorithm':<20} {'SNR=2':<10} {'SNR=1':<10} {'SNR=0.5':<10}")
print("-" * 50)
for algo in ALGORITHMS:
    ar = summary[summary["algorithm"] == algo]
    ds = []
    for snr in [2.0, 1.0, 0.5]:
        r = ar[ar["snr"] == snr].iloc[0]
        ds.append(f"{r['delta']:+.3f}")
    print(f"{algo:<20} {ds[0]:<10} {ds[1]:<10} {ds[2]:<10}")

print()
print("=" * 50)
print("  Orientation F1")
print("=" * 50)
print(f"{'Algorithm':<20} {'Clean':<8} {'SNR=2':<8} {'SNR=1':<8} {'SNR=0.5':<8}")
print("-" * 52)
for algo in ALGORITHMS:
    ar = summary[summary["algorithm"] == algo]
    cv = clean[clean["algorithm"] == algo]
    cval = cv["clean_ori_f1"].values[0]
    vals = [f"{cval:.3f}"]
    for snr in [2.0, 1.0, 0.5]:
        r = ar[ar["snr"] == snr].iloc[0]
        vals.append(f"{r['ori_f1']:.3f}")
    print(f"{algo:<20} {'  '.join(vals)}")

# Latex table
print()
print("=" * 90)
print("  LaTeX Table")
print("=" * 90)
print(r"\begin{table}[t]")
print(r"\centering")
print(r"\caption{Noise Sensitivity — Adjacency F1 (mean $\pm$ std across 10 seeds)}")
print(r"\label{tab:noise_sensitivity}")
print(r"\begin{tabular}{lccccc}")
print(r"\toprule")
print(r"Algorithm & Clean & SNR=2 & $\Delta$ & SNR=1 & $\Delta$ & SNR=0.5 & $\Delta$ \\")
print(r"\midrule")
for algo in ALGORITHMS:
    ar = summary[summary["algorithm"] == algo]
    cv = clean[clean["algorithm"] == algo]
    cval = cv["clean_adj_f1"].values[0]
    cstd = cv["clean_adj_std"].values[0]
    cells = [f"{algo}"]
    cells.append(f"${cval:.3f}\pm{cstd:.3f}$")
    for snr in [2.0, 1.0, 0.5]:
        r = ar[ar["snr"] == snr].iloc[0]
        cells.append(f"${r['adj_f1']:.3f}\pm{r['adj_std']:.3f}$")
        cells.append(f"${r['delta']:+.3f}$")
    print(" & ".join(cells) + r" \\")
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")
