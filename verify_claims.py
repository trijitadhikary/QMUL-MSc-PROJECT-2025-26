"""Verify numerical claims in thesis against CSV data files."""
from pathlib import Path

import pandas as pd
import numpy as np

# Resolve data/ relative to this file so the script runs from any location.
_DATA = Path(__file__).resolve().parent / "data"

TOL_F1 = 0.005

def check(label, claimed, computed):
    if computed is None:
        print(f"CLAIM: {label} = {claimed}")
        print(f"DATA:  {label} = ERROR - could not compute")
        print(f"MATCH: no (computation error)")
        print()
        return
    diff = abs(claimed - computed)
    match = diff <= TOL_F1
    print(f"CLAIM: {label} = {claimed}")
    print(f"DATA:  {label} = {computed:.3f}")
    print(f"MATCH: {'yes' if match else 'no'} (diff={diff:.4f})")
    print()

def check_pct(label, claimed_pct, computed_pct):
    if computed_pct is None:
        print(f"CLAIM: {label} = {claimed_pct}%")
        print(f"DATA:  {label} = ERROR")
        print(f"MATCH: no")
        print()
        return
    diff = abs(claimed_pct - computed_pct)
    match = diff <= 1.0
    print(f"CLAIM: {label} = {claimed_pct}%")
    print(f"DATA:  {label} = {computed_pct:.1f}%")
    print(f"MATCH: {'yes' if match else 'no'} (diff={diff:.1f}pp)")
    print()

def pct_drop(v1, v2):
    return (v2 - v1) / v1 * 100

# ============================================================
# SECTION 1: Threshold Sweep (Section 4.4)
# ============================================================
print("=" * 70)
print("SECTION 4.4: NOTEARS Threshold Optimisation")
print("=" * 70)

df_th = pd.read_csv(_DATA / 'threshold_sweep_results.csv')

# Average all F1 metrics across 10 seeds (dag_seed=0..9) for each config
grp_th = df_th.groupby(['mechanism', 'algorithm', 'notears_w_threshold']).agg(
    adj_f1=('adjacency_f1', 'mean'),
    ori_f1=('orientation_f1', 'mean'),
    n=('adjacency_f1', 'count')
).reset_index()

def lookup_th(mech, alg, wth, metric='adj_f1'):
    row = grp_th[(grp_th['mechanism']==mech) & (grp_th['algorithm']==alg) & (grp_th['notears_w_threshold']==wth)]
    if len(row) == 0:
        return None
    return row[metric].values[0]

# --- Table: w_threshold=0.0 ---
check("NOTEARS linear adjF1 @ w_th=0.0", 0.533, lookup_th('linear', 'NOTEARS', 0.0))
check("SP-NOTEARS linear adjF1 @ w_th=0.0", 0.535, lookup_th('linear', 'SoftPriorNOTEARS', 0.0))
check("NOTEARS tanh adjF1 @ w_th=0.0", 0.564, lookup_th('tanh', 'NOTEARS', 0.0))
check("SP-NOTEARS tanh adjF1 @ w_th=0.0", 0.575, lookup_th('tanh', 'SoftPriorNOTEARS', 0.0))

# --- Table: w_threshold=0.1 ---
check("NOTEARS linear adjF1 @ w_th=0.1", 0.331, lookup_th('linear', 'NOTEARS', 0.1))
check("SP-NOTEARS linear adjF1 @ w_th=0.1", 0.330, lookup_th('linear', 'SoftPriorNOTEARS', 0.1))
check("NOTEARS tanh adjF1 @ w_th=0.1", 0.320, lookup_th('tanh', 'NOTEARS', 0.1))
check("SP-NOTEARS tanh adjF1 @ w_th=0.1", 0.827, lookup_th('tanh', 'SoftPriorNOTEARS', 0.1))

# --- Table: w_threshold=0.3 ---
check("NOTEARS linear adjF1 @ w_th=0.3", 0.155, lookup_th('linear', 'NOTEARS', 0.3))
check("SP-NOTEARS linear adjF1 @ w_th=0.3", 0.143, lookup_th('linear', 'SoftPriorNOTEARS', 0.3))
check("NOTEARS tanh adjF1 @ w_th=0.3", 0.000, lookup_th('tanh', 'NOTEARS', 0.3))
check("SP-NOTEARS tanh adjF1 @ w_th=0.3", 0.758, lookup_th('tanh', 'SoftPriorNOTEARS', 0.3))

# "Default threshold of 0.3 transforms NOTEARS from producing near-empty graphs (adjF1 ≈ 0.06)"
# Check NOTEARS at w_th=0.3 (default) — adjF1 values
print(f"  [CTX] NOTEARS adjF1 @ w_th=0.3: linear={lookup_th('linear', 'NOTEARS', 0.3):.3f}, tanh={lookup_th('tanh', 'NOTEARS', 0.3):.3f}")
print(f"  [CTX] NOTEARS adjF1 @ w_th=0.0 (usable baseline claim ≈0.53): linear={lookup_th('linear', 'NOTEARS', 0.0):.3f}")
print()

# "SoftPriorNOTEARS with w_threshold=0.1 achieves oriF1 of 0.721 on tanh"
check("SP-NOTEARS tanh oriF1 @ w_th=0.1", 0.721, lookup_th('tanh', 'SoftPriorNOTEARS', 0.1, 'ori_f1'))

# ============================================================
# SECTION 2: Graph Size (Section 4.5.1)
# ============================================================
print("=" * 70)
print("SECTION 4.5.1: Graph Size (Scale Sweep)")
print("=" * 70)

df_sc = pd.read_csv(_DATA / 'scale_sweep_results.csv')

# All F1 table values use SNR=2.0
grp_sc = df_sc[df_sc['snr'] == 2.0].groupby(['mechanism', 'algorithm', 'n_nodes']).agg(
    adj_f1=('adjacency_f1', 'mean'),
    n=('adjacency_f1', 'count')
).reset_index()

def lookup_sc(mech, alg, n_nodes):
    row = grp_sc[(grp_sc['mechanism']==mech) & (grp_sc['algorithm']==alg) & (grp_sc['n_nodes']==n_nodes)]
    if len(row) == 0:
        return None
    return row['adj_f1'].values[0]

# GES: n=10=0.563, n=15=0.553, n=20=0.446, Drop -21%
check("GES linear adjF1 @ n=10", 0.563, lookup_sc('linear', 'GES', 10))
check("GES linear adjF1 @ n=15", 0.553, lookup_sc('linear', 'GES', 15))
check("GES linear adjF1 @ n=20", 0.446, lookup_sc('linear', 'GES', 20))

# SoftPriorGES: n=10=0.643, n=15=0.565, n=20=0.475, Drop -26%
check("SoftPriorGES linear adjF1 @ n=10", 0.643, lookup_sc('linear', 'SoftPriorGES', 10))
check("SoftPriorGES linear adjF1 @ n=15", 0.565, lookup_sc('linear', 'SoftPriorGES', 15))
check("SoftPriorGES linear adjF1 @ n=20", 0.475, lookup_sc('linear', 'SoftPriorGES', 20))

# PC: n=10=0.369, n=15=0.428, n=20=0.348, Drop -6%
check("PC linear adjF1 @ n=10", 0.369, lookup_sc('linear', 'PC', 10))
check("PC linear adjF1 @ n=15", 0.428, lookup_sc('linear', 'PC', 15))
check("PC linear adjF1 @ n=20", 0.348, lookup_sc('linear', 'PC', 20))

# SoftPriorNOTEARS(tanh): n=10=0.758, n=15=0.710, n=20=0.664, Drop -12%
check("SP-NOTEARS(tanh) adjF1 @ n=10", 0.758, lookup_sc('tanh', 'SoftPriorNOTEARS', 10))
check("SP-NOTEARS(tanh) adjF1 @ n=15", 0.710, lookup_sc('tanh', 'SoftPriorNOTEARS', 15))
check("SP-NOTEARS(tanh) adjF1 @ n=20", 0.664, lookup_sc('tanh', 'SoftPriorNOTEARS', 20))

# Percentage drops (all from SNR=2.0 data)
ges_10 = lookup_sc('linear', 'GES', 10)
ges_20 = lookup_sc('linear', 'GES', 20)
if ges_10 and ges_20:
    check_pct("GES linear drop n=10->20", -21, pct_drop(ges_10, ges_20))

spg_10 = lookup_sc('linear', 'SoftPriorGES', 10)
spg_20 = lookup_sc('linear', 'SoftPriorGES', 20)
if spg_10 and spg_20:
    check_pct("SoftPriorGES linear drop n=10->20", -26, pct_drop(spg_10, spg_20))

pc_10 = lookup_sc('linear', 'PC', 10)
pc_20 = lookup_sc('linear', 'PC', 20)
if pc_10 and pc_20:
    check_pct("PC linear drop n=10->20", -6, pct_drop(pc_10, pc_20))

spnt_10 = lookup_sc('tanh', 'SoftPriorNOTEARS', 10)
spnt_20 = lookup_sc('tanh', 'SoftPriorNOTEARS', 20)
if spnt_10 and spnt_20:
    check_pct("SP-NOTEARS(tanh) drop n=10->20", -12, pct_drop(spnt_10, spnt_20))

# "SoftPriorNOTEARS is close behind (0.758 at n=10 vs. SoftPriorGES at 0.830)" on tanh
check("SoftPriorGES(tanh) adjF1 @ n=10 (claim ~0.830)", 0.830, lookup_sc('tanh', 'SoftPriorGES', 10))

# "The percentage drop from 10 to 20 nodes for SoftPriorGES (26% on linear, 10% on tanh)"
# 26% on linear: verified above from SNR=2.0
# 10% on tanh: check SNR=2.0
spg_t10 = lookup_sc('tanh', 'SoftPriorGES', 10)
spg_t20 = lookup_sc('tanh', 'SoftPriorGES', 20)
if spg_t10 and spg_t20:
    check_pct("SoftPriorGES tanh drop n=10->20", -10, pct_drop(spg_t10, spg_t20))

# Additional: print all tanh SoftPriorGES values per SNR for diagnostics
print("  [CTX] SoftPriorGES tanh by SNR level:")
for snr_lbl, snr_val in [('None', None), ('1.0', 1.0), ('2.0', 2.0)]:
    if snr_val is None:
        mask = (df_sc['mechanism']=='tanh') & (df_sc['algorithm']=='SoftPriorGES') & (df_sc['snr'].isna())
    else:
        mask = (df_sc['mechanism']=='tanh') & (df_sc['algorithm']=='SoftPriorGES') & (df_sc['snr']==snr_val)
    for n in [10, 15, 20]:
        sub = df_sc[mask & (df_sc['n_nodes']==n)]
        if len(sub) > 0:
            print(f"    n={n} snr={snr_lbl}: mean={sub['adjacency_f1'].mean():.4f}")
print()

# ============================================================
# SECTION 3: Sample Size (Section 4.5.2)
# ============================================================
print("=" * 70)
print("SECTION 4.5.2: Sample Size (Sample Sweep)")
print("=" * 70)

df_sa = pd.read_csv(_DATA / 'sample_sweep_results.csv')

# Average across 10 seeds for each (algorithm, n_samples)
grp_sa = df_sa.groupby(['algorithm', 'n_samples']).agg(
    adj_f1=('adjacency_f1', 'mean'),
    n=('adjacency_f1', 'count')
).reset_index()

def lookup_sa(alg, n_samples):
    row = grp_sa[(grp_sa['algorithm']==alg) & (grp_sa['n_samples']==n_samples)]
    if len(row) == 0:
        return None
    return row['adj_f1'].values[0]

# "SoftPriorGES is the best method across all sample sizes, with adjF1 from 0.618 (n=100) to 0.661 (n=1,000)"
check("SoftPriorGES adjF1 @ n=100", 0.618, lookup_sa('SoftPriorGES', 100))
check("SoftPriorGES adjF1 @ n=1000", 0.661, lookup_sa('SoftPriorGES', 1000))

# "GES improves steadily with more data (0.495 → 0.593)"
check("GES adjF1 @ n=100", 0.495, lookup_sa('GES', 100))
check("GES adjF1 @ n=1000", 0.593, lookup_sa('GES', 1000))

# "PC benefits most from additional samples: adjF1 rises from 0.245 (n=100) to 0.585 (n=5,000), eventually overtaking GES"
check("PC adjF1 @ n=100", 0.245, lookup_sa('PC', 100))
check("PC adjF1 @ n=5000", 0.585, lookup_sa('PC', 5000))

# Additional context
print("  [CTX] All adjF1 values across sample sizes:")
for alg in ['SoftPriorGES', 'GES', 'PC', 'NOTEARS', 'SoftPriorNOTEARS']:
    vals = []
    for ns in [100, 300, 1000, 5000]:
        v = lookup_sa(alg, ns)
        vals.append(f"{v:.4f}" if v else "N/A")
    print(f"    {alg:20s}: " + "  ".join(vals))

pc_5k = lookup_sa('PC', 5000)
ges_5k = lookup_sa('GES', 5000)
print(f"  [CTX] PC overtakes GES at n=5000? PC={pc_5k:.4f} vs GES={ges_5k:.4f} -> {'YES' if pc_5k > ges_5k else 'NO'}")
print()

print("=" * 70)
print("VERIFICATION COMPLETE")
print("=" * 70)
