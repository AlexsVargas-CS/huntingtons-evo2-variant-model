"""Figures for the HD variant project (static PNGs for slides and the report).

Fig 1  HTT: EVEE is confident on ordinary damaging variants but unsure inside the CAG tract.
Fig 2  Benchmark on held-out missense variants, pooled leave-one-gene-out (FAN1, MLH1, MSH3, PMS2),
       AUROC with 95% bootstrap CI, computed on the variants every method scored.
Usage: python figures.py full
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
SETS = sys.argv[1:] or ["core"]

INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------------- Fig 1: HTT ----------------
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{HERE}/data/core_shard*.parquet"))],
               ignore_index=True)
htt = df[df.gene_name == "HTT"].copy()
POS, NEG = {"pathogenic", "likely_pathogenic"}, {"benign", "likely_benign"}
TRACT = {"c.93del", "c.101del", "c.93_96del", "c.54_110dup"}  # inside / spanning the CAG tract
htt["grp"] = np.where(htt.label.isin(NEG), "Benign / likely benign",
                      np.where(htt.hgvsc_short.isin(TRACT) & htt.label.isin(POS),
                               "P/LP, inside CAG tract",
                               np.where(htt.label.isin(POS), "P/LP, elsewhere in HTT", None)))
htt = htt[htt.grp.notna()]
order = ["Benign / likely benign", "P/LP, elsewhere in HTT", "P/LP, inside CAG tract"]
colors = {order[0]: GREY, order[1]: BLUE, order[2]: ORANGE}
rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(8.6, 3.6))
for i, g in enumerate(order):
    d = htt[htt.grp == g]
    y = i + rng.uniform(-0.18, 0.18, len(d))
    ax.scatter(d.pathogenicity, y, s=26 if i else 14, color=colors[g], alpha=0.85 if i else 0.45,
               edgecolor="white", linewidth=0.6, zorder=3)
    med = d.pathogenicity.median()
    ax.plot([med, med], [i - 0.3, i + 0.3], color=INK, lw=1.5, zorder=4)
    ax.text(1.02, i, f"n={len(d)}\nmedian {med:.2f}", va="center", fontsize=8.5, color=INK2,
            transform=ax.get_yaxis_transform())
ax.annotate("19-glutamine duplication\n(c.54_110dup) scores 0.55", xy=(0.5513, 2), xytext=(0.18, 2.42),
            fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_yticks(range(3), order)
ax.set_ylim(-0.6, 2.75)
ax.set_xlim(-0.02, 1.0)
ax.set_xlabel("EVEE pathogenicity score (0 = benign, 1 = pathogenic)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_title("EVEE is confident on ordinary HTT variants\nbut unsure inside the CAG repeat tract",
             loc="left", fontsize=11.5, color=INK, pad=10)
fig.text(0.01, 0.01, "Source: EVEE dataset (Pearce et al. 2026, Zenodo 19701997); ClinVar labels in EVEE snapshot. "
         "P/LP = pathogenic or likely pathogenic. Black tick = median.", fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 0.93, 1))
fig.savefig(f"{OUT}/fig1_htt_cag_tract.png", dpi=200)
print("saved fig1")

# ---------------- Fig 2: benchmark (pooled leave-one-gene-out, missense) ----------------
fs = SETS[-1]
logo = pd.read_parquet(f"{OUT}/logo_predictions_{fs}.parquet")
logo = logo[(logo.scope == "missense") & ~logo.method.str.contains("logistic")].dropna(subset=["s"])
rename = {"Our model (LightGBM)": "Our model *", "Our model (LightGBM) w/o EVEE score": "Our model, Evo 2 probes only",
          "EVEE score": "EVEE score *"}
logo["label"] = logo.method.replace(rename)
logo["ours"] = logo.method.str.startswith("Our model")
cnt = logo.groupby("variant_id").label.nunique()
common = set(cnt[cnt == logo.label.nunique()].index)
logo = logo[logo.variant_id.isin(common)]
var = logo.drop_duplicates("variant_id").set_index("variant_id")
n_var, n_path = len(var), int(var.y.sum())
per_gene = var.groupby("test").size().rename(lambda t: t.replace("LOGO ", "")).to_dict()

stats = []
order_ids = sorted(common)
for lbl, d in logo.groupby("label"):
    d = d.set_index("variant_id").loc[order_ids]
    y, s = d.y.values, d.s.values
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    stats.append(dict(label=lbl, auc=roc_auc_score(y, s), lo=lo, hi=hi, ours=bool(d.ours.iloc[0])))
st = pd.DataFrame(stats).sort_values("auc")
st.to_csv(f"{OUT}/fig2_benchmark_pooled_missense.csv", index=False)

fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(st) + 1.9))
for i, r in enumerate(st.itertuples()):
    c = BLUE if r.ours else INK2
    ax.plot([r.lo, r.hi], [i, i], color=c, lw=2, solid_capstyle="round", alpha=0.55)
    ax.scatter(r.auc, i, s=64, color=c, zorder=3, edgecolor="white", linewidth=1)
    ax.text(r.hi + 0.002, i, f"{r.auc:.3f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(st)), st.label)
for t, r in zip(ax.get_yticklabels(), st.itertuples()):
    t.set_color(BLUE if r.ours else INK)
ax.set_xlabel("AUROC on held-out missense variants (1.0 = perfect, 0.5 = coin flip)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_xlim(np.floor((st.lo.min() - 0.005) * 100) / 100, 1.006)
ax.set_title("Using only Evo 2 features, our model scores above REVEL, CADD, PolyPhen-2\n"
             "and SIFT on genes it never trained on (confidence intervals overlap)",
             loc="left", fontsize=11, color=INK, pad=10)
genes = ", ".join(f"{g} {n}" for g, n in per_gene.items())
fig.text(0.01, 0.01, f"Leave-one-gene-out: each gene held out in turn, models trained on the other 6.\nPooled n = {n_var} "
         f"missense variants scored by every method ({n_path} pathogenic; {genes}). Bars = 95% bootstrap CI.\n"
         "Blue = our models (LightGBM, 365 features); grey = existing tools.\n* May have seen these ClinVar labels in "
         "EVEE's own training (EVEE does not say whether its released scores are held out); "
         "'Evo 2 probes only' leaves out EVEE's score.", fontsize=7.3, color=INK2)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(f"{OUT}/fig2_benchmark_pooled_missense.png", dpi=200)
print("saved fig2", n_var, n_path, per_gene)
print(st.round(3).to_string(index=False))
