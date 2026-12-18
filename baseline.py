"""Baseline: how well do EVEE and existing tools separate pathogenic from benign in the HD gene set?"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{HERE}/data/core_shard*.parquet"))],
               ignore_index=True)

POS, NEG = {"pathogenic", "likely_pathogenic"}, {"benign", "likely_benign"}
lab = df[df.label.isin(POS | NEG)].copy()
lab["y"] = lab.label.isin(POS).astype(int)
lab.to_parquet(f"{HERE}/data/labeled_core.parquet")

# Tool scores: higher = more damaging, except SIFT (lower = damaging)
TOOLS = {"EVEE (Evo 2)": "pathogenicity", "AlphaMissense": "gt_alphamissense_c",
         "CADD": "gt_cadd_c", "REVEL": "gt_revel_c", "PolyPhen-2": "gt_polyphen_c",
         "SIFT": "gt_sift_c", "SpliceAI": "gt_spliceai_max_c"}


def auc(d, col):
    d = d[d[col].notna()]
    if d.y.nunique() < 2 or len(d) < 10:
        return np.nan, len(d)
    s = -d[col] if col == "gt_sift_c" else d[col]
    return roc_auc_score(d.y, s), len(d)


print("Labeled variants:", len(lab), "| pathogenic:", lab.y.sum(), "| benign:", (1 - lab.y).sum())
print(lab.groupby("gene_name").y.agg(["sum", "count"]).rename(columns={"sum": "path", "count": "n"}))

rows = []
for scope, d in [("All variants", lab), ("Missense only", lab[lab.consequence_display == "Missense"])]:
    for name, col in TOOLS.items():
        a, n = auc(d, col)
        rows.append({"scope": scope, "tool": name, "AUROC": a, "n_scored": n})
bench = pd.DataFrame(rows)
print(bench.pivot(index="tool", columns="scope", values="AUROC").round(3))

# Fair head-to-head: missense variants scored by ALL tools
miss = lab[(lab.consequence_display == "Missense")].dropna(
    subset=[c for c in TOOLS.values() if c != "gt_spliceai_max_c"])
print("\nHead-to-head missense set (all tools scored):", len(miss), "pathogenic:", miss.y.sum())
for name, col in TOOLS.items():
    if col != "gt_spliceai_max_c":
        print(f"  {name:15s} {auc(miss, col)[0]:.3f}")

print("\nEVEE AUROC by gene:")
for g, d in lab.groupby("gene_name"):
    a, n = auc(d, "pathogenicity")
    print(f"  {g:5s} n={n:5d} path={d.y.sum():4d} AUROC={a:.3f}" if a == a else f"  {g:5s} n={n} (too few)")

print("\nEVEE AUROC by consequence (n>=30, both classes):")
for c, d in lab.groupby("consequence_display"):
    a, n = auc(d, "pathogenicity")
    if a == a and n >= 30:
        print(f"  {c:18s} n={n:5d} path={d.y.sum():4d} AUROC={a:.3f}")

print("\nHTT pathogenic/likely pathogenic variants with EVEE scores:")
h = df[(df.gene_name == "HTT") & df.label.isin(POS)]
print(h[["hgvsc_short", "hgvsp_short", "consequence_display", "disease", "pathogenicity"]].to_string())
print("HTT benign median EVEE score:",
      round(df[(df.gene_name == "HTT") & df.label.isin(NEG)].pathogenicity.median(), 3))
bench.to_csv(f"{HERE}/results_baseline.csv", index=False)
