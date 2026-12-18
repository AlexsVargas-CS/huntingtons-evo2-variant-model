"""FAN1 check against lab-tested variants (McAllister 2022, Nat Neurosci, Fig 4).

In:  our EVEE-derived data (data/*.parquet) for the 7 genes.
Out: outputs/fan1_mcallister_check.csv (one row per variant x method) and printed summary.

We train our model WITHOUT any FAN1 variant (other 6 genes, missense only, like the Fig 2
benchmark), then score every FAN1 missense variant. For each lab-tested variant we report its
score and its percentile among all FAN1 missense variants (100 = most damaging-looking).
Expected: the 3 early-onset variants (much lower nuclease activity) rank above K794R (late onset).
"""
import glob
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")

# Lab results from McAllister 2022 (Fig 4c-d). D702E and C1004G are not in ClinVar, so EVEE has no row.
LAB = pd.DataFrame([
    ("p.Arg377Trp", "R377W", "early/more severe", "much reduced"),
    ("p.Arg507His", "R507H", "early/more severe", "much reduced"),
    ("p.Arg982Cys", "R982C", "early/more severe", "much reduced"),
    ("p.Lys794Arg", "K794R", "late/less severe", "reduced, but higher than early-onset variants"),
], columns=["hgvsp_short", "variant", "onset_group", "nuclease_activity"])


def load(prefix):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{HERE}/data/{prefix}_shard*.parquet"))],
                     ignore_index=True)


# ---------- Same 365 features as model.py --full ----------
df = load("core")
CONSEQ = ["Missense", "Frameshift", "Nonsense", "Synonymous", "Intronic", "Non-coding",
          "5' UTR", "3' UTR", "Splice Donor", "Splice Acceptor", "In-frame Deletion",
          "In-frame Insertion", "Initiator Codon"]
for c in CONSEQ:
    df[f"csq_{c}"] = (df.consequence_display == c).astype(float)
EFF = [c for c in df.columns if c.startswith("eff_")]
feats = ["pathogenicity"] + EFF + [f"csq_{c}" for c in CONSEQ] + ["loeuf"]
ref, var = load("ref").set_index("variant_id"), load("var").set_index("variant_id")
keys = [c[4:] for c in var.columns if c.startswith("var_") and "ref_" + c[4:] in ref.columns]
delta = pd.DataFrame({f"d_{k}": var[f"var_{k}"].values - ref.loc[var.index, f"ref_{k}"].values
                      for k in keys}, index=var.index)
df = df.merge(delta, left_on="variant_id", right_index=True, how="left")
feats += list(delta.columns)
feats_noleak = [f for f in feats if f not in ("pathogenicity", "eff_pathogenic")]  # Evo 2 only

POS, NEG = {"pathogenic", "likely_pathogenic"}, {"benign", "likely_benign"}
miss = df[df.consequence_display == "Missense"].copy()
train = miss[miss.label.isin(POS | NEG) & (miss.gene_name != "FAN1")].copy()  # never sees FAN1
train["y"] = train.label.isin(POS).astype(int)
fan1 = miss[miss.gene_name == "FAN1"].copy()  # all FAN1 missense, any label


def lgbm():  # same settings as the main model
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                              class_weight="balanced", verbose=-1, random_state=0)


for name, fs in [("Our model, all inputs", feats), ("Our model, Evo 2 only", feats_noleak)]:
    m = lgbm().fit(train[fs].astype(float), train.y)
    fan1[name] = m.predict_proba(fan1[fs].astype(float))[:, 1]

# Tool scores: higher = more damaging (SIFT flipped)
fan1["SIFT"] = -fan1["gt_sift_c"]
METHODS = {"Our model, Evo 2 only": "Our model, Evo 2 only", "Our model, all inputs": "Our model, all inputs",
           "EVEE": "pathogenicity", "AlphaMissense": "gt_alphamissense_c", "CADD": "gt_cadd_c",
           "REVEL": "gt_revel_c", "PolyPhen-2": "gt_polyphen_c", "SIFT": "SIFT"}

rows = []
lab = LAB.merge(fan1, on="hgvsp_short", how="left")
for mname, col in METHODS.items():
    pool = fan1[col].dropna()
    for _, r in lab.iterrows():
        s = r[col]
        pct = np.nan if pd.isna(s) else 100 * (pool < s).mean()  # share of FAN1 missense scored lower
        rows.append(dict(method=mname, variant=r.variant, onset_group=r.onset_group,
                         clinvar_label=r.label, score=s, percentile=pct, n_fan1_missense=len(pool)))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/fan1_mcallister_check.csv", index=False)

# Reason: the lab says the 3 early-onset variants are more damaged than K794R, so a good
# score should put each of them above K794R (3 pairs).
print(f"FAN1 missense scored: {len(fan1)} | training variants (other genes): {len(train)}")
piv = res.pivot(index="method", columns="variant", values="percentile").round(0)
piv = piv[["R377W", "R507H", "R982C", "K794R"]].reindex(list(METHODS))
piv["pairs right (of 3)"] = [(piv.loc[m, ["R377W", "R507H", "R982C"]] > piv.loc[m, "K794R"]).sum() for m in piv.index]
print("\nPercentile among all FAN1 missense variants (100 = looks most damaging):")
print(piv.to_string())
print("\nRaw scores:")
print(res.pivot(index="method", columns="variant", values="score").round(3).reindex(list(METHODS)).to_string())
print("\nClinVar labels:", dict(zip(lab.variant, lab.label)))

# Context: how the same model does on FAN1's own labeled missense variants
from sklearn.metrics import roc_auc_score
labd = fan1[fan1.label.isin(POS | NEG)]
for mname in ["Our model, Evo 2 only", "Our model, all inputs"]:
    print(f"FAN1 labeled missense AUROC, {mname}: {roc_auc_score(labd.label.isin(POS), labd[mname]):.3f} (n={len(labd)})")
print("Median score of FAN1 benign/likely benign missense:",
      {m: round(float(fan1[fan1.label.isin(NEG)][METHODS[m]].median()), 3) for m in ["Our model, Evo 2 only", "Our model, all inputs"]})
