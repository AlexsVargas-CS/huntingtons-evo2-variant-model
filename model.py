"""HD modifier-gene variant model.

Train a gene-set-specific classifier (pathogenic vs benign) on Evo 2-derived features from the
EVEE dataset, and evaluate it two ways that EVEE's published score was not tuned for:
  1. Leave-one-gene-out (LOGO): train on the other genes, test on the held-out gene.
  2. Prospective: train on all labeled variants in EVEE's ClinVar snapshot, test on variants that
     were VUS/conflicting then and have been classified since (current ClinVar, Nov 30 2026).
Benchmarks: EVEE score, AlphaMissense, CADD, REVEL, PolyPhen-2, SIFT (real tool scores, gt_*).

Usage: python model.py [--features core|full]
  core = EVEE score + 25 Evo 2 effect probes (eff_*) + consequence + gene constraint (LOEUF)
  full = core + ~325 annotation-probe disruption features (var_* minus ref_*)
"""
import argparse
import glob
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--features", default="core", choices=["core", "full"])
args = ap.parse_args()


def load(prefix):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{HERE}/data/{prefix}_shard*.parquet"))],
                     ignore_index=True)


df = load("core")
now = pd.read_parquet(f"{HERE}/data/clinvar_now.parquet")[["variant_id", "now"]]
df = df.merge(now, on="variant_id", how="left")

CONSEQ = ["Missense", "Frameshift", "Nonsense", "Synonymous", "Intronic", "Non-coding",
          "5' UTR", "3' UTR", "Splice Donor", "Splice Acceptor", "In-frame Deletion",
          "In-frame Insertion", "Initiator Codon"]
for c in CONSEQ:
    df[f"csq_{c}"] = (df.consequence_display == c).astype(float)
EFF = [c for c in df.columns if c.startswith("eff_")]
feats = ["pathogenicity"] + EFF + [f"csq_{c}" for c in CONSEQ] + ["loeuf"]

if args.features == "full":
    ref, var = load("ref"), load("var")
    ref = ref.set_index("variant_id")
    var = var.set_index("variant_id")
    keys = [c[4:] for c in var.columns if c.startswith("var_") and "ref_" + c[4:] in ref.columns]
    delta = pd.DataFrame({f"d_{k}": var[f"var_{k}"].values - ref.loc[var.index, f"ref_{k}"].values
                          for k in keys}, index=var.index)
    df = df.merge(delta, left_on="variant_id", right_index=True, how="left")
    feats += list(delta.columns)
print(f"feature set '{args.features}': {len(feats)} features")

POS, NEG = {"pathogenic", "likely_pathogenic"}, {"benign", "likely_benign"}
train = df[df.label.isin(POS | NEG)].copy()
train["y"] = train.label.isin(POS).astype(int)
prosp = df[df.label.isin(["vus", "conflicting"]) & df.now.isin(["P", "B"])].copy()
prosp["y"] = (prosp.now == "P").astype(int)
vus = df[df.label.isin(["vus", "conflicting"]) & ~df.now.isin(["P", "B"])].copy()

TOOLS = {"EVEE score": "pathogenicity", "AlphaMissense": "gt_alphamissense_c", "CADD": "gt_cadd_c",
         "REVEL": "gt_revel_c", "PolyPhen-2": "gt_polyphen_c", "SIFT": "gt_sift_c"}


def make_models():
    return {
        "Our model (LightGBM)": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                                   min_child_samples=20, subsample=0.8, subsample_freq=1,
                                                   colsample_bytree=0.5, reg_lambda=1.0,
                                                   class_weight="balanced", verbose=-1, random_state=0),
        "Our model (logistic)": make_pipeline(StandardScaler(), LogisticRegression(
            C=0.1, max_iter=3000, class_weight="balanced")),
    }


def fit_predict(m, tr, te, cols):
    Xtr = tr[cols].astype(float)
    Xte = te[cols].astype(float)
    if "LGBM" not in type(m).__name__:
        med = Xtr.median()
        Xtr, Xte = Xtr.fillna(med).fillna(0), Xte.fillna(med).fillna(0)
    m.fit(Xtr, tr.y)
    return m.predict_proba(Xte)[:, 1]


def score(y, s):
    ok = ~pd.isna(s)
    y, s = np.asarray(y)[ok], np.asarray(s)[ok]
    if len(set(y)) < 2:
        return np.nan, np.nan, int(ok.sum())
    return roc_auc_score(y, s), average_precision_score(y, s), int(ok.sum())


def tool_score(d, col):
    return -d[col] if col == "gt_sift_c" else d[col]


# Ablation: our models without EVEE's own score / its pathogenic probe (could carry label leakage)
feats_noleak = [f for f in feats if f not in ("pathogenicity", "eff_pathogenic")]
results = []
logo_rows = []

# ---------- 1. Leave-one-gene-out ----------
for gene in ["MLH1", "MSH3", "PMS2", "FAN1"]:
    tr, te = train[train.gene_name != gene], train[train.gene_name == gene]
    for scope, tem in [("all", te), ("missense", te[te.consequence_display == "Missense"])]:
        for name, col in TOOLS.items():
            a, p, n = score(tem.y, tool_score(tem, col))
            results.append(dict(test=f"LOGO {gene}", scope=scope, method=name, AUROC=a, AUPRC=p, n=n))
            logo_rows.append(pd.DataFrame(dict(test=f"LOGO {gene}", scope=scope, method=name,
                                               variant_id=tem.variant_id.values, y=tem.y.values,
                                               s=tool_score(tem, col).values)))
        for name, m in make_models().items():
            for fs, tag in [(feats, ""), (feats_noleak, " w/o EVEE score")]:
                trm = tr if scope == "all" else tr[tr.consequence_display == "Missense"]
                s = fit_predict(m, trm, tem, fs)
                a, p, n = score(tem.y, s)
                results.append(dict(test=f"LOGO {gene}", scope=scope, method=name + tag, AUROC=a, AUPRC=p, n=n))
                logo_rows.append(pd.DataFrame(dict(test=f"LOGO {gene}", scope=scope, method=name + tag,
                                                   variant_id=tem.variant_id.values, y=tem.y.values, s=s)))

# ---------- 2. Prospective (reclassified since EVEE snapshot) ----------
preds = prosp[["variant_id", "gene_name", "hgvsc_short", "hgvsp_short", "consequence_display", "now"]
              + list(TOOLS.values())].copy()
for scope, tem in [("all", prosp), ("missense", prosp[prosp.consequence_display == "Missense"])]:
    for name, col in TOOLS.items():
        a, p, n = score(tem.y, tool_score(tem, col))
        results.append(dict(test="Prospective", scope=scope, method=name, AUROC=a, AUPRC=p, n=n))
    for name, m in make_models().items():
        for fs, tag in [(feats, ""), (feats_noleak, " w/o EVEE score")]:
            s = fit_predict(m, train, tem, fs)
            if scope == "all":
                preds[name + tag] = s
            a, p, n = score(tem.y, s)
            results.append(dict(test="Prospective", scope=scope, method=name + tag, AUROC=a, AUPRC=p, n=n))

res = pd.DataFrame(results)
pd.concat(logo_rows).to_parquet(f"{OUT}/logo_predictions_{args.features}.parquet")
res.to_csv(f"{OUT}/results_{args.features}.csv", index=False)
preds.to_csv(f"{OUT}/prospective_predictions_{args.features}.csv", index=False)
pd.set_option("display.width", 200)
for t in res.test.unique():
    print(f"\n=== {t} ===")
    print(res[res.test == t].pivot_table(index="method", columns="scope", values=["AUROC", "n"]).round(3))

# ---------- 3. Final model: train on everything, rank uncertain variants ----------
final = make_models()["Our model (LightGBM)"]
vus["our_score"] = fit_predict(final, train, vus, feats)
imp = pd.Series(final.feature_importances_, index=feats).sort_values(ascending=False)
imp.head(25).to_csv(f"{OUT}/feature_importance_{args.features}.csv")
# What a damaging (loss-of-function) variant in each gene is expected to do to HD onset.
# FAN1 suppresses somatic CAG expansion (loss -> faster expansion -> earlier onset; McAllister 2022,
# Loupe 2020). MSH3 and MLH1 drive expansion (loss -> slower expansion -> later onset; Flower 2019,
# Pinto 2013 / Loupe 2020 mouse knock-outs). Others not established here.
HD_DIRECTION = {"FAN1": "earlier onset (loses brake on expansion)",
                "MSH3": "later onset (slows expansion)",
                "MLH1": "later onset (slows expansion); also Lynch cancer risk",
                "HTT": "n/a (HTT itself; repeat length not scored)"}
vus["hd_effect_if_damaging"] = vus.gene_name.map(HD_DIRECTION).fillna("not established")
cols = ["gene_name", "hgvsc_short", "hgvsp_short", "consequence_display", "label", "our_score",
        "pathogenicity", "gt_alphamissense_c", "gt_cadd_c", "gnomad", "domains", "hd_effect_if_damaging"]
vus.sort_values("our_score", ascending=False)[cols].to_csv(f"{OUT}/vus_ranked_{args.features}.csv", index=False)
print("\nTop features:", list(imp.head(10).index))
print("VUS scored:", len(vus), "| predicted pathogenic (>0.5):", int((vus.our_score > 0.5).sum()))
print(vus[vus.gene_name.isin(["FAN1", "MSH3"])].sort_values("our_score", ascending=False)[cols[:6]].head(10).to_string())
