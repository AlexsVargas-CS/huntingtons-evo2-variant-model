"""Would another model type beat LightGBM? Same test as Fig 2.

In:  data/*.parquet (365 features) and outputs/logo_predictions_full.parquet (to reuse the
     same 304 held-out missense variants every tool scored).
Out: outputs/architecture_comparison.csv + printed table.

We hold out FAN1, MLH1, MSH3, PMS2 one at a time, train on the other genes' missense variants,
and pool the 304 test variants. AUROC has a 95% bootstrap range; "vs LightGBM" is the paired
bootstrap range of the AUROC difference (if it crosses 0, the two are a tie).
"""
import glob
import os
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")


def load(prefix):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{HERE}/data/{prefix}_shard*.parquet"))],
                     ignore_index=True)


# ---------- Same 365 features as model.py --full ----------
df = load("core")
CONSEQ = ["Missense", "Frameshift", "Nonsense", "Synonymous", "Intronic", "Non-coding", "5' UTR", "3' UTR",
          "Splice Donor", "Splice Acceptor", "In-frame Deletion", "In-frame Insertion", "Initiator Codon"]
for c in CONSEQ:
    df[f"csq_{c}"] = (df.consequence_display == c).astype(float)
feats = ["pathogenicity"] + [c for c in df.columns if c.startswith("eff_")] + [f"csq_{c}" for c in CONSEQ] + ["loeuf"]
ref, var = load("ref").set_index("variant_id"), load("var").set_index("variant_id")
keys = [c[4:] for c in var.columns if c.startswith("var_") and "ref_" + c[4:] in ref.columns]
delta = pd.DataFrame({f"d_{k}": var[f"var_{k}"].values - ref.loc[var.index, f"ref_{k}"].values for k in keys},
                     index=var.index)
df = df.merge(delta, left_on="variant_id", right_index=True, how="left")
feats += list(delta.columns)
FEATS = {"Evo 2 only": [f for f in feats if f not in ("pathogenicity", "eff_pathogenic")], "All inputs": feats}

POS, NEG = {"pathogenic", "likely_pathogenic"}, {"benign", "likely_benign"}
lab = df[df.label.isin(POS | NEG) & (df.consequence_display == "Missense")].copy()
lab["y"] = lab.label.isin(POS).astype(int)

# Reuse the exact 304 test variants from the Fig 2 benchmark
p = pd.read_parquet(f"{OUT}/logo_predictions_full.parquet")
p = p[(p.scope == "missense") & ~p.method.str.contains("logistic")].dropna(subset=["s"])
cnt = p.groupby("variant_id").method.nunique()
TEST_IDS = set(cnt[cnt == p.method.nunique()].index)


def lgbm(**kw):  # our main model's settings
    base = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, class_weight="balanced",
                verbose=-1, random_state=0, n_jobs=1)  # one thread each; Reason: parallel tuning jobs fight over threads otherwise
    base.update(kw)
    return lgb.LGBMClassifier(**base)


def needs_prep(m):  # everything but LightGBM needs filled-in blanks (and most need scaling)
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), m)


MODELS = {
    "LightGBM (current)": lambda: lgbm(),
    "LightGBM, tuned": lambda: "tuned",
    "Logistic regression": lambda: needs_prep(LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced")),
    "Random forest": lambda: needs_prep(RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                                               class_weight="balanced", n_jobs=2, random_state=0)),
    "Neural network (MLP)": lambda: needs_prep(MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3,
                                                             early_stopping=True, max_iter=500, random_state=0)),
    "SVM (RBF kernel)": lambda: needs_prep(SVC(C=1.0, probability=True, class_weight="balanced", random_state=0)),
}
GRID = {"num_leaves": [7, 15, 31], "learning_rate": [0.03, 0.1], "n_estimators": [200, 400, 800]}

preds = []
for fname, cols in FEATS.items():
    for gene in ["FAN1", "MLH1", "MSH3", "PMS2"]:
        tr = lab[lab.gene_name != gene]
        te = lab[(lab.gene_name == gene) & lab.variant_id.isin(TEST_IDS)]
        for mname, make in MODELS.items():
            m = make()
            if m == "tuned":  # pick settings by inner cross-validation, grouped by gene (no peeking at the test gene)
                m = GridSearchCV(lgbm(), GRID, scoring="roc_auc", cv=GroupKFold(n_splits=3), n_jobs=2)
                m.fit(tr[cols].astype(float), tr.y, groups=tr.gene_name)
            else:
                m.fit(tr[cols].astype(float), tr.y)
            s = m.predict_proba(te[cols].astype(float))[:, 1]
            preds.append(pd.DataFrame(dict(features=fname, model=mname, gene=gene,
                                           variant_id=te.variant_id.values, y=te.y.values, s=s)))
preds = pd.concat(preds)

# ---------- Score: pooled AUROC, accuracy at 0.5, paired bootstrap vs current LightGBM ----------
rng = np.random.default_rng(1)
rows = []
for fname, g in preds.groupby("features"):
    w = g.pivot_table(index=["variant_id", "y"], columns="model", values="s").reset_index()
    y = w.y.values
    idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    base = w["LightGBM (current)"].values
    for mname in MODELS:
        s = w[mname].values
        boots = np.array([roc_auc_score(y[i], s[i]) for i in idx])
        diff = np.array([roc_auc_score(y[i], s[i]) - roc_auc_score(y[i], base[i]) for i in idx])
        rows.append(dict(features=fname, model=mname, n=len(y), AUROC=roc_auc_score(y, s),
                         lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                         accuracy=((s > 0.5) == y).mean(),
                         vs_lgbm_lo=np.percentile(diff, 2.5), vs_lgbm_hi=np.percentile(diff, 97.5)))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/architecture_comparison.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
