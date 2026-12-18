"""Compare our own Evo 2 embedding model against the current model (EVEE-derived features).

Inputs: data/core_shard*.parquet, data/ref_*/var_* shards, data/reclassified.parquet,
        data/evo2_variant_emb/deltas.npz (from embed_variants.py: alt minus ref embedding,
        forward strand + reverse complement, 2 x 4,096 numbers per variant).

Models (all LightGBM / logistic, balanced class weights):
  EVEE features (current)        365 features from the EVEE dataset (incl. EVEE's score)
  EVEE probes only (current)     same without EVEE's score and its pathogenicity probe
  Our embeddings, logistic       PCA (fit on training data) -> logistic regression; the
                                 regularisation strength is picked by 5-fold cross-validation
                                 INSIDE the training data (a proper validation step)
  Our embeddings, LightGBM       PCA (256) -> LightGBM
  Our embeddings + EVEE probes   EVEE probes-only features + 64 PCA components of our embeddings

Tests (same as before):
  1. leave-one-gene-out (FAN1, MLH1, MSH3, PMS2), scored on held-out missense variants, pooled,
     restricted to the variants every existing tool scored (304); models trained on ALL variant types
     of the other 6 genes, and separately on missense only
  2. the 58 variants reclassified since EVEE's snapshot (trained on all labeled variants)
Outputs: outputs/embedding_comparison.csv, outputs/fig4_embedding_comparison.png
"""
import glob
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
rng = np.random.default_rng(0)


def load(prefix):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{HERE}/data/{prefix}_shard*.parquet"))],
                     ignore_index=True)


# ---------- current features (same construction as model.py --features full) ----------
df = load("core")
CONSEQ = ["Missense", "Frameshift", "Nonsense", "Synonymous", "Intronic", "Non-coding", "5' UTR", "3' UTR",
          "Splice Donor", "Splice Acceptor", "In-frame Deletion", "In-frame Insertion", "Initiator Codon"]
for c in CONSEQ:
    df[f"csq_{c}"] = (df.consequence_display == c).astype(float)
EFF = [c for c in df.columns if c.startswith("eff_")]
ref, var = load("ref").set_index("variant_id"), load("var").set_index("variant_id")
keys = [c[4:] for c in var.columns if c.startswith("var_") and "ref_" + c[4:] in ref.columns]
delta = pd.DataFrame({f"d_{k}": var[f"var_{k}"].values - ref.loc[var.index, f"ref_{k}"].values for k in keys},
                     index=var.index)
df = df.merge(delta, left_on="variant_id", right_index=True, how="left")
FEATS = ["pathogenicity"] + EFF + [f"csq_{c}" for c in CONSEQ] + ["loeuf"] + list(delta.columns)
PROBES = [f for f in FEATS if f not in ("pathogenicity", "eff_pathogenic")]

# ---------- our embeddings ----------
z = np.load(f"{HERE}/data/evo2_variant_emb/deltas.npz", allow_pickle=True)
E = np.hstack([z["delta_fwd"], z["delta_rc"]]).astype(np.float32)
emb_index = pd.Series(np.arange(len(E)), index=z["variant_id"])
print("embedding deltas:", E.shape)

POS, NEG = {"pathogenic", "likely_pathogenic"}, {"benign", "likely_benign"}
train_all = df[df.label.isin(POS | NEG) & df.variant_id.isin(emb_index.index)].copy()
train_all["y"] = train_all.label.isin(POS).astype(int)
rc = pd.read_parquet(f"{HERE}/data/reclassified.parquet")[["variant_id", "y"]]
prosp = df.merge(rc, on="variant_id")
prosp = prosp[prosp.variant_id.isin(emb_index.index)]
TOOLS = ["pathogenicity", "gt_alphamissense_c", "gt_cadd_c", "gt_revel_c", "gt_polyphen_c", "gt_sift_c"]


def emb(d):
    return E[emb_index[d.variant_id].to_numpy()]


def lgbm():
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                              class_weight="balanced", verbose=-1, random_state=0)


def fit_predict(name, tr, te):
    if name == "EVEE features (current)":
        m = lgbm().fit(tr[FEATS].astype(float), tr.y)
        return m.predict_proba(te[FEATS].astype(float))[:, 1]
    if name == "EVEE probes only (current)":
        m = lgbm().fit(tr[PROBES].astype(float), tr.y)
        return m.predict_proba(te[PROBES].astype(float))[:, 1]
    Xtr, Xte = emb(tr), emb(te)
    if name == "Our embeddings, logistic":
        k = min(512, len(tr) - 1)
        m = make_pipeline(StandardScaler(), PCA(k, random_state=0), StandardScaler(),
                          LogisticRegressionCV(Cs=np.logspace(-4, 0, 9), cv=5, scoring="roc_auc",
                                               class_weight="balanced", max_iter=3000))
        m.fit(Xtr, tr.y)
        return m.predict_proba(Xte)[:, 1]
    if name == "Our embeddings, LightGBM":
        p = make_pipeline(StandardScaler(), PCA(min(256, len(tr) - 1), random_state=0)).fit(Xtr)
        m = lgbm().fit(p.transform(Xtr), tr.y)
        return m.predict_proba(p.transform(Xte))[:, 1]
    if name == "Our embeddings + EVEE probes":
        p = make_pipeline(StandardScaler(), PCA(min(64, len(tr) - 1), random_state=0)).fit(Xtr)
        A = np.hstack([tr[PROBES].astype(float).to_numpy(), p.transform(Xtr)])
        B = np.hstack([te[PROBES].astype(float).to_numpy(), p.transform(Xte)])
        return lgbm().fit(A, tr.y).predict_proba(B)[:, 1]
    raise ValueError(name)


MODELS = ["EVEE features (current)", "EVEE probes only (current)", "Our embeddings, logistic",
          "Our embeddings, LightGBM", "Our embeddings + EVEE probes"]


def summarise(y, s):
    y, s = np.asarray(y), np.asarray(s)
    boots = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    p = (s > 0.5).astype(int)
    return dict(AUROC=roc_auc_score(y, s), lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                accuracy=accuracy_score(y, p), sensitivity=recall_score(y, p), specificity=recall_score(1 - y, 1 - p),
                n=len(y), n_path=int(y.sum()))


rows, preds = [], []
for scope in ["all types", "missense only"]:
    for gene in ["FAN1", "MLH1", "MSH3", "PMS2"]:
        tr = train_all[train_all.gene_name != gene]
        if scope == "missense only":
            tr = tr[tr.consequence_display == "Missense"]
        te = train_all[(train_all.gene_name == gene) & (train_all.consequence_display == "Missense")]
        te = te.dropna(subset=TOOLS)  # same 304-variant set as Fig 2
        for name in MODELS:
            t0 = time.time()
            s = fit_predict(name, tr, te)
            preds.append(pd.DataFrame(dict(scope=scope, gene=gene, model=name, variant_id=te.variant_id.values,
                                           y=te.y.values, s=s)))
            print(f"{scope:13s} {gene:5s} {name:32s} {time.time() - t0:5.1f}s", flush=True)
P = pd.concat(preds)
for (scope, name), d in P.groupby(["scope", "model"]):
    rows.append(dict(test="Held-out genes, missense (pooled)", train=scope, model=name, **summarise(d.y, d.s)))
ref_set = P.drop_duplicates("variant_id")
tools = train_all.set_index("variant_id").loc[ref_set.variant_id]
for name, col in [("EVEE score", "pathogenicity"), ("AlphaMissense", "gt_alphamissense_c")]:
    rows.append(dict(test="Held-out genes, missense (pooled)", train="(existing tool)", model=name,
                     **{**summarise(tools.y, tools[col]), "accuracy": np.nan, "sensitivity": np.nan,
                        "specificity": np.nan}))
for name in MODELS:
    s = fit_predict(name, train_all, prosp)
    rows.append(dict(test="Reclassified since snapshot", train="all types", model=name, **summarise(prosp.y, s)))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/embedding_comparison.csv", index=False)
P.to_parquet(f"{OUT}/embedding_comparison_predictions.parquet")
pd.set_option("display.width", 220)
print(res.round(3).to_string(index=False))

# ---------- figure ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, INK2, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
main = res[(res.test == "Held-out genes, missense (pooled)") & res.train.isin(["all types", "(existing tool)"])]
main = main.sort_values("AUROC")
col = {m: (ORANGE if m.startswith("Our embeddings") else BLUE if "current" in m else GREY) for m in main.model}
fig, ax = plt.subplots(figsize=(8.8, 0.45 * len(main) + 2.0))
for i, r in enumerate(main.itertuples()):
    ax.plot([r.lo, r.hi], [i, i], color=col[r.model], lw=2, alpha=0.55, solid_capstyle="round")
    ax.scatter(r.AUROC, i, s=64, color=col[r.model], edgecolor="white", zorder=3)
    acc = "" if np.isnan(r.accuracy) else f"  (accuracy {r.accuracy:.1%})"
    ax.text(r.hi + 0.002, i, f"{r.AUROC:.3f}{acc}", va="center", fontsize=8.8, color=INK)
ax.set_yticks(range(len(main)), main.model)
for t in ax.get_yticklabels():
    t.set_color(INK)
x0 = np.floor((main.lo.min() - 0.005) * 20) / 20
ax.set_xlim(x0, 1.08)
ax.set_xticks(np.arange(x0, 1.0001, 0.05))
ax.spines["bottom"].set_bounds(x0, 1.0)
ax.set_xlabel("AUROC on held-out missense variants (1.0 = perfect, 0.5 = coin flip)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
pure = main[main.model.isin(["Our embeddings, LightGBM", "Our embeddings, logistic"])].sort_values("AUROC").iloc[-1]
cur = main[main.model == "EVEE features (current)"].iloc[0]
comb = main[main.model == "Our embeddings + EVEE probes"].iloc[0]
probes = main[main.model == "EVEE probes only (current)"].iloc[0]
ax.set_title(f"Our own Evo 2 embeddings reach AUROC {pure.AUROC:.3f}, below the current model's {cur.AUROC:.3f};\n"
             f"adding them to the EVEE probes barely changes the result ({comb.AUROC:.3f} vs {probes.AUROC:.3f})",
             loc="left", fontsize=11, color=INK, pad=10)
n, npath = int(main.n.iloc[0]), int(main.n_path.iloc[0])
fig.text(0.01, 0.01, f"Leave-one-gene-out (FAN1, MLH1, MSH3, PMS2), trained on all variant types of the other 6 genes; "
         f"pooled n = {n} missense ({npath} pathogenic).\nBars = 95% bootstrap CI. Orange = models on our Evo 2 embeddings "
         "(Cal Poly server, evo2_7b layer 28, 257-bp windows, both strands, alt minus ref);\nblue = current model on EVEE-"
         "dataset features; grey = existing tools. Accuracy at cutoff 0.5.\nTrained on missense only instead "
         "(as in Fig 2), the current model scores 0.992 and our embedding models 0.70-0.76.", fontsize=7.4, color=INK2)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(f"{OUT}/fig4_embedding_comparison.png", dpi=200)
print("saved fig4")
