"""Pooled leave-one-gene-out evaluation on missense variants (MLH1, MSH3, PMS2, FAN1 held out in turn),
restricted to variants every method scored, with 95% bootstrap CIs."""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
fs = sys.argv[1] if len(sys.argv) > 1 else "full"
d = pd.read_parquet(f"{OUT}/logo_predictions_{fs}.parquet")
d = d[(d.scope == "missense")]
d = d[~d.method.str.contains("logistic")]
d = d.dropna(subset=["s"])
n_methods = d.method.nunique()
cnt = d.groupby("variant_id").method.nunique()
common = cnt[cnt == n_methods].index
d = d[d.variant_id.isin(common)]
# pool raw scores (all methods are on fixed scales; SIFT is already sign-flipped)
d["r"] = d.s
rng = np.random.default_rng(1)
var = d.drop_duplicates("variant_id")[["variant_id", "test", "y"]]
rows = []
for m, g in d.groupby("method"):
    g = g.set_index("variant_id").loc[var.variant_id]
    y, s = g.y.values, g.r.values
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        boots.append(roc_auc_score(y[i], s[i]))
    per_gene = {t: roc_auc_score(gg.y, gg.s) for t, gg in g.reset_index().groupby("test")
                if gg.y.nunique() == 2}
    rows.append(dict(method=m, pooled_AUROC=roc_auc_score(y, s), lo=np.percentile(boots, 2.5),
                     hi=np.percentile(boots, 97.5), **{k.replace("LOGO ", ""): v for k, v in per_gene.items()}))
res = pd.DataFrame(rows).sort_values("pooled_AUROC", ascending=False)
res.to_csv(f"{OUT}/pooled_logo_missense_{fs}.csv", index=False)
print(f"pooled missense variants scored by all methods: {len(var)} "
      f"({int(var.y.sum())} pathogenic) | per gene: {var.groupby('test').size().to_dict()}")
print(res.round(3).to_string(index=False))
