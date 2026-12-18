"""Part A experiment: can Evo 2 embeddings "see" HTT CAG repeat length and its disease thresholds?

Run on a machine that can reach the Cal Poly Evo 2 server (campus network or VPN):

    export EVO2_TOKEN="<your token>"          # never commit the token to git
    pip install numpy pandas scikit-learn matplotlib requests
    python repeat_length_test.py

Sequences: HTT exon 1 (GRCh38 chr4:3,074,600-3,075,300, real flanks from Ensembl) with the pure CAG
tract set to n = 6..70, in three versions of the interruption after the tract:
    canonical  (CAG)n CAA CAG CCG...          uninterrupted CAG = n
    LOI        (CAG)n CAG CAG CCG...          loss of interruption: uninterrupted CAG = n + 2
    dup        (CAG)n CAA CAG CAA CAG CCG...  duplicated interruption: uninterrupted CAG = n
HD onset tracks the UNINTERRUPTED CAG length, not polyglutamine length (GeM-HD 2019, Cell).

Representations compared:
    Evo 2       server embedding (evo2_7b, layer blocks.28.mlp.l3, mean over positions, 4096-d)
    3-mer ctrl  frequency of the 64 DNA 3-mers in the sequence: pure composition, no learned biology.
                If Evo 2 does no better than this, its "knowledge" of length is just CAG content.

Tests (leave-one-out on the 65 canonical sequences):
    a. ridge regression predicts n                        -> MAE, R^2
    b. logistic regression predicts clinical class        -> accuracy vs majority baseline
       (<27 normal, 27-35 intermediate, 36-39 reduced penetrance, >=40 full penetrance)
    c. threshold test: is the embedding step from n to n+1 larger at 35-40 than elsewhere?
    d. interruption test: a ridge model trained on canonical sequences predicts n for LOI and dup
       sequences. If the model tracks uninterrupted CAG length, LOI should read about +2 and dup 0.
Outputs: outputs/repeat_test/ (embeddings.npy cache, summary.json, repeat_length_test.png)
"""
import itertools
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests

URL = os.environ.get("EVO2_URL", "http://dgx03.ai.calpoly.edu:8002/v1/embeddings")
TOKEN = os.environ.get("EVO2_TOKEN")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "repeat_test")
os.makedirs(OUT, exist_ok=True)

REGION = open(os.path.join(HERE, "htt_exon1_region_GRCh38.txt")).read().strip().upper()
run = re.search(r"(CAG){5,}", REGION)
FIVE = REGION[:run.start()]
AFTER = REGION[run.end():]
assert AFTER.startswith("CAACAG"), "unexpected sequence after CAG tract"
THREE = AFTER[len("CAACAG"):]  # starts at CCG...

INTERRUPTIONS = {"canonical": "CAACAG", "LOI": "CAGCAG", "dup": "CAACAGCAACAG"}
N_RANGE = range(6, 71)
CLASSES = ["normal", "intermediate", "reduced", "full"]


def clinical_class(n):
    return "normal" if n < 27 else "intermediate" if n < 36 else "reduced" if n < 40 else "full"


def build():
    rows = []
    for kind, intr in INTERRUPTIONS.items():
        for n in N_RANGE:
            rows.append(dict(kind=kind, n=n, cls=clinical_class(n), seq=FIVE + "CAG" * n + intr + THREE))
    return pd.DataFrame(rows)


def parse_embeddings(js):
    """Accept the common response shapes and return one vector per sequence."""
    if isinstance(js, dict):
        for key in ("embeddings", "data", "results", "outputs"):
            if key in js:
                js = js[key]
                break
    vecs = []
    for item in js:
        if isinstance(item, dict):
            item = item.get("embedding", item.get("embeddings", item.get("vector")))
        a = np.asarray(item, dtype=float)
        while a.ndim > 1:  # per-position (or per-layer) output -> mean-pool
            a = a.mean(axis=0)
        vecs.append(a)
    return vecs


def embed(seqs, batch=1):
    # batch=1: the Cal Poly server returns HTTP 500 when one request mixes sequences of different
    # lengths (seen Dec 8 2026); equal-length batches work.
    if not TOKEN:
        raise SystemExit("Set EVO2_TOKEN first (export EVO2_TOKEN=...)")
    out, meta = [], None
    for i in range(0, len(seqs), batch):
        body = {"sequences": seqs[i:i + batch], "include_reverse_complement": False}
        for attempt in range(4):
            r = requests.post(URL, json=body, timeout=300, headers={"Authorization": f"Bearer {TOKEN}"})
            if r.ok:
                break
            print("retry", r.status_code, r.text[:200])
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        js = r.json()
        if meta is None and isinstance(js, dict):
            meta = {k: v for k, v in js.items() if k != "embeddings"}
        out += parse_embeddings(js)
        print(f"embedded {min(i + batch, len(seqs))}/{len(seqs)}", flush=True)
    json.dump(meta, open(os.path.join(OUT, "server_model_info.json"), "w"), indent=2)
    return np.vstack(out)


KMERS = ["".join(p) for p in itertools.product("ACGT", repeat=3)]


def kmer_freq(seq):
    counts = dict.fromkeys(KMERS, 0)
    for i in range(len(seq) - 2):
        k = seq[i:i + 3]
        if k in counts:
            counts[k] += 1
    v = np.array([counts[k] for k in KMERS], float)
    return v / v.sum()


def cosdist(a, b):
    return 1 - (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def analyse(X, df, name):
    from scipy.stats import mannwhitneyu
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    can = (df.kind == "canonical").values
    Xc, dc = X[can], df[can].reset_index(drop=True)
    loo = LeaveOneOut()
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 5, 33)))
    pred_n = cross_val_predict(ridge, Xc, dc.n, cv=loo)
    mae = float(np.abs(pred_n - dc.n).mean())
    r2 = float(1 - ((pred_n - dc.n) ** 2).sum() / ((dc.n - dc.n.mean()) ** 2).sum())

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    pred_c = cross_val_predict(clf, Xc, dc.cls, cv=loo)
    acc = float((pred_c == dc.cls).mean())
    boundary = dc.n.between(33, 42)
    acc_boundary = float((pred_c[boundary] == dc.cls[boundary]).mean())

    ref17 = Xc[dc.n.values == 17][0]
    dist17 = cosdist(Xc, ref17)
    step = cosdist(Xc[1:], Xc[:-1])               # step i: n -> n+1, n = dc.n[i]
    step_n = dc.n.values[:-1]
    near = (step_n >= 35) & (step_n <= 40)        # steps that cross into 36..40 / 41
    u = mannwhitneyu(step[near], step[~near], alternative="greater")

    ridge.fit(Xc, dc.n)
    shifts = {}
    for kind in ("LOI", "dup"):
        m = (df.kind == kind).values
        shifts[kind] = ridge.predict(X[m]) - df.n[m].values
    return dict(
        name=name, mae=mae, r2=r2, acc=acc, acc_boundary=acc_boundary,
        step_ratio=float(step[near].mean() / step[~near].mean()), step_p=float(u.pvalue),
        loi_shift=float(np.median(shifts["LOI"])), dup_shift=float(np.median(shifts["dup"])),
        _pred_n=pred_n, _n=dc.n.values, _dist17=dist17, _step=step, _step_n=step_n, _shifts=shifts,
        _nshift=df.n[(df.kind == "LOI").values].values)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = build()
    cache = os.path.join(OUT, "embeddings.npy")
    if os.path.exists(cache):
        X = np.load(cache)
    else:
        X = embed(df.seq.tolist())
        np.save(cache, X)
    df.drop(columns="seq").to_csv(os.path.join(OUT, "sequences_meta.csv"), index=False)
    K = np.vstack([kmer_freq(s) for s in df.seq])
    print("Evo 2 embeddings:", X.shape, "| 3-mer control:", K.shape)

    ev, km = analyse(X, df, "Evo 2"), analyse(K, df, "3-mer control")
    base = float(df[df.kind == "canonical"].cls.value_counts(normalize=True).max())
    summary = {"n_sequences": int(len(df)), "embedding_dim": int(X.shape[1]),
               "clinical_class_majority_baseline": round(base, 3)}
    for r in (ev, km):
        summary[r["name"]] = {k: round(v, 4) for k, v in r.items() if not k.startswith("_") and k != "name"}
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))

    BLUE, GREY, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#9c9c9c", "#f47230", "#00b894", "#191919", "#666666", "#e3e3e3"
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9))

    def thresholds(a):
        a.axvspan(36, 40, color="#f9e0d3", zorder=0)
        a.text(38, 0.015, "36-40", transform=a.get_xaxis_transform(), ha="center", va="bottom",
               fontsize=7.5, color=INK2)
        a.grid(color=GRID, lw=0.7)
        a.set_axisbelow(True)

    a = ax[0, 0]
    a.plot([6, 70], [6, 70], color=GRID, lw=1.2, zorder=1)
    a.scatter(km["_n"], km["_pred_n"], s=16, color=GREY, label=f"3-mer control (MAE {km['mae']:.1f})", zorder=2)
    a.scatter(ev["_n"], ev["_pred_n"], s=16, color=BLUE, label=f"Evo 2 (MAE {ev['mae']:.1f})", zorder=3)
    a.set(xlabel="True CAG repeats", ylabel="Predicted repeats (leave-one-out)")
    a.set_title(f"A. Evo 2 counts repeats almost exactly (error {ev['mae']:.1f} vs {km['mae']:.1f})", loc="left", fontsize=10.5, color=INK)
    a.legend(frameon=False, fontsize=8.5)
    a.grid(color=GRID, lw=0.7)

    a = ax[0, 1]
    for r, c in ((km, GREY), (ev, BLUE)):
        d = r["_dist17"]
        a.plot(r["_n"], d / d.max(), color=c, lw=2, label=r["name"])
    thresholds(a)
    a.set(xlabel="CAG repeats", ylabel="Distance from the n = 17 sequence (scaled 0-1)")
    a.set_title("B. Change grows smoothly: no jump at 36-40", loc="left", fontsize=10.5, color=INK)
    a.legend(frameon=False, fontsize=8.5)

    a = ax[1, 0]
    for r, c in ((km, GREY), (ev, BLUE)):
        s = r["_step"]
        a.plot(r["_step_n"] + 0.5, s / np.median(s), color=c, lw=1.6,
               label=f"{r['name']}: 35-40 steps {r['step_ratio']:.2f}x others (p={r['step_p']:.2f})")
    thresholds(a)
    a.set(xlabel="CAG repeats (step from n to n+1)", ylabel="Change per added repeat (x median)")
    a.set_title("C. Each added repeat counts about the same everywhere", loc="left", fontsize=10.5, color=INK)
    a.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=7.5, loc="upper right")

    a = ax[1, 1]
    for kind, c, lab in (("LOI", ORANGE, "Loss of CAA interruption"), ("dup", AQUA, "Duplicated interruption")):
        a.plot(ev["_nshift"], ev["_shifts"][kind], color=c, lw=1.8,
               label=f"{lab}, Evo 2: median {np.median(ev['_shifts'][kind]):+.1f}")
        a.plot(km["_nshift"], km["_shifts"][kind], color=c, lw=1.1, ls="--", alpha=0.8,
               label=f"{lab}, 3-mer control: median {np.median(km['_shifts'][kind]):+.1f}")
    a.axhline(0, color=INK2, lw=1)
    a.set(xlabel="CAG repeats before the interruption", ylabel="Predicted repeats minus n")
    a.set_title("D. Evo 2 reads interruptions mostly by tract length, not uninterrupted CAG", loc="left",
                fontsize=10.5, color=INK)
    a.text(0.02, 0.97, "If it tracked uninterrupted CAG (what sets onset): loss +2, duplication 0\n"
           "If it tracked total CAG/CAA tract length: loss 0, duplication +2",
           transform=a.transAxes, va="top", fontsize=7.5, color=INK2,
           bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=2))
    a.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=7.3, loc="lower center")
    a.grid(color=GRID, lw=0.7)

    fig.suptitle("Evo 2 tracks how many CAG repeats there are, but not where disease begins",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.text(0.01, 0.005, "HTT exon 1 (GRCh38) with 6-70 pure CAG repeats. Evo 2 7B embeddings (layer blocks.28.mlp.l3, "
             "mean over positions) from the Cal Poly server; 3-mer control = DNA 3-mer frequencies.\n"
             f"Leave-one-out ridge (A, D) fit on 65 canonical sequences. Clinical class accuracy: Evo 2 "
             f"{ev['acc']:.2f}, 3-mer {km['acc']:.2f}, majority baseline {base:.2f}. Shaded: 36-40 repeats "
             "(reduced to full penetrance).", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96), w_pad=3)
    fig.savefig(os.path.join(OUT, "repeat_length_test.png"), dpi=180)
    print("saved", os.path.join(OUT, "repeat_length_test.png"))


if __name__ == "__main__":
    main()
