"""Embed every variant's reference and alternate window with Evo 2 (Cal Poly server), both strands.

    export EVO2_TOKEN="<token>"
    python embed_variants.py          # resumable: re-run to continue after an interruption

Server limits (Dec 8 2026): at most 4 sequences per request; all sequences in one request must have
the same length (mixed lengths return HTTP 500); and requests must be sent one at a time (parallel
requests return corrupted embeddings). Sequences are grouped by length accordingly.
With include_reverse_complement=true the server returns a forward-strand and a reverse-complement
embedding (each 4,096 numbers, layer blocks.28.mlp.l3, mean over positions).
Output (data/evo2_variant_emb/): seqs.parquet, fwd.npy, rc.npy (float16, one row per unique
sequence), done.npy (which rows are finished), and deltas.npz once complete:
    delta_fwd, delta_rc = alt embedding - ref embedding, per variant (float16)
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

URL = os.environ.get("EVO2_URL", "http://dgx03.ai.calpoly.edu:8002/v1/embeddings")
TOKEN = os.environ.get("EVO2_TOKEN")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "evo2_variant_emb")
os.makedirs(OUT, exist_ok=True)
# THREADS = 1: concurrent requests to the Cal Poly server return corrupted embeddings (parts of other
# requests' results; seen Dec 8 2026). The server is deterministic and same-length batches of 4 are
# safe, so requests are sent strictly one at a time.
DIM, THREADS, MAX_SECONDS = 4096, 1, float(os.environ.get("MAX_SECONDS", "1e9"))

win = pd.read_parquet(os.path.join(HERE, "data", "variant_windows.parquet"))
seq_path = os.path.join(OUT, "seqs.parquet")
if os.path.exists(seq_path):
    seqs = pd.read_parquet(seq_path)
else:
    uniq = pd.unique(pd.concat([win.ref_seq, win.alt_seq]))
    seqs = pd.DataFrame({"seq": uniq})
    seqs["len"] = seqs.seq.str.len()
    seqs.to_parquet(seq_path)
n = len(seqs)


def open_arr(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(n, DIM))
    return np.load(p, mmap_mode="r+")


fwd, rc = open_arr("fwd.npy"), open_arr("rc.npy")
done_path = os.path.join(OUT, "done.npy")
done = np.load(done_path) if os.path.exists(done_path) else np.zeros(n, bool)
acgt = seqs.seq.str.fullmatch("[ACGT]+").to_numpy()  # windows with N (unknown bases) are skipped
done[~acgt] = True

todo = seqs.index[~done].to_numpy()
batches = []
for _, idx in seqs.loc[todo].groupby("len").groups.items():
    idx = list(idx)
    batches += [idx[i:i + 4] for i in range(0, len(idx), 4)]
print(f"{n} unique sequences, {done.sum()} done, {len(batches)} requests to go", flush=True)


def run(batch):
    body = {"sequences": seqs.seq[batch].tolist(), "include_reverse_complement": True}
    for attempt in range(5):
        try:
            r = requests.post(URL, json=body, timeout=60, headers={"Authorization": f"Bearer {TOKEN}"})
            if r.ok:
                js = r.json()
                return batch, np.asarray(js["embeddings"]), np.asarray(js["reverse_complement_embeddings"])
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return batch, None, None


if not TOKEN and batches:
    sys.exit("Set EVO2_TOKEN first")
t0, failed = time.time(), 0
with ThreadPoolExecutor(THREADS) as ex:
    futures = []
    for b in batches:
        futures.append(ex.submit(run, b))
    for k, f in enumerate(futures):
        batch, ef, er = f.result()
        if ef is None:
            failed += 1
            continue
        fwd[batch], rc[batch] = ef.astype(np.float16), er.astype(np.float16)
        done[batch] = True
        if k % 50 == 0:
            fwd.flush(); rc.flush(); np.save(done_path, done)
            print(f"{done.sum()}/{n} sequences, {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > MAX_SECONDS:
            for g in futures[k + 1:]:
                g.cancel()
            break
fwd.flush(); rc.flush(); np.save(done_path, done)
print(f"finished pass: {done.sum()}/{n} done, {failed} failed requests, {time.time() - t0:.0f}s", flush=True)

if done.all():
    pos = pd.Series(seqs.index, index=seqs.seq)
    keep = win.ref_seq.str.fullmatch("[ACGT]+") & win.alt_seq.str.fullmatch("[ACGT]+")
    print("variants skipped for N bases:", int((~keep).sum()))
    win = win[keep]
    ri, ai = pos[win.ref_seq].to_numpy(), pos[win.alt_seq].to_numpy()
    np.savez(os.path.join(OUT, "deltas.npz"), variant_id=win.variant_id.to_numpy(),
             delta_fwd=(fwd[ai].astype(np.float32) - fwd[ri].astype(np.float32)).astype(np.float16),
             delta_rc=(rc[ai].astype(np.float32) - rc[ri].astype(np.float32)).astype(np.float16))
    print("saved deltas.npz for", len(win), "variants")
