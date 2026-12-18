"""Faster extraction: download only the byte spans holding the wanted column chunks into a sparse
local copy of each shard (same size, holes elsewhere), then let pyarrow read it locally.

Usage: SHARD=<i> python fast_extract.py ref var
"""
import json
import os
import subprocess
import sys
import time

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

URL = "https://zenodo.org/records/19701997/files/clean_shard_{i}.parquet?download=1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = json.load(open(os.path.join(HERE, "gene_rows.json")))
SPARSE = "/home/claude/evee_sparse"
os.makedirs(SPARSE, exist_ok=True)
groups = sys.argv[1:]
shard = os.environ["SHARD"]
hits = ROWS[shard]
url = URL.format(i=shard)

fs = fsspec.filesystem("https")
with fs.open(url, "rb") as f:
    size = f.size
    pf = pq.ParquetFile(f)
    md = pf.metadata
    names = pf.schema_arrow.names
    wanted = ["variant_id"] + [n for n in names if n.split("_")[0] in groups]
    idx = [names.index(n) for n in wanted]
    spans = []
    for rg in range(md.num_row_groups):
        r = md.row_group(rg)
        for c in idx:
            col = r.column(c)
            start = col.dictionary_page_offset or col.data_page_offset
            if col.dictionary_page_offset is not None:
                start = min(col.dictionary_page_offset, col.data_page_offset)
            spans.append((start, start + col.total_compressed_size))
    f.seek(size - 8)
    footer_start = size - 8 - int.from_bytes(f.read(4), "little")

# merge spans with small gaps
spans.sort()
merged = []
for s, e in spans:
    if merged and s - merged[-1][1] < 4 * 2**20:
        merged[-1][1] = max(merged[-1][1], e)
    else:
        merged.append([s, e])
merged.append([footer_start, size])
total = sum(e - s for s, e in merged)
print(f"shard {shard}: {len(merged)} ranges, {total / 1e9:.2f} GB", flush=True)

path = f"{SPARSE}/shard{shard}.parquet"
donef = path + ".done.json"
done = set(map(tuple, json.load(open(donef)))) if os.path.exists(donef) else set()
if not os.path.exists(path):
    with open(path, "wb") as out:
        out.truncate(size)
t0 = time.time()
for s, e in merged:
    if (s, e) in done:
        continue
    for attempt in range(5):
        p = subprocess.Popen(["curl", "-sS", "-L", "--fail", "-r", f"{s}-{e - 1}", url],
                             stdout=subprocess.PIPE)
        got = 0
        with open(path, "r+b") as out:
            out.seek(s)
            while True:
                chunk = p.stdout.read(4 * 2**20)
                if not chunk:
                    break
                out.write(chunk)
                got += len(chunk)
        if p.wait() == 0 and got == e - s:
            break
        time.sleep(3)
    else:
        raise SystemExit(f"range {s}-{e} failed")
    done.add((s, e))
    json.dump(sorted(done), open(donef, "w"))
print(f"shard {shard}: downloaded in {time.time() - t0:.0f}s", flush=True)

pf = pq.ParquetFile(path)
for g in groups:
    cols = ["variant_id"] + [n for n in names if n.startswith(g + "_")]
    parts = [pf.read_row_group(int(rg), columns=cols).take(pa.array(h["rows"]))
             for rg, h in hits.items()]
    tbl = pa.concat_tables(parts)
    pq.write_table(tbl, os.path.join(HERE, "data", f"{g}_shard{shard}.parquet"))
    print(f"{g} shard {shard}: {tbl.num_rows} x {tbl.num_columns}", flush=True)
os.remove(path); os.remove(donef)
