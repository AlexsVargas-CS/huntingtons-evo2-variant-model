"""Find which row groups of each EVEE shard contain our 7 genes (reads only small columns)."""
import json
import time
import fsspec
import pyarrow.parquet as pq
import pyarrow.compute as pc

URL = "https://zenodo.org/records/19701997/files/clean_shard_{i}.parquet?download=1"
GENES = ["HTT", "FAN1", "MSH3", "MLH1", "PMS1", "PMS2", "LIG1"]
SHARDS = [0, 1, 2, 4]  # chr4 -> 0; chr2, chr5 -> 1; chr7, chr15 -> 2; chr3, chr19 -> 4

fs = fsspec.filesystem("https", block_size=2**20)
out = {}
for i in SHARDS:
    t0 = time.time()
    with fs.open(URL.format(i=i), "rb") as f:
        pf = pq.ParquetFile(f)
        hits = {}
        for rg in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["gene_name"])
            mask = pc.is_in(tbl["gene_name"], value_set=__import__("pyarrow").array(GENES))
            idx = [k for k, v in enumerate(mask.to_pylist()) if v]
            if idx:
                genes = tbl["gene_name"].take(idx).to_pylist()
                hits[rg] = {"n": len(idx), "rows": idx,
                            "genes": {g: genes.count(g) for g in set(genes)}}
        out[i] = hits
    print(f"shard {i}: {time.time()-t0:.1f}s",
          {rg: (h['n'], h['genes']) for rg, h in hits.items()}, flush=True)

json.dump(out, open("/home/claude/hd_project/gene_rows.json", "w"))
