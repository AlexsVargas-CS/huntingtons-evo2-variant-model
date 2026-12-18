"""Extract EVEE rows for the HD gene set from the Zenodo parquet shards over HTTP.

Usage: python extract.py <group> [<group> ...]
  groups: core  -> metadata + EVEE score + eff_* (Evo 2 probe predictions) + gt_* (real tool scores)
          ref   -> ref_* annotation probes on the reference sequence
          var   -> var_* annotation probes on the variant sequence
Output: data/<group>_shard<i>.parquet (rows for our genes only, keyed by variant_id)
"""
import json
import os
import re
import sys
import time

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

URL = "https://zenodo.org/records/19701997/files/clean_shard_{i}.parquet?download=1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = json.load(open(os.path.join(HERE, "gene_rows.json")))
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)

META = ["variant_id", "chrom", "pos", "ref", "alt", "gene_name", "significance", "label",
        "label_display", "review_status", "stars", "consequence", "consequence_display",
        "vep_impact", "domains", "exon", "hgvsc_short", "hgvsp_short", "gnomad", "gnomad_label",
        "loeuf", "disease", "origin", "rs_id", "variation_id", "acmg", "pathogenicity"]


def columns_for(group, names):
    if group == "core":
        return META + [n for n in names if n.startswith(("eff_", "gt_"))]
    if group in ("ref", "var"):
        return ["variant_id"] + [n for n in names if n.startswith(group + "_")]
    raise ValueError(group)


fs = fsspec.filesystem("https", block_size=64 * 2**20)
ONLY = os.environ.get("SHARD")
for group in sys.argv[1:]:
    for shard, hits in ROWS.items():
        if ONLY and shard != ONLY:
            continue
        out = os.path.join(HERE, "data", f"{group}_shard{shard}.parquet")
        if os.path.exists(out):
            print("skip", out)
            continue
        t0 = time.time()
        with fs.open(URL.format(i=shard), "rb") as f:
            pf = pq.ParquetFile(f)
            cols = columns_for(group, pf.schema_arrow.names)
            parts = []
            for rg, h in hits.items():
                tbl = pf.read_row_group(int(rg), columns=cols)
                parts.append(tbl.take(pa.array(h["rows"])))
        tbl = pa.concat_tables(parts)
        pq.write_table(tbl, out)
        print(f"{group} shard {shard}: {tbl.num_rows} rows x {tbl.num_columns} cols "
              f"in {time.time() - t0:.0f}s", flush=True)
