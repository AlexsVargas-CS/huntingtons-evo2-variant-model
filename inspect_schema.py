"""Inspect the EVEE parquet schema and row-group layout over HTTP (no full download)."""
import sys
import fsspec
import pyarrow.parquet as pq

URL = "https://zenodo.org/records/19701997/files/clean_shard_{i}.parquet?download=1"

i = int(sys.argv[1]) if len(sys.argv) > 1 else 0
fs = fsspec.filesystem("https", block_size=2**20)
with fs.open(URL.format(i=i), "rb") as f:
    pf = pq.ParquetFile(f)
    md = pf.metadata
    print("rows", md.num_rows, "row_groups", md.num_row_groups, "cols", md.num_columns)
    names = pf.schema_arrow.names
    print("first 80 columns:")
    for n, t in list(zip(names, pf.schema_arrow.types))[:80]:
        print("  ", n, t)
    # column name prefixes summary
    from collections import Counter
    pref = Counter(n.split("_")[0] for n in names)
    print("prefix counts:", pref.most_common(40))
    # row-group stats for chrom / pos
    rg = md.row_group(0)
    for c in range(rg.num_columns):
        col = rg.column(c)
        if col.path_in_schema in ("chrom", "pos", "gene", "gene_name", "symbol"):
            print("rg0", col.path_in_schema, col.statistics)
    with open(f"/home/claude/hd_project/columns_shard{i}.txt", "w") as out:
        out.write("\n".join(f"{n}\t{t}" for n, t in zip(names, pf.schema_arrow.types)))
