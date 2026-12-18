"""Build reference/alternate DNA windows around each variant for Evo 2 embedding.

Window = 128 bp left flank + allele + 128 bp right flank (GRCh38, Ensembl REST).
Variants: all labeled (P/LP/B/LB) variants in the 7 genes + the 58 reclassified since EVEE's snapshot.
Indels longer than 200 bp are skipped. Every REF allele is checked against the genome.
Output: data/variant_windows.parquet (variant_id, gene, ref_seq, alt_seq)
"""
import os

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
FLANK, MAX_ALLELE, PAD = 128, 200, 1000

core = pd.concat([pd.read_parquet(f"{HERE}/data/core_shard{i}.parquet") for i in [0, 1, 2, 4]],
                 ignore_index=True)
rc = pd.read_parquet(f"{HERE}/data/reclassified.parquet")
use = core[core.label.isin(["pathogenic", "likely_pathogenic", "benign", "likely_benign"])
           | core.variant_id.isin(rc.variant_id)].copy()

regions = {}
for gene, d in use.groupby("gene_name"):
    chrom = d.chrom.iloc[0].replace("chr", "")
    start, end = int(d.pos.min()) - PAD, int(d.pos.max()) + PAD
    r = requests.get(f"https://rest.ensembl.org/sequence/region/human/{chrom}:{start}..{end}:1",
                     headers={"Content-Type": "text/plain"}, timeout=120)
    r.raise_for_status()
    regions[gene] = (start, r.text.strip().upper())
    print(gene, f"chr{chrom}:{start}-{end}", len(regions[gene][1]), "bp")

rows, skipped, mismatch = [], 0, 0
for v in use.itertuples():
    if len(v.ref) > MAX_ALLELE or len(v.alt) > MAX_ALLELE:
        skipped += 1
        continue
    start, seq = regions[v.gene_name]
    i = v.pos - start + 1  # EVEE positions are 0-based; Ensembl region starts at 1-based "start"
    if seq[i:i + len(v.ref)] != v.ref:
        mismatch += 1
        continue
    left, right = seq[i - FLANK:i], seq[i + len(v.ref):i + len(v.ref) + FLANK]
    rows.append(dict(variant_id=v.variant_id, gene=v.gene_name, ref_seq=left + v.ref + right,
                     alt_seq=left + v.alt + right))
out = pd.DataFrame(rows)
out.to_parquet(f"{HERE}/data/variant_windows.parquet")
print(f"windows: {len(out)} | skipped long indels: {skipped} | REF mismatches: {mismatch}")
print("SNV windows (same length ref/alt):", (out.ref_seq.str.len() == out.alt_seq.str.len()).sum())
