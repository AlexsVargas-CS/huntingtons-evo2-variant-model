"""Build a 'prospective' test set: variants that were VUS/conflicting in EVEE's ClinVar snapshot
but have a clear pathogenic/benign call in the current ClinVar release (Nov 30 2026).
EVEE could not have trained on these answers."""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GENES = ["HTT", "FAN1", "MSH3", "MLH1", "PMS1", "PMS2", "LIG1"]

chunks = pd.read_csv(os.path.join(HERE, "..", "clinvar_dl", "variant_summary.txt.gz"), sep="\t", chunksize=200_000,
                     usecols=["VariationID", "GeneSymbol", "ClinicalSignificance", "ReviewStatus",
                              "LastEvaluated", "Assembly"], dtype=str)
cv = pd.concat(c[(c.Assembly == "GRCh38") & c.GeneSymbol.isin(GENES)] for c in chunks)
cv["VariationID"] = cv.VariationID.astype(int)
cv = cv.drop_duplicates("VariationID")


def bucket(s):
    s = str(s).lower()
    if "conflicting" in s:
        return "conflicting"
    if s in ("pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"):
        return "P"
    if s in ("benign", "likely benign", "benign/likely benign"):
        return "B"
    if "uncertain" in s:
        return "vus"
    return "other"


cv["now"] = cv.ClinicalSignificance.map(bucket)

ev = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{HERE}/data/core_shard*.parquet"))],
               ignore_index=True)
ev["then"] = ev.label.map({"pathogenic": "P", "likely_pathogenic": "P", "benign": "B",
                           "likely_benign": "B", "vus": "vus", "conflicting": "conflicting"}).fillna("other")
m = ev.merge(cv[["VariationID", "now", "ClinicalSignificance", "LastEvaluated", "ReviewStatus"]],
             left_on="variation_id", right_on="VariationID", how="left")
print("matched to current ClinVar:", m.VariationID.notna().sum(), "of", len(m))
print(pd.crosstab(m.then, m.now.fillna("missing")))

newly = m[m.then.isin(["vus", "conflicting"]) & m.now.isin(["P", "B"])].copy()
newly["y"] = (newly.now == "P").astype(int)
print("\nReclassified since EVEE snapshot:", len(newly), "| now pathogenic:", newly.y.sum())
print(newly.groupby(["gene_name", "now"]).size().unstack(fill_value=0))
print(newly.consequence_display.value_counts().head(8))
newly.to_parquet(f"{HERE}/data/reclassified.parquet")
m[["variant_id", "then", "now", "ClinicalSignificance", "LastEvaluated"]].to_parquet(
    f"{HERE}/data/clinvar_now.parquet")
