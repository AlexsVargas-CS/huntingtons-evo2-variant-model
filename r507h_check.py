"""Why do the models miss FAN1 R507H? Structure + conservation check.

In:  internet access to RCSB (structures) and UniProt (FAN1 sequences from 10 species).
Out: outputs/r507h_check.txt (printed summary).

We measure where residue 507 sits in the cryo-EM structures of FAN1 + PCNA + DNA
(9EOA = normal FAN1, 9GY0 = R507H; Nature Communications 2025, doi 10.1038/s41467-025-59324-x), and check how
conserved each lab-tested variant position is across species.
Needs: pip install gemmi biopython
"""
import io
import json
import os
import subprocess
import sys
import urllib.parse

import gemmi
from Bio import Align
from Bio.Align import substitution_matrices

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "r507h_check.txt")
log = io.StringIO()


def say(*a):  # print and keep a copy for the output file
    print(*a)
    print(*a, file=log)


def get(url):
    return subprocess.run(["curl", "-s", "--max-time", "60", url], capture_output=True, text=True).stdout


def res(ch, num):
    return next((r for r in ch if r.seqid.num == num), None)


def min_dist(r1, r2):
    return min(a.pos.dist(b.pos) for a in r1 for b in r2)


# ---------- 1. Structure: where is residue 507? ----------
for pid, pcna in [("9EOA", "FGH"), ("9GY0", "EFG")]:
    path = os.path.join(HERE, "data", f"{pid}.cif")  # we keep a copy so the numbers can be re-checked
    if not os.path.exists(path):
        open(path, "w").write(get(f"https://files.rcsb.org/download/{pid}.cif"))
    st = gemmi.read_structure(path)
    st.remove_hydrogens()
    m = st[0]
    r507 = res(m["A"], 507)
    say(f"== {pid}: FAN1 residue 507 is {r507.name}")
    for c in pcna:  # PCNA is a ring of 3 copies; report the copy FAN1 touches
        d232 = res(m[c], 232)
        if d232 and min_dist(r507, d232) < 20:
            say(f"   closest approach to PCNA Asp232: {min_dist(r507, d232):.1f} A")
    dna = [r for ch in m if ch.name in "BCD" for r in ch]
    say(f"   to nearest DNA: {min(min_dist(r507, r) for r in dna):.1f} A")
    say(f"   to nuclease site (Asp960, CA-CA): {r507['CA'][0].pos.dist(res(m['A'], 960)['CA'][0].pos):.1f} A")

# ---------- 2. Conservation across species ----------
ORGS = {"human": 9606, "chimp": 9598, "mouse": 10090, "rat": 10116, "cow": 9913, "dog": 9615,
        "opossum": 13616, "chicken": 9031, "frog": 8364, "zebrafish": 7955}
seqs = {}
for name, tax in ORGS.items():
    q = urllib.parse.quote(f"gene_exact:FAN1 AND organism_id:{tax}")
    hits = json.loads(get(f"https://rest.uniprot.org/uniprotkb/search?query={q}"
                          f"&fields=accession,sequence,length&format=json&size=5"))["results"]
    # Reason: prefer the reviewed entry, else the longest one
    hits.sort(key=lambda r: (r["entryType"] != "UniProtKB reviewed (Swiss-Prot)", -r["sequence"]["length"]))
    seqs[name] = hits[0]["sequence"]["value"]

al = Align.PairwiseAligner()
al.substitution_matrix = substitution_matrices.load("BLOSUM62")
al.open_gap_score, al.extend_gap_score, al.mode = -10, -0.5, "global"
SITES = {377: "W", 507: "H", 794: "R", 982: "C"}
hs = seqs["human"]
say("\n== Conservation (residue at the matching position in each species)")
for pos, alt in SITES.items():
    found = {}
    for name, sq in seqs.items():
        a = al.align(hs, sq)[0]
        for (h0, h1), (o0, _) in zip(*a.aligned):
            if h0 < pos <= h1:
                found[name] = sq[o0 + pos - 1 - h0]
    same = sum(v == hs[pos - 1] for v in found.values())
    blosum = int(al.substitution_matrix[hs[pos - 1]][alt])
    say(f"   {hs[pos-1]}{pos}{alt}: {same}/{len(found)} species keep {hs[pos-1]}; BLOSUM62 {blosum}; {found}")

open(OUT, "w").write(log.getvalue())
print(f"\nsaved {OUT}", file=sys.stderr)
