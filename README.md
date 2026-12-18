# Huntington's disease variant project: EVEE / Evo 2

**Question.** Which variants are associated with Huntington's disease (HD) onset or severity, and can an
AI variant-effect model (EVEE / Evo 2) predict which ones are harmful, including the HTT CAG repeat?

- **Part A, HTT CAG repeat:** EVEE scores single-letter changes and short indels, not repeat length.
  We test how EVEE scores the few ClinVar variants inside the CAG tract, and (on campus) whether
  Evo 2 embeddings encode repeat length at all.
- **Part B, onset-modifier genes:** we build a gene-set model for the DNA-repair genes that change
  HD onset (FAN1, MSH3, MLH1, PMS1, PMS2, LIG1) plus HTT, and benchmark it against existing tools.

## Results (Dec 8 2026)

| Test | Variants | Result |
|---|---|---|
| All labeled variants, 7 genes | 9,058 (3,009 pathogenic) | EVEE AUROC 1.000, too perfect: EVEE likely trained on these labels |
| HTT P/LP variants inside the CAG tract | 4 | EVEE median 0.55 (unsure), vs 1.00 for other HTT P/LP and 0.00 for benign (Fig 1) |
| Held-out missense, leave-one-gene-out, pooled (FAN1, MLH1, MSH3, PMS2) | 304 (190 pathogenic) | EVEE* 0.996, **our model* 0.992**, AlphaMissense 0.988, **our model, Evo 2 probes only 0.985**, REVEL 0.974, CADD 0.971, PolyPhen-2 0.959, SIFT 0.954 (Fig 2) |
| Reclassified in ClinVar since EVEE's snapshot | 58 (16 pathogenic) | All methods 0.95-1.00; too few variants to separate them |
| Uncertain variants (VUS/conflicting) ranked | 9,736 | `outputs/vus_ranked_full.csv` |
| Our own Evo 2 embeddings of each variant (Cal Poly server), held-out missense (Fig 4) | 304 (190 pathogenic) | Best model AUROC 0.895 (accuracy 79.6%) vs 0.989 for the current model trained the same way; adding them to the EVEE probes changes little (0.960 vs 0.957) |
| Evo 2 embeddings of HTT with 6-70 CAG repeats (Fig 3) | 195 sequences | Counts repeats almost exactly (error 0.08) but shows no change at the 36-40 disease range; reads interruptions by tract length, not uninterrupted CAG |

\* may have seen these ClinVar labels in EVEE's own training; EVEE does not say whether its released
scores are held-out predictions. The "Evo 2 probes only" model leaves out EVEE's score and its
pathogenicity probe, so it is our cleanest result.

**Reading "pathogenic" for HD.** A damaging FAN1 variant should speed up somatic CAG expansion and bring
onset earlier. A damaging MSH3 or MLH1 variant should slow expansion and delay onset. ClinVar's
"pathogenic" labels for MLH1, MSH3 and PMS2 mostly describe cancer (Lynch syndrome) risk, not HD. The
ranked VUS file carries this as the `hd_effect_if_damaging` column.

## Our own Evo 2 embeddings vs the EVEE features (Fig 4)

`build_windows.py` cuts a 257-bp window (128 bp each side, GRCh38 from Ensembl) around each of the
9,116 labeled + reclassified variants, in a reference and an alternate version (41 indels over
200 bp skipped; EVEE positions are 0-based). `embed_variants.py` embeds both versions on the Cal Poly
server, forward strand and reverse complement (16,274 unique sequences; 12 windows with N bases
skipped; 9,063 variants kept), and stores alt minus ref (2 x 4,096 numbers per variant).
`compare_embedding_model.py` trains models on them with the same splits as before.

| Model | Held-out missense AUROC (trained on all types) | Accuracy | Trained on missense only |
|---|---|---|---|
| Current model, EVEE features | 0.989 | 93.1% | 0.992 |
| Current model, EVEE probes only | 0.957 | 86.5% | 0.985 |
| Our embeddings + EVEE probes | 0.960 | 86.2% | 0.982 |
| Our embeddings, LightGBM (PCA 256) | 0.895 | 79.6% | 0.702 |
| Our embeddings, logistic (PCA 512, C chosen by inner 5-fold CV) | 0.752 | 64.1% | 0.755 |

On the 57 reclassified variants with embeddings: current model 0.998, our embeddings 0.973
(LightGBM) and 0.947 (logistic). The size of the embedding change alone (4 numbers: length and
largest element of each strand's difference) reaches 0.882, so most of the signal is how far the
variant moves the embedding. Why our embeddings trail EVEE's: the server averages over all 257
positions, which dilutes a one-letter change (EVEE reads the embedding at the variant itself), uses
a short window, and we train on 9,063 variants versus EVEE's 839,000.

**Server behaviour (Dec 8 2026):** at most 4 sequences per request; sequences in one request must
have equal length (else HTTP 500); requests must be sent one at a time, because concurrent
requests returned corrupted embeddings (12% of a parallel test run). The server is deterministic,
and our stored embeddings match fresh requests (cosine >= 0.9997 on 60 checks).

## Data

| Source | Use |
|---|---|
| EVEE dataset, Zenodo record 19701997 (Pearce et al. 2026) | Evo 2 pathogenicity score, 25 Evo 2 effect probes (`eff_*`), ~325 annotation probes on reference and variant sequence (`ref_*`, `var_*`), real tool scores (`gt_*`: AlphaMissense, CADD, REVEL, PolyPhen-2, SIFT, SpliceAI), ClinVar labels |
| ClinVar `variant_summary.txt.gz`, release of Nov 30 2026 | Current labels, to find variants reclassified since EVEE's snapshot |
| Ensembl REST, GRCh38 chr4:3,074,600-3,075,300 | HTT exon 1 sequence for the repeat-length test |

**Inclusion:** variants in the 7 genes. **Training labels:** pathogenic + likely pathogenic = 1,
benign + likely benign = 0. **Excluded from training:** VUS, conflicting, "other". The full EVEE
shards are 35 GB, so we read only our genes' rows and skip the per-position (`0_*` to `5_*`) columns.

## Methods

- **Features (365):** EVEE score; 25 `eff_*` probes; consequence one-hot; gene constraint (LOEUF);
  325 disruption features = `var_*` minus `ref_*` (how much the variant shifts each predicted
  annotation: domains, splice sites, chromatin marks, secondary structure, ...).
- **Model:** LightGBM, 400 trees, learning rate 0.03, 15 leaves, 50% feature subsampling,
  balanced class weights. Logistic regression (C = 0.1) as a check.
- **Evaluation:** (1) leave-one-gene-out on missense variants, pooled over FAN1, MLH1, MSH3, PMS2,
  on the variants every method scored, 95% bootstrap CI (2,000 resamples); (2) the 58 variants
  reclassified since EVEE's snapshot. Frameshift/nonsense variants are reported but not the focus:
  every tool gets them right.

## How to reproduce

```bash
pip install pyarrow fsspec aiohttp pandas scikit-learn lightgbm matplotlib requests
python locate_genes.py                  # find our genes' rows in the shards (~1 min)
python extract.py core                  # labels, EVEE score, eff_*, gt_* (~8 min)
for s in 0 1 2 4; do SHARD=$s python fast_extract.py ref var & done; wait   # ~10 min, 5.6 GB read
# download https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz
#   to ../clinvar_dl/ (path set at the top of reclassified.py)
python reclassified.py                  # reclassified-since-snapshot test set
python baseline.py                      # EVEE + tools on all labeled variants
python model.py --features full         # train, evaluate, rank VUS
python pooled_eval.py full              # pooled held-out benchmark
python figures.py full                  # Fig 1 and Fig 2
python build_windows.py                 # variant windows (needs Ensembl REST)
EVO2_TOKEN=... python embed_variants.py # on campus/VPN; resumable; ~25 min sequential
python compare_embedding_model.py       # Fig 4
```

`data/` already holds the extracted rows, so you can start at `model.py`.

### Repeat-length test (run on campus or VPN)

```bash
export EVO2_TOKEN="<token>"             # keep the token out of git
python repeat_length_test.py            # -> outputs/repeat_test/
```

Builds HTT exon-1 sequences with 6-70 CAG repeats in three versions (canonical CAA interruption,
loss of interruption, duplicated interruption), embeds each with Evo 2 (evo2_7b, layer
blocks.28.mlp.l3, mean over positions, 4,096 numbers), and compares against a control that only
counts DNA 3-mers. The server returns HTTP 500 when one request mixes sequences of different
lengths, so the script sends one sequence per request (195 requests, under 3 minutes).

**Results (run Dec 8 2026 over the Cal Poly VPN; `outputs/repeat_test/`):**

| Test | Evo 2 | 3-mer control |
|---|---|---|
| Predict repeat count, leave-one-out error (repeats) | 0.08 (R² 1.00) | 1.12 (R² 0.995) |
| Predict clinical class (majority baseline 0.48) | 0.94 | 0.92 |
| Change per added repeat at 35-40 vs elsewhere | 0.77x (p = 0.94) | 0.90x (p = 0.50) |
| Loss of CAA interruption read as (repeats vs n) | +0.7 | +3.2 |
| Duplicated interruption read as (repeats vs n) | +1.5 | -0.4 |

Evo 2 encodes repeat count almost exactly, far better than composition alone, but nothing in its
embedding changes at the 36-40 disease range: each added repeat moves it about the same amount.
The clinical-class accuracy comes from the labels the classifier was given, not from Evo 2 knowing
the threshold. Evo 2 also reads the interruption variants mostly by total tract length (duplication
+1.5, loss +0.7), while HD onset follows the uninterrupted CAG length (loss would be +2,
duplication 0). So a model built on Evo 2 embeddings would need labeled repeat-length and onset
data (e.g. from a patient registry) to learn where disease begins.

## Files

| File | What it is |
|---|---|
| `outputs/fig1_htt_cag_tract.png` | EVEE scores for HTT variants by group |
| `outputs/fig2_benchmark_pooled_missense.png` (+ `.csv`) | Held-out benchmark with CIs |
| `outputs/results_full.csv` | Every test x method x scope: AUROC, AUPRC, n |
| `outputs/pooled_logo_missense_full.csv` | Pooled and per-gene held-out AUROC |
| `outputs/prospective_predictions_full.csv` | Scores for the 58 reclassified variants |
| `outputs/vus_ranked_full.csv` | 9,736 uncertain variants ranked by our model, with HD direction |
| `outputs/feature_importance_full.csv` | Top 25 features |
| `outputs/repeat_test/repeat_length_test.png` (Fig 3) + `summary.json` | Repeat-length test |
| `outputs/fig4_embedding_comparison.png` + `embedding_comparison.csv` | Our embeddings vs current model |
| `data/variant_windows.parquet`, `data/evo2_variant_emb/deltas.npz` | Variant windows and their Evo 2 embedding differences |
| `*_core.*` | Same outputs for model v1 (40 features, no disruption features) |

## Limitations

- EVEE (and our model, which uses EVEE's score as a feature) may have trained on these ClinVar labels.
  The `eff_*` probes were trained to mimic tools such as REVEL and ClinPred, which themselves learned
  from clinical labels, so even the "Evo 2 probes only" model may carry some indirect leakage.
- The labels describe cancer risk for most of these genes, not HD onset. No dataset links these
  variants to HD age at onset.
- Small held-out sets for FAN1 (23) and MSH3 (24) missense; the reclassified set has 16 pathogenic.
- Model scores are not calibrated probabilities (balanced class weights); use them to rank.
- ClinVar under-represents non-European ancestries, as do the HD GWAS cohorts.
- EVEE cannot score repeat length, the main driver of HD onset; Evo 2 embeddings encode the count
  but not the disease threshold (mean-pooled embeddings from one layer only).

## Next steps

- Train an onset or penetrance model on Evo 2 embeddings with labeled repeat lengths from a patient registry.
- Score the rare FAN1 variants with tested nuclease function from McAllister et al. 2022 (Nat Neurosci).
- Top-ranked MSH3/FAN1 VUS where our model and AlphaMissense disagree are candidates for lab tests.

## FAN1 lab-tested variants (McAllister 2022), run Dec 9 2026

`python fan1_check.py` then `python fan1_figure.py` -> `outputs/fan1_mcallister_check.csv`, `outputs/fig5_fan1_lab_variants.png`.

McAllister et al. 2022 (Nat Neurosci, Fig 4) tested 6 FAN1 variants found in HD patients. All had
reduced nuclease activity; the 4 tied to early/more severe onset (R377W, R507H, R982C, C1004G) had
much less activity than the 2 tied to late/less severe onset (D702E, K794R). D702E and C1004G are not
in ClinVar, so EVEE has no features for them; the other 4 are scored here.

The model is trained on missense variants of the other 6 genes only (never sees FAN1), with the same
settings as the main model, then scores all 340 FAN1 missense variants. Percentile = share of FAN1
missense variants scored lower (100 = looks most damaging).

| Method | R377W (early) | R507H (early) | R982C (early) | K794R (late) | Early above K794R |
|---|---|---|---|---|---|
| Our model, Evo 2 only | 88 (0.29) | 47 (0.002) | 96 (0.88) | 52 (0.004) | 2 of 3 |
| Our model, all inputs | 90 (0.45) | 46 (0.002) | 99 (0.98) | 51 (0.003) | 2 of 3 |
| EVEE | 89 | 49 | 95 | 57 | 2 of 3 |
| AlphaMissense | 61 | 53 | 71 | 45 | 3 of 3 |
| CADD | 58 | 68 | 97 | 74 | 1 of 3 |
| REVEL | 45 | 27 | 97 | 89 | 1 of 3 |
| PolyPhen-2 | 49 | 50 | 96 | 52 | 1 of 3 |
| SIFT | 87 | 60 | 89 | 52 | 3 of 3 |

Percentile, with our model's 0-1 score in brackets. ClinVar labels: R377W likely benign, R507H
conflicting, R982C and K794R VUS.

Reading: our model flags R982C (score 0.88) and ranks R377W in the top 12%, but scores R507H, the most
common early-onset FAN1 variant (18 carriers in the paper), as harmless (0.002, tied with K794R). At a
0.5 cutoff it calls only R982C damaging, although the lab found all four had reduced activity.
ClinVar calls R377W likely benign despite its lost nuclease activity and early-onset link, which
shows again that ClinVar labels do not capture HD relevance. Four variants is an anecdote, not a
statistical test, and the six were chosen in the paper because prediction tools flagged them.

## Why the models miss FAN1 R507H, run Dec 9 2026

`python r507h_check.py` -> `outputs/r507h_check.txt` (needs `pip install gemmi biopython`; structures kept in `data/9EOA.cif`, `data/9GY0.cif`).

**Where it sits.** R507 is in a flexible loop of FAN1's SAP region, not in the DNA-binding surface or the
nuclease site (Nature Communications 2025, doi 10.1038/s41467-025-59324-x). Our measurement of the
cryo-EM structures: in normal FAN1 + PCNA + DNA (PDB 9EOA), R507 touches PCNA Asp232 at 2.8 A, sits 24 A
from DNA and 69 A from the nuclease site (Asp960). In the R507H structure (9GY0) that contact is gone
(12.7 A). In a FAN1 + DNA structure without PCNA (9EO1), residue 507 is not modeled (too flexible).
The paper reports PCNA binding FAN1-DNA about half as tightly (Kd 1.6 vs 3.0 uM) and PCNA no longer
activating FAN1 on CAG extrusion DNA; earlier tests without PCNA found no DNA-binding or nuclease defect.

| Variant | Species keeping the residue (of 10) | BLOSUM62 | gnomAD AF | Our percentile |
|---|---|---|---|---|
| R377W | 10 | -3 | 0.62% | 88 |
| R507H | 8 (cow, dog: P) | 0 | 0.92% | 47 |
| R982C | 9 (cow: E) | -3 | 0.002% | 96 |
| K794R | 10 | +2 | 0.04% | 52 |

**Why the models miss it.** (1) The damage is to a partner contact (PCNA), which sequence- and
fold-based predictors do not model. (2) The position is less conserved (cow and dog carry proline), and
the tools our model learns from lean on conservation. (3) Arg -> His looks mild in substitution tables
(BLOSUM62 0), though His is mostly uncharged at body pH and cannot keep the salt bridge. (4) It is
fairly common (0.9%) and only matters in people with an HD expansion, so selection barely acts on it;
frequency alone does not explain the miss, since R377W (0.6%) is still flagged. Ortholog sequences
for cow, dog and others are unreviewed UniProt entries.

## Other model types vs LightGBM, run Dec 9 2026

`python compare_architectures.py` (about 6 minutes on 2 cores) and `python mlp_retry.py` ->
`outputs/architecture_comparison.csv`, `outputs/mlp_retry.csv`. Same test as Fig 2: leave-one-gene-out
on missense, pooled over the 304 variants every tool scored. "vs LightGBM" = paired bootstrap 95% range
of the AUROC difference; a range that crosses 0 is a tie.

| Model (Evo 2-only features) | AUROC | Accuracy | vs LightGBM |
|---|---|---|---|
| LightGBM (current) | 0.985 | 90.1% | - |
| LightGBM, tuned by inner CV | 0.982 | 89.1% | tie (-0.007 to 0.000) |
| Random forest | 0.985 | 93.4% | tie (-0.004 to +0.006) |
| Logistic regression | 0.930 | 74.3% | worse |
| Neural network (best of 4 MLP settings: 32 units, strong regularization) | 0.921 | 68.4% | worse |
| SVM (RBF kernel) | 0.903 | 81.6% | worse |

With all inputs: LightGBM 0.992 (96.1%), tuned 0.993, random forest 0.993 (95.7%), logistic 0.968,
best MLP 0.966, SVM 0.916. The first MLP try (early stopping) scored 0.45-0.60 because it stopped
before learning; it is not a fair result and is kept only in `mlp_retry.csv`.

Why: there are only 448 labeled missense variants, so each round trains on 233-425 examples with about
365 features. Tree ensembles handle that well (no scaling, missing values, feature interactions); neural
networks overfit, and the more regularized the MLP, the better it did. The scores are already near the
ceiling (EVEE 0.996), so the gains left are in the inputs and labels, not the model type.
