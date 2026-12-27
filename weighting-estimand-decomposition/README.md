# Which validation error population? Row, recipe, and recorded-age weighting

This retrospective methodology extension of the [parent benchmark audit](../README.md) reweights the **same immutable original Linux out-of-fold prediction errors**. The parent reports micro and recipe-macro MAE; this analysis adds the hierarchical equal-recorded-age estimand and exactly decomposes why the matched split contrast changes across these weighting choices. There is no model refit, new split, tuning, engineering application or fresh independent evaluation. Published prior aggregate outcomes are already known; this is retrospective methodology, not confirmatory research.

The original fixed benchmark includes 1,030 source records, 428 recorded material-quantity keys (seven values rounded at the parent's recorded .001 precision) and 996 recorded recipe-plus-age keys. These are **recorded keys**, not verified physical specimens, batches, sites or chemically independent groups. The age input is considered only as a recorded grouping label. No specific input values, age values, group identifiers or predictions are included in the extension.

## The three finite-sample estimands

Average each record's absolute error equally across the three original repeats. Then:

1. **Row micro:** assign equal weight to each recorded row.
2. **Recipe macro:** assign equal weight to each recorded recipe key, then equal weight to the records inside it.
3. **Recipe-age macro:** assign equal weight to each recorded recipe key, then equal weight to each distinct recorded age within that key, then equal weight to records at that age. This is not elapsed-time weighting or an assertion that physical groups are equally likely.

They target different finite populations; none is automatically the correct one for a particular real application. The models, predictions, labels and splits are unchanged.

## Results: matched split contrast

Positive difference means that the named grouped validation protocol reports greater MAE than the original random-row protocol under that weighting (MPa). The table includes all four fixed models, both contrasts and all three estimands; values rounded for display, original exact rational outputs provided.

| Contrast | Model | Row micro | Recipe macro | Recipe-age macro | Micro minus recipe macro |
|---|---|---:|---:|---:|---:|
| Full-input minus row | Training mean | +.0115 | +.0100 | +.0101 | +.0015 |
| Full-input minus row | Ridge | +.0108 | −.0012 | −.0011 | +.0119 |
| Full-input minus row | KNN | +.5244 | +.2053 | +.2054 | +.3191 |
| Full-input minus row | HGB | +.0426 | −.0212 | −.0216 | +.0638 |
| Recipe minus row | Training mean | +.0391 | +.0303 | +.0303 | +.0087 |
| Recipe minus row | Ridge | +.0257 | −.0080 | −.0081 | +.0336 |
| Recipe minus row | KNN | +.4233 | +.1209 | +.1210 | +.3023 |
| Recipe minus row | HGB | +1.1305 | +.5650 | +.5648 | +.5655 |

In the HGB recipe-vs-row comparison, equal recipe weighting yields approximately half the row-micro contrast. The nested equal-age contrast changes only slightly from recipe weighting on these particular recorded keys. For example, HGB recipe-grouped absolute MAE is 4.2214 row-micro, 3.9422 recipe-macro and 3.9431 recipe-age-macro, versus 3.0909, 3.3772 and 3.3783 under row partitions. This is a change in weighting, not an improvement to the underlying model. Small signed contrasts for ridge and full-input HGB also reverse direction under equal recipe weighting; these tiny descriptive values are not inferential evidence of superiority or equivalence.

KNN recipe-vs-row illustrates a different aggregation issue: 194 recorded recipe keys have a positive group mean error contrast and 234 have a negative one, despite positive micro and macro average contrasts. Count of group-level contrast directions and average magnitude are different summaries. No significance inference is attached to either.

### Exact decomposition by group multiplicity

Let `n_g` be recipe g's number of rows, `d_g` its matched per-record mean absolute-error contrast averaged across repeats, `N` the total rows and `G` the number of recipe keys. The micro-minus-macro contrast is exactly

`Cov_pop(n_g, d_g) / mean(n_g) = sum_g (n_g/N − 1/G) d_g`,

with population covariance and mean defined equally over recorded recipe keys. This identity separates the reweighting effect without introducing an independent-trial or causal assumption. For the HGB recipe-vs-row contrast:

| Recipe rows stratum | Recipe keys | Records | Conditional recipe-macro contrast | Additive contribution to micro−macro |
|---|---:|---:|---:|---:|
| 1 | 246 | 246 | +.0829 | −.0278 |
| 2–3 | 49 | 106 | +.5515 | −.0054 |
| 4–7 | 128 | 619 | +1.4053 | +.4666 |
| 8+ | 5 | 59 | +2.9065 | +.1321 |

The exact four contributions add to +.5655 MPa (display rounding may differ). In this fixed data set, larger recorded groups contribute much of the discrepancy between the two weighting estimands. The 8+ stratum includes only five recorded keys; no population generalization or causal attribution to group size or overlap is supported. All 32 prespecified model/contrast/stratum rows, conditional micro/recipe/age estimates, contrast directions and additive contributions are available in [multiplicity strata](results/multiplicity_strata.csv). No individual group values or identifiers are emitted.

## Reproduce using the exact original Linux reference

Source: Yeh, I. (1998), *Concrete Compressive Strength*, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength), DOI [10.24432/C5PK67](https://doi.org/10.24432/C5PK67), source CC BY 4.0. This analysis uses the existing pinned archive and original workbook exactly. The original [parent protocol](../PROTOCOL.md) and [replay hashes](../REPLAY_HASHES.txt) are unchanged. Original raw source and row-level OOF tables are deliberately not distributed.

From a checkout preserving original source at parent baseline `2b4e1c1d1470d4dc01430f83526a1f670bb51022`, in the original Python 3.12 Linux pinned environment (`requirements.txt` in parent), obtain the source with original `fetch.py` if needed. Generate the exact original OOF input privately with the original runner (or use the already regenerated Linux-reference file). For example from the parent checkout:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python fetch.py
python study.py data/source.zip replay/original-linux
# Keep the generated row-level OOF file private; the extension checks its exact hash.
cd weighting-estimand-decomposition
python -m unittest -v
python study.py --source ../data/source.zip --predictions ../replay/original-linux/predictions.csv --out fresh-results
python audit.py --source ../data/source.zip --predictions ../replay/original-linux/predictions.csv --out fresh-results
diff -qr results fresh-results
```

The original Linux-reference OOF SHA256 must be `d63d74a13386d7ca9c56e80dd274783545c5fd47e7a3ac7472b292163c2d5bae`. The source ZIP, XLS and archived aggregate metrics fingerprints are also required. The parent [portable replay documentation](../PORTABLE-REPLAY.md) explicitly records that Mac-generated OOF files can be locally repeatable but do not match the historical Linux digest. This exact retrospective extension refuses a nonmatching input file rather than treating a platform-refitted model as the same archived data. A Mac can run mathematical controls and, if it has the exact archived file, the analysis; an independent Mac refit with different bytes is a separate study and is not claimed here. No path is provided to weaken the historical hash requirement.

The original archived decimal prediction/actual strings are interpreted exactly as rational numbers; they represent those saved values, not unrounded model internals. Independent `audit.py` uses raw xlrd with Decimal half-even grouping and verifies the original NumPy grouping partition, then forms direct per-record/repeat weights and sums exact errors. It independently reconstructs all 45 fold complements and overlap flags, verifies 9,270 archived OOF rows, 37,080 model errors, twelve estimand rows, eight exact covariance identities and 32 multiplicity rows. Twenty-four prior micro/macro MAEs match published aggregates within 1e-12, accounting for their floating-point representation. Six mathematical unit tests passed, and two complete exact-input calculations produced byte-identical output.

Only [absolute estimands](results/error_estimands.csv), [contrast decomposition](results/contrast_decomposition.csv), [fixed size strata](results/multiplicity_strata.csv) and [coverage/fingerprints](results/coverage.json) are distributed. No raw input, raw model predictions, individual record or recipe results, or physical/commercial data are emitted. Existing source rights and repository provenance remain unchanged; no new license grant. Prepared with automated development assistance. This is retrospective methodological evidence, not actual strength prediction, material design, structural assessment, safety certification, Indian construction guidance, peer review or causal inference.
