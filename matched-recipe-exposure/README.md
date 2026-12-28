# Matched exposure to recorded material recipes

The original concrete-strength grouped-validation audit compares validation protocols that also differ in held-out rows and training size. This follow-up asks a narrower retrospective data-science question: with identical held-out ages and equal training-set sizes, how does including one different-age observation from the same recorded recipe affect predictions?

## Findings

Across three fixed split seeds, 182 multi-age recorded recipes give 546 seed-recipe records and 568 held-out row events. Fifteen matched fold comparisons use 747–813 training observations per arm. Four models, three arms and 568 test-row events yield 6,816 held-out predictions. Primary outcome: mean absolute error (MAE, MPa) calculated within each seed-recipe record and averaged with equal record weight.

| Model | Disjoint A | Disjoint B | One sibling exposed | Exposed minus mean disjoint | Folds with lower exposed error |
|---|---:|---:|---:|---:|---:|
| Mean | 14.1863 | 14.1931 | 14.1581 | −0.0316 | 13/15 (one tie) |
| Ridge | 8.0789 | 8.1012 | 8.0490 | −0.0411 | 12/15 |
| Five-nearest neighbors | 5.8152 | 5.7777 | 6.1980 | +0.4015 | 4/15 |
| Histogram gradient boosting | 4.2690 | 4.2813 | 3.3408 | −0.9343 | 15/15 |

HGB's matched group-macro MAE is 21.9% lower with one different-age observation, and its contrast is negative for each fixed seed (−0.8505, −0.8988, −1.0537 MPa). The same contrast is positive for KNN on every seed (+0.4939, +0.4958, +0.2149 MPa), although its row-level RMSE is lower with exposure (8.2772 versus 8.4311/8.3850 in the two disjoint arms). This unfavorable MAE result is important: access to a neighboring recipe-age observation does not guarantee improvement for every model or loss function. HGB's exposure contrast is negative for 134 of 182 recipe averages, positive for 48. KNN's is negative for 77, positive for 105. The two disjoint arms provide a same-training-size sampling control; their difference is −0.0123 MPa for HGB and +0.0375 MPa for KNN.

## Design, interpretation and limits

The [frozen protocol](PROTOCOL.md) uses all 1,030 historical measurements from the existing UCI dataset, 182 eligible multi-age recipe keys, three SHA-256-ranked deterministic splits, no target-dependent selection and the parent's unchanged model hyperparameters. Each held-out recipe contributes all rows at one selected age as tests. Only the exposed arm receives one observation from that recipe at a different age. All three arms share the same background core and each adds the same number of rows; disjoint A/B add separate randomly ranked background rows. Exact recipe-age keys are excluded from training in every arm. Test rows and training counts match across arms.

This answers a specific equal-size replacement contrast, not a causal estimate of overlap or a general claim about real-world data leakage. The background composition differs between arms. Recorded recipe keys are not proven physical batches; measurement ages, repeated source observations and near-identical compositions remain limitations. Three seeds reuse the same source and are not independent experimental replicates. Models are not optimized or compared as a universal ranking. No structural, safety, material design, certification, Indian-site or prospective prediction recommendation.

## Reproduce locally

Source: Yeh, I. (1998), [Concrete Compressive Strength, UCI](https://doi.org/10.24432/C5PK67), CC BY 4.0 as documented by [the parent project](../ATTRIBUTION.md). Existing repository terms unchanged. Install parent pinned dependencies in an isolated environment; use its fetch script and verified source ZIP. From this directory:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python study.py --source ../data/source.zip --out fresh-results.json --details /tmp/matched-details.json
python audit.py --source ../data/source.zip --details /tmp/matched-details.json --results fresh-results.json
MATCHED_CONCRETE_SOURCE=../data/source.zip MATCHED_CONCRETE_DETAILS=/tmp/matched-details.json python -m unittest -v
cmp results.json fresh-results.json
```

The Linux CPU environment (Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0, xlrd 2.0.1) reproduced aggregate and private prediction details byte-for-byte on two final runs. Independent audit reads the XLS through xlrd, rebuilds all 15 splits and verifies target alignment and every prediction key, exact training-count and recipe/age disjointness, Decimal metric calculations and exact-rational win counts. Seven tests passed, including corruption/omission controls. Win/tie classification was refined after the first audit to use exact rational arithmetic over represented predictions rather than relying on floating-point near-zero subtraction; this leaves the frozen split/model protocol and aggregate estimates unchanged. No Mac replay yet. Only aggregate JSON, scripts and protocol are distributed; detailed row-level predictions, manifests, raw data and fitted models stay local. Prepared with automated development assistance; not peer reviewed.
