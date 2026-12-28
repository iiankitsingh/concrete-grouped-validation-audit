# When random row validation sees the same concrete-material recipe

A retrospective validation-protocol audit prepared for Ankit Singh with automated development assistance. This is a machine-learning benchmark study, **not** concrete design, mix selection, test certification, structural assessment, actual strength prediction guidance, or engineering decision support.

## Finding

For the fixed histogram gradient boosting model, random row-held-out CV yields pooled MAE 3.091 MPa; grouping held-out examples by recorded material recipe raises it to 4.221 MPa (+1.131 MPa; +36.6%). On the same target rows, grouping only by exact full input vector (including age) gives 3.134 MPa, just +0.043 MPa versus random row partition. Thus merely eliminating identical input overlap is not enough to evaluate unseen-recipe performance on this particular benchmark.

The source has 1,030 records and 428 rounded material-quantity recipe keys (seven inputs excluding age). 784 records belong to a repeated recipe, 182 recipes appear at multiple recorded ages, and the largest recipe has 20 rows. There are 996 full-input keys after including age; 53 records belong to repeated full-input keys. 25 records are exact copies of earlier records across all fields, and 9 repeated-input key groups contain differing target strengths. These may be repeated experiments; source does not establish whether they are duplicate records or measurements of different specimens.

In random row CV, 74.11% of test rows have at least one training record with their same recipe key; 4.72% have a full-input key overlap. Full-input group CV eliminates that latter overlap but leaves 74.53% recipe overlap. Recipe grouping eliminates both by construction. This is overlap across an evaluation partition, not evidence that original research or a real deployed process used leaked outcomes.

## Matched out-of-fold evaluation

Three pre-specified seeds; each uses 5 folds and scores every source row exactly once. The same 3,090 test outcomes are compared under each splitting protocol. All models and features are fixed before fitting, with no post-hoc tuning. Four models are compared.

| Model | Random row MAE / RMSE | Full-input group MAE / RMSE | Recipe group MAE / RMSE |
|---|---:|---:|---:|
| Training mean | 13.469 / 16.718 | 13.481 / 16.729 | 13.508 / 16.769 |
| Scaled ridge | 8.377 / 10.528 | 8.388 / 10.548 | 8.403 / 10.601 |
| Scaled 5-nearest neighbors | 5.609 / 7.868 | 6.133 / 8.421 | 6.032 / 8.466 |
| Histogram gradient boosting | 3.091 / 4.460 | 3.134 / 4.463 | 4.221 / 5.888 |

All errors in MPa (lower better). The recipe-group model errors evaluate recorded material-quantity keys absent from the fold's training rows, not unseen physical mixes of verified batch origin or new buildings. The fixed HGB model is most accurate among these tested models for each split; no future choice is established.

For the HGB model, the MAE comparison remains in the same direction in all three repetitions:

| Seed | Row | Input group | Recipe group |
|---|---:|---:|---:|
| 17 | 3.103 | 3.031 | 4.308 |
| 41 | 3.085 | 3.248 | 4.203 |
| 83 | 3.085 | 3.122 | 4.153 |

If 25 exact full-row copies are removed, the single pre-specified sensitivity repetition (seed 17, 1,005 distinct full rows) gives HGB MAE 3.220, 3.087 and 4.253 MPa for the respective protocols. Thus exact duplicate rows alone do not explain the recipe-grouped error increase. The random-row result in the sensitivity should be compared only within the same 1,005 rows, not directly with the pooled original result.

Per-recipe macro MAE (equal weight per recipe key) for HGB is 3.377, 3.356, and 3.942 MPa, respectively. Recipe clusters with many rows therefore contribute to the pooled difference, but equal weighting does not remove it.

### Conditional paired uncertainty

The primary contrast is recipe group minus random row MAE. Cluster bootstrap of paired absolute-error differences over 428 recipe keys, preserving within-recipe rows and all three repeats, gives descriptive 95% percentile ranges (2,000 draws).

| Model | Full-input minus row | Recipe minus row |
|---|---|---|
| Mean | +0.012 [−0.004,+0.027] | +0.039 [+0.013,+0.065] |
| Ridge | +0.011 [−0.019,+0.040] | +0.026 [−0.019,+0.074] |
| 5-nearest neighbors | +0.524 [+0.043,+1.107] | +0.423 [−0.158,+1.113] |
| HGB | +0.043 [−0.052,+0.138] | +1.131 [+0.868,+1.395] |

The KNN ordering is not monotone: the full-input-grouped MAE exceeds recipe-grouped MAE in this sample and the paired recipe contrast crosses zero. Ridge's relative difference is very small. Group splitting also changes training sample sizes and composition (row folds all 206 held-out rows; input-group folds range 202–214, recipe-group 186–224), so these contrasts cannot isolate the causal effect of overlap. They describe the performance difference between fixed validation schemes.

The paired cluster ranges do not account for model refitting variability across alternative data, long-range group similarity, or external-site transfer. Multiple repeats share source data and must not be interpreted as independent experiments or confirmatory significance claims.

## Data, method and reproducibility

Yeh, I. (1998). *Concrete Compressive Strength*. UCI Machine Learning Repository. DOI [10.24432/C5PK67](https://doi.org/10.24432/C5PK67). [Official dataset page](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength); source license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 1,030 real historical measurements with eight numeric inputs and one numeric measured target. The exact material quantities and fitted models are not redistributed here. Official archive SHA256 dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7; unmodified XLS SHA256 710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4.

Recipe keys are the seven reported material quantities rounded to 0.001 kg/m³ to canonicalize storage representation, without age. Full-input keys add recorded age. Distinct keys are **not** proven distinct physical batches or chemically independent recipes; near-identical mixtures can still be in separate folds. This dataset does not report actual project/site, batch IDs, certification specimens, engineering standards, uncertainty, or local construction context.

Five-fold shuffled KFold for row partitions, five-fold shuffled GroupKFold for grouped partitions with seeds 17, 41, 83. Scaling in ridge and KNN is fit from training rows only. HGB hyperparameters, preprocessing, duplicate handling and bootstrap were frozen before downloading the source (protocol SHA256 bfbad43e62685d9b08fcef8671b48e5a01cef08a549e677c0bcf78e14fcc5b12). All predictions are out of fold; the point is validation behavior, not model optimization.

Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0, xlrd 2.0.1 on Linux CPU. Install the pinned requirements in an isolated environment, run:

    python fetch.py
    sh run.sh

For a non-destructive portable replay that leaves archived results unchanged and separates local repeatability from historical Linux hash identity, see [optional portable replay](PORTABLE-REPLAY.md).

The fetcher pins the official archive digest. Five independent tests read the raw XLS separately with xlrd and confirm the file digests and row/group counts; verify all test-row coverage and partition-wise group disjointness; reconstruct training complements from saved fold IDs and refit all 60 model×fold cases for the first seed; independently recompute pooled/repeat/sensitivity metrics and the 16 bootstrap endpoints. The two complete runs produced byte-identical metrics and OOF prediction tables. Only aggregate metrics are shipped; row-level predictions and raw XLS are generated locally and excluded by .gitignore. Expected digests of generated outputs are listed in REPLAY_HASHES.txt. No pretrained artifacts or deployment code.

### Optional complete saved-aggregate verification

For a complete original-format **local** report (source ZIP, both prediction CSVs and aggregate metrics JSON), verify its fixed protocol coverage and aggregate arithmetic without refitting the models or rewriting any file. For example, after an existing [portable replay](PORTABLE-REPLAY.md) in `replay/local`:

```sh
python verify_saved_aggregate.py data/source.zip replay/local/run1
CONCRETE_SOURCE_ZIP=data/source.zip CONCRETE_SAVED_RESULTS=replay/local/run1 python -m unittest -v test_verify_saved_aggregate.py
```

Use the actual existing local paths. This does not download any source data; the source ZIP, XLS and frozen protocol hashes must match exactly. It independently checks 1,030 source rows, first-copy deduplication to 1,005 source rows, 9,270 primary and 3,015 dedup prediction-key rows, all 60 fold keys and train/test counts, target alignment, grouped disjointness and overlap metadata. It requires exact complete seed/protocol/model/field keys and recomputes all 60 aggregate model metric groups (including the original per-repeat and dedup reports), overlap fractions and distinct fold-size sets, eight bootstrap cluster counts and point differences, and 16 percentile endpoints from local saved predictions. Counts and keys are exact; aggregate floating values use relative tolerance 1e-12 and absolute tolerance 1e-10. The fixed engine version descriptors are checked. Only `xlrd` is needed for the verifier; it does not import the model libraries or perform a model fit. Two small independent synthetic controls and sixteen local-report controls pass when the above environment variables are supplied; the local-report group is explicitly skipped if the inputs are not supplied. All test copies are temporary and local.

This supplements, but does not replace, the original audit and portable replay. It checks saved evidence consistency, not exact splitter regeneration, fitted-model provenance, Linux historical byte identity or equivalence of Mac refits. The original `REPLAY_HASHES.txt` and portable replay still record historical digests separately. The frozen metrics and original scripts remain unchanged. No raw or generated prediction records are published.

This study is a retrospective illustration on a single historical research benchmark. No novelty, Indian context, mix design/certification, causal, prospective, safety or deployment claim. No separate code license assigned by this report.

## Follow-up: equal-size matched recipe exposure

[Matched recipe-exposure audit](matched-recipe-exposure/README.md) compares 6,816 held-out predictions with identical test ages and matched training counts. HGB recipe-macro MAE is 3.341 versus 4.275 MPa average disjoint; KNN MAE increases, so exposure is not universally beneficial. Seven tests, independent split and aggregate audit, and two byte-identical Linux replays. Aggregate-only retrospective benchmark, not engineering guidance.

## Follow-up: selective reliability on unseen recorded recipe groups

[Selective-risk benchmark audit](selective-reliability/README.md) evaluates calibration-only score thresholds across 1,284 held-out group records. At a fixed 80% calibration target, nearest recorded recipe-key distance retained 79.13% and reduced retained group-macro HGB MAE to 3.394 MPa versus 4.212 matched random-retention expectation. Independent six-test audit and Mac primary results passed; secondary disagreement platform differences documented. Aggregate-only publication; no material design, structural safety, or prospective engineering decision support.

## Follow-up: weighting estimands and multiplicity decomposition

[Retrospective weighting estimands](weighting-estimand-decomposition/README.md) reanalyzes the exact immutable Linux OOF reference: row-micro, recipe-macro and nested recorded-age-macro. The HGB recipe-minus-row contrast is +1.1305 micro, +.5650 recipe-macro and +.5648 nested-age; exact covariance decomposition shows how group sizes contribute to the difference. All models and fixed contrasts reported, including direction reversals; six tests, independent exact row-weight audit and byte-identical cloud replay. No model refit, raw outputs, physical engineering or causal claim. Exact Linux archive required.

## Follow-up: row versus whole-recipe interval calibration

[Groupwise calibration audit](groupwise-conformal-intervals/README.md): 37,080 matched interval evaluations; at nominal 90% HGB whole-recipe coverage rose from 85.12% to 91.67%, with 22.2% wider group-average intervals. Six tests and byte-identical Mac replay; aggregate-only historical ML evaluation, not engineering guidance.
