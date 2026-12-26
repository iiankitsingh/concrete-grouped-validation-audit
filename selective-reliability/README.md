# Selective-risk audit on unseen recorded recipe groups
Prepared for Ankit Singh with automated development assistance. Extension to the existing grouped-validation study on UCI Concrete Compressive Strength. This is a retrospective machine-learning benchmark reliability study, **not** concrete mix design, material dosing, actual strength prediction guidance, structural assessment, safety certification, or engineering decision support. No guidance about physical material use or whether a structure is safe is provided.

## Question
Can inexpensive prediction-time scores identify test groups with larger benchmark prediction error, when entire recorded material-recipe keys are held out? We compare two fixed group-level scores: distance to the nearest standardized fit-set material-quantity key and mean absolute disagreement between fixed histogram gradient boosting (the primary predictor) and distance-weighted k-nearest-neighbor predictions. Calibration sets, fits, and test sets are recipe-disjoint. A recipe key is the seven recorded material-quantity inputs rounded to 0.001, not an established true physical batch. Score thresholds set only on calibration groups, not test errors.

Three fixed seed repetitions, each with five group-disjoint test folds, 428 recipe groups / 1,030 original workbook rows, and an inner group-disjoint calibration partition. Every test group evaluated once per seed. Retrospective scores on a group use all its recorded feature rows (including age) but no test outcome.

## Results
The HGB primary predictor's full-test group-macro MAE is 4.224 MPa (1,284 group observations across three folds-of-five repetitions, not independent groups). At fixed calibration target 80% acceptance:

| Method | Test groups retained | Retained group MAE | Matched random-retention expected MAE | Rejected group MAE |
|---|---:|---:|---:|---:|
| Minimum recipe distance | 1,016 / 1,284 (79.13%) | 3.394 | 4.212 | 7.369 |
| HGB–kNN disagreement | 1,021 / 1,284 (79.52%) | 3.724 | 4.212 | 6.162 |

The distance score reduces retained-group mean error relative to expected random retention of the same number of groups by 19.42%; disagreement reduces it 11.59%. Random expectation is computed within each test fold and aggregated by actual accepted counts, not a random draw or external baseline. Test outcomes are not used for the retention decision. The recipe-distance score rejects 137 of 330 fold-defined top-quartile-error group records (41.5% recall, 51.1% precision among all rejected); disagreement rejects 123/330 (37.3% recall, 46.8% precision). High-error groups can remain accepted. The oracle in risk.csv uses known test outcomes only as a clearly nondeployable lower bound.

Other predetermined acceptance thresholds:

| Calibration target | Distance achieved / retained MAE | Disagreement achieved / retained MAE |
|---|---:|---:|
| 50% | 49.14% / 2.635 | 49.53% / 3.030 |
| 70% | 70.87% / 3.235 | 70.09% / 3.527 |
| 80% | 79.13% / 3.394 | 79.52% / 3.724 |
| 90% | 89.33% / 3.660 | 89.95% / 3.924 |
| 100% | 100% / 4.224 | 100% / 4.224 |

At nominal 80%, distance retained MAE vs within-fold matched random expectation is 3.242 vs 4.107 (seed 17), 3.514 vs 4.287 (seed 41), and 3.427 vs 4.241 (seed 83); all three repetitions have the same descriptive direction. The mean across 15 test-fold Spearman associations (score vs group MAE) is 0.487 for distance and 0.462 for disagreement. These ranks are diagnostic, not independent statistical tests. The empirical gap cannot establish prospective or real-world behavior, guarantees of low error, safety thresholds, or strength assessment.

## Verification
Independent Apple M1 replay passed all six tests and the 6,121-row/2,574-group/150-risk-record audit. All distance risk records and both methods’ pooled 80% acceptance/error results matched exactly. Some secondary disagreement thresholds and errors differed; separate Mac aggregate tables document this platform sensitivity. No claim of byte-identical cross-platform prediction fields.
Frozen protocol SHA256 fc76b09ca186a3104ccf2b522727601fc1bd911647d52df61f4fc644b79196e1. Exact unmodified UCI ZIP SHA256 dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7.
Python 3.12.16, versions pinned in requirements.txt. CPU-only fixed model fits, one thread. 6 unit tests pass. Full output replay byte-identical across membership, row predictions, group scores, risk, and correlation tables. Independent xlrd/Decimal/standard-library audit independently reconstructs group keys, split memberships, every group distance, disagreement, error, calibrated threshold and risk summary: 6,121 calibration/test row prediction records (3,090 test), 2,574 group distance/score/MAE records, all 150 risk rows. No fit-cal-test group overlap, every group held out once per seed. Model fits replayed byte-identically on the reference Linux environment; mathematical audit of metrics is separate from model implementation.
Reproduce:
```
(cd .. && python fetch.py)
mkdir -p data
cp ../data/source.zip data/source.zip
python -m unittest -v
python study.py
python audit.py
sha256sum -c replay.sha256
```

The original source ZIP and detailed membership, row prediction and group-score files are not redistributed. The published tables are aggregate risk and correlations; detailed outputs can be generated locally in the following reproduction. Outputs: membership.csv (fit/cal/test IDs); predictions.csv (calibration/test row predictions); group_scores.csv (group scores and errors); risk.csv (per-fold thresholds, accepted/rejected error sums, expected random and oracle sums, top-quartile rejection counts); correlations.csv. Aggregate results are descriptive, repeated splits reuse observations, and calibration acceptance is only an empirical score quantile, not an interval guarantee. A recorded feature-space distance is not a material similarity certification. No deployments, external validation, or novel-model claims.

Source: Yeh, I. (1998). Concrete Compressive Strength [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67 . CC BY4.0 dataset, source attribution in ATTRIBUTION.md. No new data license is assigned. No new code license is assigned.
