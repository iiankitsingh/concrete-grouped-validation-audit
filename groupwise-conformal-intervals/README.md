# Row-level vs whole-recipe interval calibration

A retrospective statistical validation extension of the existing concrete-grouped benchmark, prepared with automated development assistance. **This is not a structural engineering, material design, safety, or construction decision tool.** The historical benchmark has no physical batch IDs, site identifiers or uncertainty certification; recipe keys are only the seven recorded quantities rounded as in the parent study.

## Results

For identical point-model predictions, calibrating on the maximum absolute residual within each held-out recipe group raises empirical simultaneous whole-group coverage, at a width cost. At nominal 90%, HGB pooled-row calibration gives 89.87% row coverage but only 85.12% of recipe groups have every recorded strength outcome inside the interval. Recipe-max calibration gives 94.85% row coverage and 91.67% whole-group coverage, with group-average full width increasing from 21.05 to 25.73 MPa (+22.2%). The analogous ridge whole-group coverage increases from 82.48% to 89.88%, with width 35.34 to 42.43 MPa. This is a comparison of empirical coverage, not a width-matched performance claim.

| Model | Nominal | Row calibration: row / whole group / width | Recipe-max: row / whole group / width |
|---|---:|---:|---:|
| HGB | 80% | 79.61% / 73.29% / 14.41 | 85.18% / 79.67% / 17.60 |
| HGB | 90% | 89.87% / 85.12% / 21.05 | 94.85% / 91.67% / 25.73 |
| HGB | 95% | 96.02% / 92.91% / 27.42 | 98.06% / 95.87% / 34.01 |
| Ridge | 80% | 78.58% / 68.46% / 26.07 | 87.44% / 79.60% / 33.13 |
| Ridge | 90% | 89.48% / 82.48% / 35.34 | 94.43% / 89.88% / 42.43 |
| Ridge | 95% | 94.30% / 89.64% / 42.19 | 97.70% / 95.33% / 51.40 |

Width is group-macro mean full interval width in the benchmark's recorded MPa units. Whole-group coverage does not imply conditional coverage: at 90%, among groups containing at least five recorded rows, HGB whole-group coverage is 67.72% for pooled-row and 82.46% for recipe-max; ridge is 54.74% and 69.82%. These strata contain 285 repeated group-evaluations (95 distinct keys). The fixed 80% target also falls slightly below nominal whole-group coverage for both group-max models. The complete aggregate table contains all nominal levels, all splits, all size strata, row and group weighting, calibration counts and exact finite-sample ranks.

## Method and evidence

The [frozen protocol](PROTOCOL.md) uses the parent study's exact recorded recipe definition, fixed HGB and ridge model definitions, 3 seeds × 5 outer group-disjoint folds with a disjoint inner calibration split. For calibration scores `r`, choose the `ceil((n+1)*coverage)`-th order statistic (conceptually infinite if rank exceeds `n`), then form closed symmetric intervals around fitted predictions. The group-max method uses exactly one maximum score per calibration recipe, not one maximum per row. No test target is involved in fitting or threshold selection.

Each method/model/level compares the same 3,090 test row events and 1,284 held-out group events (1,030 rows and 428 groups × three repeat partitions). Overall 37,080 interval evaluations and 15,408 group coverage events, not independent observations. The protocol is frozen before data fetch. The parent dataset is Yeh (1998), UCI Concrete Compressive Strength, DOI [10.24432/C5PK67](https://doi.org/10.24432/C5PK67), CC BY 4.0; archive hash pinned by parent `fetch.py`. Raw records, fitted model artifacts, and individual predictions are not published.

The dependent row residuals are not exchangeable units for a whole-recipe event. One score per group targets a different event under suitable group exchangeability assumptions, which are **not verified** by this historical dataset. Group size associations, repeated CV partitions and one historical corpus limit inference; no prospective guarantee, causality, novelty, external validity or real-world engineering advice.

## Reproduce

From the repository root, use the parent's pinned dependency list in an isolated Python 3.12 environment:

```sh
python -m pip install -r requirements.txt
python fetch.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python groupwise-conformal-intervals/study.py data/source.zip /tmp/groupwise-intervals.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python groupwise-conformal-intervals/test_study.py
```

Two complete executions on macOS arm64, Python 3.12.15, NumPy 2.3.5, scikit-learn 1.8.0 produced byte-identical aggregate JSON (`90e1744183855b04753b6704ce701f9ee431a306a9aff7ba16c4e9423b082410`). Six independent test groups passed, covering finite sample ranks including infinite cutoffs, invalid scores, inclusive coverage/unequal group sizes, data partition disjointness, all 180 fold summaries, and independent refits/reconstruction of calibration and test coverage in the first fold for both models. Cross-platform numerical equivalence has not been asserted. The results file includes the actual environment and source digests. No original study files or archived analyses are rewritten apart from the root README's new extension link.
