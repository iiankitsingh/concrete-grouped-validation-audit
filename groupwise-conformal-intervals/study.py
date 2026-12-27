"""Compare row and recipe-max residual calibration on matched test partitions."""
from __future__ import annotations
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import load, keys, group_ids, model  # noqa: E402

LEVELS = (Fraction(4, 5), Fraction(9, 10), Fraction(19, 20))
SEEDS = (17, 41, 83)
MODELS = ("hgb", "ridge")
STRATA = ("1", "2-4", "5+")


def conformal_cutoff(scores, level):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) == 0 or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("scores must be a nonempty vector of finite nonnegative residuals")
    if not 0 < level < 1:
        raise ValueError("level must be between zero and one")
    rank = math.ceil((len(scores) + 1) * level)
    return float(np.sort(scores)[rank - 1]) if rank <= len(scores) else math.inf


def group_max(errors, groups):
    return np.array([np.max(errors[groups == group]) for group in np.unique(groups)])


def partition(d, g, seed):
    for fold, (pool, test) in enumerate(GroupKFold(5, shuffle=True, random_state=seed).split(d, groups=g)):
        poolg = np.unique(g[pool]); testg = np.unique(g[test])
        perm = np.random.default_rng(1000 * seed + fold).permutation(poolg)
        ncal = math.ceil(len(poolg) / 4)
        calg, fitg = perm[:ncal], perm[ncal:]
        fit = np.flatnonzero(np.isin(g, fitg)); cal = np.flatnonzero(np.isin(g, calg))
        assert len(fit) + len(cal) + len(test) == len(d)
        assert not (set(fitg) & set(calg) or set(fitg) & set(testg) or set(calg) & set(testg))
        yield fold, fit, cal, test


def stratum(n):
    return "1" if n == 1 else "2-4" if n <= 4 else "5+"


def counts(errors, groups, cutoff):
    hit = errors <= cutoff
    record = {"rows": len(hit), "row_hits": int(hit.sum()), "groups": 0, "group_fraction_sum": 0.0,
              "whole_group_hits": 0, "row_width_sum": float(2 * cutoff * len(hit)),
              "group_width_sum": 0.0, "strata": {s: {"groups": 0, "hits": 0} for s in STRATA}}
    group_fractions = []
    for group in np.unique(groups):
        a = hit[groups == group]; ok = int(a.all()); s = stratum(len(a))
        record["groups"] += 1; record["whole_group_hits"] += ok
        group_fractions.append(float(a.mean()))
        record["strata"][s]["groups"] += 1; record["strata"][s]["hits"] += ok
    record["group_fraction_sum"] = math.fsum(group_fractions)
    record["group_width_sum"] = float(2 * cutoff * record["groups"])
    return record


def aggregate(rs):
    n = sum(r["rows"] for r in rs); g = sum(r["groups"] for r in rs)
    strata = {}
    for s in STRATA:
        nn = sum(r["strata"][s]["groups"] for r in rs); h = sum(r["strata"][s]["hits"] for r in rs)
        strata[s] = {"groups": nn, "hits": h, "coverage": h/nn if nn else None}
    return {"rows": n, "groups": g, "row_coverage": sum(r["row_hits"] for r in rs)/n,
            "group_macro_row_coverage": math.fsum(r["group_fraction_sum"] for r in rs)/g,
            "whole_group_coverage": sum(r["whole_group_hits"] for r in rs)/g,
            "row_mean_width": math.fsum(r["row_width_sum"] for r in rs)/n,
            "group_mean_width": math.fsum(r["group_width_sum"] for r in rs)/g, "strata": strata}


def run(d):
    g = group_ids(keys(d)[0]); assert len(np.unique(g)) == 428
    records = []
    for seed in SEEDS:
        test_seen = []
        for fold, fit, cal, test in partition(d, g, seed):
            test_seen.extend(test.tolist())
            for name in MODELS:
                with threadpool_limits(limits=1):
                    estimator = model(name).fit(d[fit,:8], d[fit,8])
                    cal_e = np.abs(estimator.predict(d[cal,:8]) - d[cal,8])
                    te = np.abs(estimator.predict(d[test,:8]) - d[test,8])
                for method, scores in (("pooled-row", cal_e), ("recipe-max", group_max(cal_e,g[cal]))):
                    last = -1
                    for level in LEVELS:
                        cutoff = conformal_cutoff(scores, level)
                        assert np.isfinite(cutoff) and cutoff >= last
                        last = cutoff
                        records.append({"seed": seed, "fold": fold, "model": name, "method": method,
                                        "level": str(level), "n_cal_rows": len(cal), "n_cal_groups": len(np.unique(g[cal])),
                                        "n_fit_rows": len(fit), "n_fit_groups": len(np.unique(g[fit])), "n_scores": len(scores),
                                        "rank": math.ceil((len(scores)+1)*level), "cutoff": cutoff,
                                        **counts(te,g[test],cutoff)})
        assert sorted(test_seen) == list(range(len(d)))
    summary = {}
    for name in MODELS:
        for method in ("pooled-row", "recipe-max"):
            for level in LEVELS:
                these = [r for r in records if (r["model"], r["method"], r["level"]) == (name, method, str(level))]
                summary[f"{name}/{method}/{level}"] = {"pooled": aggregate(these), "by_seed": {
                    str(seed): aggregate([r for r in these if r["seed"] == seed]) for seed in SEEDS}}
    return {"protocol_sha256": hashlib.sha256(Path(__file__).with_name("PROTOCOL.md").read_bytes()).hexdigest(),
            "records": records, "summary": summary}


if __name__ == "__main__":
    d, raw = load(sys.argv[1]); results = run(d); results["raw_xls_sha256"] = raw
    import platform, sklearn, scipy, pandas, xlrd
    results["environment"] = {"python": platform.python_version(), "platform": platform.machine(),
        "numpy": np.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__,
        "pandas": pandas.__version__, "xlrd": xlrd.__version__}
    Path(sys.argv[2]).write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False)+"\n")
