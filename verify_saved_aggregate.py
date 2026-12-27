"""Read-only fixed protocol audit of saved aggregate metrics and local evidence.

No model fitting or prediction generation. Only xlrd is needed for the pinned XLS.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
import zipfile

import xlrd

ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA = "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"
XLS_SHA = "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4"
PROTOCOL_SHA = "bfbad43e62685d9b08fcef8671b48e5a01cef08a549e677c0bcf78e14fcc5b12"
SEEDS = (17, 41, 83)
PROTOCOLS = ("row", "input", "recipe")
MODELS = ("mean", "ridge", "knn", "hgb")
FIELDS = ("row_id", "seed", "protocol", "fold", "n_train", "n_test", "recipe_seen", "input_seen", "actual", *MODELS)
VERSIONS = dict(numpy="2.3.5", pandas="2.2.3", scipy="1.17.0", sklearn="1.8.0", xlrd="2.0.1")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_source(path):
    require(sha(Path(path).read_bytes()) == ARCHIVE_SHA, "Original source archive hash mismatch")
    require(sha((ROOT / "PROTOCOL.md").read_bytes()) == PROTOCOL_SHA, "Original protocol hash mismatch")
    with zipfile.ZipFile(path) as archive:
        raw = archive.read("Concrete_Data.xls")
    require(sha(raw) == XLS_SHA, "Original XLS hash mismatch")
    sheet = xlrd.open_workbook(file_contents=raw).sheet_by_index(0)
    values = [tuple(float(x) for x in sheet.row_values(i)) for i in range(1, sheet.nrows)]
    require(len(values) == 1030 and all(len(row) == 9 and all(math.isfinite(x) for x in row) and row[7].is_integer() for row in values), "Source shape/value mismatch")
    return values


def source_metadata(values):
    recipes = [tuple(round(x, 3) for x in row[:7]) for row in values]
    inputs = [(*r, int(v[7])) for r, v in zip(recipes, values)]
    recipe_counts = Counter(recipes)
    input_counts = Counter(inputs)
    first = {}
    ages = defaultdict(set)
    targets = defaultdict(set)
    for i, (row, recipe, full) in enumerate(zip(values, recipes, inputs)):
        first.setdefault(row, i)
        ages[recipe].add(row[7])
        targets[full].add(row[8])
    dedup = set(first.values())
    metadata = dict(n_rows=len(values), recipe_groups=len(recipe_counts), full_input_groups=len(input_counts),
        exact_duplicate_copies=len(values)-len(first), rows_in_repeated_recipes=sum(n for n in recipe_counts.values() if n>1),
        rows_in_repeated_input_groups=sum(n for n in input_counts.values() if n>1),
        repeated_input_groups_with_different_targets=sum(len(v)>1 for v in targets.values()),
        recipes_measured_at_multiple_ages=sum(len(v)>1 for v in ages.values()), max_rows_per_recipe=max(recipe_counts.values()),
        dedup_rows=len(dedup))
    return recipes, inputs, dedup, metadata


def read_predictions(path, values, recipes, inputs, ids, seeds):
    groups = defaultdict(list)
    keys = set()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == list(FIELDS), f"Unexpected columns: {path.name}")
        for row in reader:
            require(None not in row and None not in row.values(), f"Incomplete row: {path.name}")
            for field in ("row_id", "seed", "fold", "n_train", "n_test", "recipe_seen", "input_seen"):
                row[field] = int(row[field])
            for field in ("actual", *MODELS):
                row[field] = float(row[field])
                require(math.isfinite(row[field]), f"Nonfinite value: {path.name}")
            i, seed, p, fold = (row[k] for k in ("row_id", "seed", "protocol", "fold"))
            require(i in ids and seed in seeds and p in PROTOCOLS and fold in range(5), f"Unexpected protocol row: {path.name}")
            key = (seed, p, i)
            require(key not in keys, f"Duplicate protocol row: {path.name}")
            keys.add(key)
            require(row["actual"] == values[i][8], f"Target disagrees with pinned source: {path.name}")
            groups[seed,p,fold].append(row)
    require(keys == set(product(seeds,PROTOCOLS,ids)), f"Incomplete protocol coverage: {path.name}")
    require(set(groups) == set(product(seeds,PROTOCOLS,range(5))), f"Missing fold: {path.name}")
    for (_,p,_), rows in groups.items():
        test = {row["row_id"] for row in rows}
        train = ids - test
        rt, ft = {recipes[i] for i in train}, {inputs[i] for i in train}
        for row in rows:
            i = row["row_id"]
            require(row["n_train"]==len(train) and row["n_test"]==len(test), f"Incorrect fold sizes: {path.name}")
            require(row["recipe_seen"]==int(recipes[i] in rt) and row["input_seen"]==int(inputs[i] in ft), f"Incorrect overlap metadata: {path.name}")
        if p=="recipe": require(not rt & {recipes[i] for i in test}, f"Recipe overlap in grouped fold: {path.name}")
        if p in ("input","recipe"): require(not ft & {inputs[i] for i in test}, f"Input overlap in grouped fold: {path.name}")
    return [r for group in groups.values() for r in group]


def keys(actual, expected, label):
    require(isinstance(actual, dict) and set(actual)==set(expected), f"Missing or unexpected {label} fields")


def exact(actual, expected, label):
    require(json.dumps(actual,sort_keys=True)==json.dumps(expected,sort_keys=True), f"Incorrect {label}")


def close(actual, expected, label):
    require(type(actual) in (int,float) and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-10), f"Numerical mismatch: {label}")


def check_group(report, records, recipes, label):
    keys(report, PROTOCOLS, label)
    for p in PROTOCOLS:
        rows = [r for r in records if r["protocol"]==p]
        pr = report[p]
        keys(pr, ("metrics","recipe_seen_fraction","full_input_seen_fraction","fold_test_sizes"), f"{label}/{p}")
        exact(pr["fold_test_sizes"],sorted({r["n_test"] for r in rows}),f"fold-test-size metadata: {label}/{p}")
        close(pr["recipe_seen_fraction"],sum(r["recipe_seen"] for r in rows)/len(rows),f"recipe overlap fraction: {label}/{p}")
        close(pr["full_input_seen_fraction"],sum(r["input_seen"] for r in rows)/len(rows),f"input overlap fraction: {label}/{p}")
        keys(pr["metrics"],MODELS,f"model metrics: {label}/{p}")
        for m in MODELS:
            metrics = pr["metrics"][m]
            keys(metrics,("n","mae","rmse","bias","recipe_macro_mae"),f"metric: {label}/{p}/{m}")
            error = [(r["row_id"],r[m]-r["actual"]) for r in rows]
            group = defaultdict(list)
            for i,e in error: group[recipes[i]].append(abs(e))
            n = len(error)
            want = dict(mae=math.fsum(abs(e) for _,e in error)/n, rmse=math.sqrt(math.fsum(e*e for _,e in error)/n),
                        bias=math.fsum(e for _,e in error)/n, recipe_macro_mae=math.fsum(math.fsum(v)/len(v) for v in group.values())/len(group))
            exact(metrics["n"],n,f"metric count: {label}/{p}/{m}")
            for k,v in want.items(): close(metrics[k],v,f"{label}/{p}/{m}/{k}")


def bootstrap(report, records, recipes):
    keys(report,("input","recipe"),"bootstrap protocol")
    index = {(r["seed"],r["row_id"],r["protocol"]):r for r in records}
    for p in ("input","recipe"):
        keys(report[p],MODELS,f"bootstrap models/{p}")
        for m in MODELS:
            saved = report[p][m]
            keys(saved,("difference","ci","recipe_clusters"),f"bootstrap metrics/{p}/{m}")
            groups = defaultdict(list)
            for seed,i,k in sorted(index):
                if k!="row": continue
                a,b = index[seed,i,"row"],index[seed,i,p]
                groups[recipes[i]].append(abs(b[m]-b["actual"])-abs(a[m]-a["actual"]))
            totals = [(len(v),math.fsum(v)) for v in groups.values()]
            exact(saved["recipe_clusters"],len(totals),f"bootstrap cluster count/{p}/{m}")
            close(saved["difference"],math.fsum(v for n,v in totals)/sum(n for n,v in totals),f"bootstrap difference/{p}/{m}")
            require(isinstance(saved["ci"],list) and len(saved["ci"])==2,f"Bootstrap CI length/{p}/{m}")
            rng=random.Random(824); draws=[]
            for _ in range(2000):
                picks=[totals[rng.randrange(len(totals))] for _ in totals]
                draws.append(math.fsum(v for n,v in picks)/sum(n for n,v in picks))
            draws.sort()
            for q,actual in zip((.025,.975),saved["ci"]):
                i=q*(len(draws)-1); lo=math.floor(i); hi=math.ceil(i)
                want=draws[lo]+(i-lo)*(draws[hi]-draws[lo])
                close(actual,want,f"bootstrap CI/{p}/{m}/{q}")


def verify(source, out):
    out=Path(out)
    values=load_source(source)
    recipes, inputs, dedup, expected=source_metadata(values)
    report=json.loads((out/"metrics.json").read_text(encoding="utf-8"))
    identity=dict(archive_sha256=ARCHIVE_SHA,raw_xls_sha256=XLS_SHA,protocol_sha256=PROTOCOL_SHA,**VERSIONS)
    keys(report,(*identity,*expected,"python","primary","repeat_metrics","dedup_sensitivity","bootstrap"),"report")
    for k,v in {**identity,**expected}.items(): exact(report[k],v,f"source/version metadata/{k}")
    require(isinstance(report["python"],str) and report["python"].startswith("3.12."), "Unexpected Python version metadata")
    base=read_predictions(out/"predictions.csv",values,recipes,inputs,set(range(len(values))),SEEDS)
    dedup_records=read_predictions(out/"dedup_predictions.csv",values,recipes,inputs,dedup,(17,))
    check_group(report["primary"],base,recipes,"primary")
    check_group(report["dedup_sensitivity"],dedup_records,recipes,"dedup")
    keys(report["repeat_metrics"],map(str,SEEDS),"repeat seed")
    for seed in SEEDS: check_group(report["repeat_metrics"][str(seed)],[r for r in base if r["seed"]==seed],recipes,f"seed {seed}")
    bootstrap(report["bootstrap"],base,recipes)
    return dict(source_rows=len(values),dedup_source_rows=len(dedup),primary_rows=len(base),dedup_rows=len(dedup_records),
        fold_keys=60,model_metric_groups=60,bootstrap_contrasts=8)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="Exact original UCI ZIP already available locally")
    parser.add_argument("out",type=Path,help="Existing complete original-format report directory (metrics and both local prediction CSVs)")
    args=parser.parse_args()
    try: print(json.dumps(verify(args.source,args.out),indent=2))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc: parser.exit(1,f"Saved aggregate verification failed: {exc}\n")
    print("Saved report consistency only. No model fitting, exact archival-hash or engineering validity assertion.")


if __name__=="__main__": main()
