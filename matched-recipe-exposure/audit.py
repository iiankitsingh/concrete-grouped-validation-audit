"""Independent split and aggregate audit; no model-library import or refitting."""
import argparse
from collections import defaultdict
from decimal import Decimal as D, getcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import zipfile
import xlrd

getcontext().prec=45
SEEDS=(17,41,83)
MODELS=("mean","ridge","knn","hgb")
ARMS=("disjoint_a","disjoint_b","exposed")
SOURCE_HASH="dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"
XLS_HASH="710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4"

def read_source(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SOURCE_HASH
    with zipfile.ZipFile(path) as z:raw=z.read("Concrete_Data.xls")
    assert hashlib.sha256(raw).hexdigest()==XLS_HASH
    sheet=xlrd.open_workbook(file_contents=raw).sheet_by_index(0)
    rows=[sheet.row_values(i) for i in range(1,sheet.nrows)]
    assert len(rows)==1030 and all(len(r)==9 for r in rows)
    return rows

def ordered(items,seed,label):
    return sorted(items,key=lambda v:(hashlib.sha256(json.dumps([seed,label,v],separators=(",",":"),sort_keys=True).encode()).hexdigest(),v))

def reconstruct(source):
    groups=defaultdict(list); row_group=[]; gid={}
    for i,r in enumerate(source):
        recipe=tuple(round(v,3) for v in r[:7])
        row_group.append(gid.setdefault(recipe,len(gid)))
        groups[recipe].append(i)
    manifests=[]; counts=[]
    for seed in SEEDS:
        fold_order=ordered(list(groups),seed,"fold")
        for fold in range(5):
            held={g for j,g in enumerate(fold_order) if j%5==fold}
            test=set();exp=set();n=0
            for g in held:
                members=groups[g]; ages={int(source[i][7]) for i in members}
                if len(ages)<2:continue
                n+=1
                age=ordered(ages,seed,["age",g])[0]
                test|={i for i in members if source[i][7]==age}
                exp.add(ordered([i for i in members if source[i][7]!=age],seed,["sibling",g])[0])
            background=set(i for g in groups if g not in held for i in groups[g])
            seq=ordered(background,seed,["background",fold])
            a=set(seq[:n]);b=set(seq[n:2*n]);core=background-a-b
            assert len(exp)==n and not test&exp
            train={"disjoint_a":sorted(core|a),"disjoint_b":sorted(core|b),"exposed":sorted(core|exp)}
            assert all(len(t)==len(background)-n for t in train.values())
            assert not any(set(t)&test for t in train.values())
            assert not ({row_group[i] for i in test}&{row_group[i] for i in core|a|b})
            assert {row_group[i] for i in test}=={row_group[i] for i in exp}
            assert not ({(row_group[i],source[i][7]) for i in test}&{(row_group[i],source[i][7]) for i in exp})
            manifests.append(dict(seed=seed,fold=fold,eligible=n,test=sorted(test),held_recipe_count=len(held),background_count=len(background),core=sorted(core),add_a=sorted(a),add_b=sorted(b),exposure=sorted(exp),train=train))
            counts.append(dict(seed=seed,fold=fold,eligible=n,test_rows=len(test),train_rows=len(core)+n,background_rows=len(background),held_recipe_count=len(held)))
    return manifests,counts,row_group

def metric(rows,arm,pooled):
    errors=[D.from_float(r[arm])-D.from_float(r["actual"]) for r in rows]
    groups=defaultdict(list)
    for r,e in zip(rows,errors):
        groups[(r["seed"],r["group"]) if pooled else r["group"]].append(abs(e))
    return dict(n=len(rows),group_records=len(groups),row_mae=sum(map(abs,errors))/len(errors),
                rmse=(sum(e*e for e in errors)/len(errors)).sqrt(),
                group_mae=sum(sum(v)/len(v) for v in groups.values())/len(groups))

def aggregate(rows,pooled):
    result={a:metric(rows,a,pooled) for a in ARMS}
    for k in ("row_mae","rmse","group_mae"):
        result["contrast_"+k]=result["exposed"][k]-(result["disjoint_a"][k]+result["disjoint_b"][k])/2
        result["control_"+k]=result["disjoint_a"][k]-result["disjoint_b"][k]
    return result

def compare(actual,expected):
    if isinstance(expected,dict):
        assert set(actual)==set(expected)
        for k in expected:compare(actual[k],expected[k])
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,e in zip(actual,expected):compare(a,e)
    elif isinstance(expected,D): assert math.isclose(actual,float(expected),rel_tol=1e-12,abs_tol=1e-12)
    else: assert actual==expected, (actual,expected)

def audit(source_path,details_path,results_path):
    source=read_source(source_path)
    mans,counts,groups=reconstruct(source)
    details=json.loads(details_path.read_text())
    assert set(details)=={"manifests","predictions"}
    assert details["manifests"]==mans
    rows=details["predictions"]
    expected={(f["seed"],f["fold"],m,i) for f in mans for m in MODELS for i in f["test"]}
    actual={(r["seed"],r["fold"],r["model"],r["row"]) for r in rows}
    assert len(rows)==len(actual) and actual==expected
    for r in rows:
        assert set(r)=={"seed","fold","model","row","group","actual",*ARMS}
        assert r["group"]==groups[r["row"]] and r["actual"]==source[r["row"]][8]
        assert all(math.isfinite(r[a]) for a in ARMS)
    recorded=json.loads(results_path.read_text())
    assert set(recorded)=={"source_sha256","raw_xls_sha256","protocol_sha256","models","seeds","counts","per_seed","pooled"}
    assert recorded["source_sha256"]==SOURCE_HASH and recorded["raw_xls_sha256"]==XLS_HASH
    assert recorded["protocol_sha256"]==hashlib.sha256(Path(__file__).with_name("PROTOCOL.md").read_bytes()).hexdigest()
    compare(recorded["counts"],counts)
    assert recorded["models"]==list(MODELS) and recorded["seeds"]==list(SEEDS)
    per_seed={str(s):{m:aggregate([r for r in rows if r["seed"]==s and r["model"]==m],False) for m in MODELS} for s in SEEDS}
    compare(recorded["per_seed"],per_seed)
    pooled={}
    for m in MODELS:
        rr=[r for r in rows if r["model"]==m]
        result=aggregate(rr,True)
        folds=[aggregate([r for r in rr if r["seed"]==s and r["fold"]==f],False)["contrast_group_mae"] for s in SEEDS for f in range(5)]
        diffs=defaultdict(list);fold_groups=defaultdict(list)
        for r in rr:
            e={a:abs(Fraction.from_float(r[a])-Fraction.from_float(r["actual"])) for a in ARMS}
            delta=(2*e["exposed"]-e["disjoint_a"]-e["disjoint_b"])/2
            diffs[r["group"],r["seed"]].append(delta)
            fold_groups[r["seed"],r["fold"],r["group"]].append(delta)
        by_recipe=defaultdict(list)
        for (g,s),v in diffs.items():by_recipe[g].append(sum(v)/len(v))
        recipe_diffs=[sum(v)/len(v) for v in by_recipe.values()]
        fold_sums=defaultdict(Fraction)
        for (seed,fold,group),v in fold_groups.items():fold_sums[seed,fold]+=sum(v)/len(v)
        result.update(fold_group_mae_contrasts=folds,fold_exposed_lower=sum(v<0 for v in fold_sums.values()),
                      fold_exposed_equal=sum(v==0 for v in fold_sums.values()),
                      recipe_exposed_lower=sum(v<0 for v in recipe_diffs),recipe_exposed_equal=sum(v==0 for v in recipe_diffs),
                      recipe_exposed_higher=sum(v>0 for v in recipe_diffs))
        pooled[m]=result
    compare(recorded["pooled"],pooled)
    return dict(folds=len(mans),matched_recipe_records=sum(f["eligible"] for f in mans),matched_test_rows=sum(len(f["test"]) for f in mans),
                prediction_records=len(rows),predictions=len(rows)*3,models=len(MODELS),seeds=len(SEEDS))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--details",required=True,type=Path)
    p.add_argument("--results",required=True,type=Path)
    a=p.parse_args()
    print(audit(a.source,a.details,a.results))
