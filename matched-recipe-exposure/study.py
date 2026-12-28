"""Matched held-out age validation on the existing UCI concrete benchmark."""
import argparse
from collections import defaultdict
import hashlib
from fractions import Fraction as F
import json
import math
from pathlib import Path
import importlib.util
import numpy as np

ROOT = Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("parent_concrete_study", ROOT.parent/"study.py")
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)

SEEDS=(17,41,83)
ARMS=("disjoint_a","disjoint_b","exposed")
MODELS=("mean","ridge","knn","hgb")

def rank(items, seed, label):
    def key(item):
        raw=json.dumps([seed,label,item],separators=(",",":"),sort_keys=True).encode()
        return hashlib.sha256(raw).digest(),item
    return sorted(items,key=key)

def design(d,seed):
    recipes,_=parent.keys(d)
    groups=defaultdict(list)
    for i,key in enumerate(recipes):
        groups[key].append(i)
    ordered=rank(groups,seed,"fold")
    for fold in range(5):
        held=set(ordered[fold::5])
        eligible=sorted(g for g in held if len({int(d[i,7]) for i in groups[g]})>=2)
        test=[];exposure=[]
        for g in eligible:
            ages=sorted({int(d[i,7]) for i in groups[g]})
            a=rank(ages,seed,["age",g])[0]
            test.extend(i for i in groups[g] if int(d[i,7])==a)
            pool=[i for i in groups[g] if int(d[i,7])!=a]
            exposure.append(rank(pool,seed,["sibling",g])[0])
        k=len(eligible)
        background=rank([i for i,g in enumerate(recipes) if g not in held],seed,["background",fold])
        assert k and len(background)>2*k
        a,b,core=background[:k],background[k:2*k],background[2*k:]
        train={"disjoint_a":sorted(core+a),"disjoint_b":sorted(core+b),"exposed":sorted(core+exposure)}
        test=sorted(test)
        assert all(len(v)==len(background)-k for v in train.values())
        assert all(not set(v)&set(test) for v in train.values())
        assert {recipes[i] for i in test}=={recipes[i] for i in exposure}
        assert not {(recipes[i],int(d[i,7])) for i in test}&{(recipes[i],int(d[i,7])) for i in exposure}
        yield dict(seed=seed,fold=fold,eligible=k,test=test,held_recipe_count=len(held),background_count=len(background),core=sorted(core),add_a=sorted(a),add_b=sorted(b),exposure=sorted(exposure),train=train)

def summarize(rows):
    by_seed_model=defaultdict(list)
    for r in rows: by_seed_model[r["seed"],r["model"]].append(r)
    def metric(rr,arm):
        errors=[r[arm]-r["actual"] for r in rr]
        g=defaultdict(list)
        for r,e in zip(rr,errors):g[r["group"]].append(abs(e))
        return dict(n=len(rr),group_records=len(g),row_mae=math.fsum(map(abs,errors))/len(errors),
                    rmse=math.sqrt(math.fsum(e*e for e in errors)/len(errors)),
                    group_mae=math.fsum(math.fsum(es)/len(es) for es in g.values())/len(g))
    def report(rr):
        out={a:metric(rr,a) for a in ARMS}
        for key in ("row_mae","rmse","group_mae"):
            out["contrast_"+key]=out["exposed"][key]-(out["disjoint_a"][key]+out["disjoint_b"][key])/2
            out["control_"+key]=out["disjoint_a"][key]-out["disjoint_b"][key]
        return out
    per_seed={str(s):{m:report(by_seed_model[s,m]) for m in MODELS} for s in SEEDS}
    def exact_delta(r):
        target=F(r["actual"])
        return abs(F(r["exposed"])-target)-(abs(F(r["disjoint_a"])-target)+abs(F(r["disjoint_b"])-target))/2
    per_model={}
    for m in MODELS:
        rr=[r for r in rows if r["model"]==m]
        # Macro over seed-recipe records, not pooled rows within one recipe.
        tagged=[dict(r,group=(r["seed"],r["group"])) for r in rr]
        result=report(tagged)
        folds=[];fold_signs=[]
        for s in SEEDS:
            for f in range(5):
                sample=[r for r in rr if r["seed"]==s and r["fold"]==f]
                z=report(sample)
                folds.append(z["contrast_group_mae"])
                fold_groups=defaultdict(list)
                for r in sample:fold_groups[r["group"]].append(exact_delta(r))
                fold_signs.append(sum(sum(v)/len(v) for v in fold_groups.values()))
        groups=defaultdict(list)
        for r in rr:groups[r["group"],r["seed"]].append(exact_delta(r))
        by_group=defaultdict(list)
        for (g,s),a in groups.items():by_group[g].append(sum(a)/len(a))
        diffs=[sum(v)/len(v) for v in by_group.values()]
        result["fold_group_mae_contrasts"]=folds
        result["fold_exposed_lower"]=sum(v<0 for v in fold_signs)
        result["fold_exposed_equal"]=sum(v==0 for v in fold_signs)
        result["recipe_exposed_lower"]=sum(v<0 for v in diffs)
        result["recipe_exposed_equal"]=sum(v==0 for v in diffs)
        result["recipe_exposed_higher"]=sum(v>0 for v in diffs)
        per_model[m]=result
    return dict(per_seed=per_seed,pooled=per_model)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--details",type=Path)
    args=p.parse_args()
    d,raw=parent.load(args.source)
    recipes,_=parent.keys(d)
    ids=parent.group_ids(recipes)
    rows=[];manifests=[]
    for seed in SEEDS:
        for f in design(d,seed):
            te=f["test"];manifests.append(f)
            for name in MODELS:
                preds={a:parent.model(name).fit(d[tr,:8],d[tr,8]).predict(d[te,:8]) for a,tr in f["train"].items()}
                for j,i in enumerate(te):
                    rows.append(dict(seed=seed,fold=f["fold"],group=int(ids[i]),row=i,model=name,actual=float(d[i,8]),**{a:float(preds[a][j]) for a in ARMS}))
    report=summarize(rows)
    report.update(source_sha256=parent.HASH,raw_xls_sha256=raw,protocol_sha256=hashlib.sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest(),
                  models=list(MODELS),seeds=list(SEEDS),
                  counts=[dict(seed=f["seed"],fold=f["fold"],eligible=f["eligible"],test_rows=len(f["test"]),train_rows=len(f["train"]["exposed"]),background_rows=f["background_count"],held_recipe_count=f["held_recipe_count"]) for f in manifests])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    if args.details:
        args.details.write_text(json.dumps(dict(manifests=manifests,predictions=rows),sort_keys=True,separators=(",",":"))+"\n")
if __name__=="__main__":main()
