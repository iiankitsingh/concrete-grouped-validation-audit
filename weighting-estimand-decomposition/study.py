"""Exact retrospective weighting estimands from immutable Linux OOF evidence."""
import argparse,csv,hashlib,io,json,zipfile
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
ZIP_SHA='dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7'
XLS_SHA='710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4'
PRED_SHA='d63d74a13386d7ca9c56e80dd274783545c5fd47e7a3ac7472b292163c2d5bae'
METRICS_SHA='182cf22c95c9eab388130e70b3ef4f5b6f2606d987de323200666d2f6b74d18f'
MODELS=('mean','ridge','knn','hgb');PROTOCOLS=('row','input','recipe');SEEDS=(17,41,83)
STRATA=('1','2-3','4-7','8+')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def average(v):return sum(v,F(0))/len(v)
def stratum(n):return '1' if n==1 else '2-3' if n<=3 else '4-7' if n<=7 else '8+'


def source(path):
    if sha(path)!=ZIP_SHA:raise ValueError('Source ZIP is not the pinned original')
    with zipfile.ZipFile(path) as z:raw=z.read('Concrete_Data.xls')
    if hashlib.sha256(raw).hexdigest()!=XLS_SHA:raise ValueError('Source XLS fingerprint mismatch')
    d=pd.read_excel(io.BytesIO(raw),engine='xlrd').to_numpy(dtype=np.float64)
    if d.shape!=(1030,9) or not np.isfinite(d).all() or not np.array_equal(d[:,7],np.floor(d[:,7])):raise ValueError('Unexpected source schema')
    group=[tuple(x) for x in np.round(d[:,:7],3)];ages=[int(x) for x in d[:,7]]
    by_group=defaultdict(list);by_age=defaultdict(lambda:defaultdict(list))
    for i,(g,a) in enumerate(zip(group,ages)):by_group[g].append(i);by_age[g][a].append(i)
    if (len(by_group),sum(map(len,by_age.values())))!=(428,996):raise ValueError('Original group counts differ')
    return d,group,ages,dict(by_group),dict(by_age)


def predictions(path,d,group,ages):
    if sha(path)!=PRED_SHA:raise ValueError('Require exact historical Linux OOF archive, not a platform-refitted file')
    with path.open(newline='') as f:raw=list(csv.DictReader(f))
    by_key={};fold_groups=defaultdict(list)
    for r in raw:
        i=int(r['row_id']);seed=int(r['seed']);prot=r['protocol'];fold=int(r['fold'])
        if not(0<=i<1030 and seed in SEEDS and prot in PROTOCOLS and 0<=fold<5) or (i,seed,prot) in by_key:raise ValueError('Unexpected OOF record identity')
        if float(r['actual'])!=float(d[i,8]):raise ValueError('OOF target differs from source')
        by_key[i,seed,prot]=r;fold_groups[seed,prot,fold].append(i)
    if set(by_key)!={(i,s,p) for i in range(1030) for s in SEEDS for p in PROTOCOLS} or len(raw)!=9270:raise ValueError('Incomplete OOF coverage')
    for (seed,prot,fold),ids in fold_groups.items():
        train=set(range(1030))-set(ids);known_group={group[i] for i in train};known_input={(group[i],ages[i]) for i in train}
        for i in ids:
            r=by_key[i,seed,prot]
            if int(r['n_train'])!=len(train) or int(r['n_test'])!=len(ids) or int(r['recipe_seen'])!=int(group[i] in known_group) or int(r['input_seen'])!=int((group[i],ages[i]) in known_input):raise ValueError('Original fold metadata differs')
            if (prot=='recipe' and group[i] in known_group) or (prot in ('input','recipe') and (group[i],ages[i]) in known_input):raise ValueError('Unexpected grouped overlap')
    if len(fold_groups)!=45:raise ValueError('Missing folds')
    errors={}
    for p in PROTOCOLS:
        for m in MODELS:
            errors[p,m]=[average([abs(F(by_key[i,s,p][m])-F(by_key[i,s,p]['actual'])) for s in SEEDS]) for i in range(1030)]
    return errors


def group_estimates(values,by_group,by_age):
    g={k:average([values[i] for i in ids]) for k,ids in by_group.items()}
    a={k:average([average([values[i] for i in ids]) for ids in by_age[k].values()]) for k in by_group}
    return g,a


def estimates(values,by_group,by_age):
    g,a=group_estimates(values,by_group,by_age)
    return average(values),average(list(g.values())),average(list(a.values())),g,a


def decompose(values,by_group,by_age):
    micro,macro,age,g,a=estimates(values,by_group,by_age);N=len(values);G=len(by_group)
    mean_size=F(N,G);cov=average([len(ids)*g[k] for k,ids in by_group.items()])-mean_size*macro
    if micro-macro!=cov/mean_size:raise AssertionError('Exact covariance identity failed')
    pieces=[]
    for s in STRATA:
        chosen=[k for k,ids in by_group.items() if stratum(len(ids))==s];n=sum(len(by_group[k]) for k in chosen)
        if not chosen:continue
        contribution=sum((F(len(by_group[k]),N)-F(1,G))*g[k] for k in chosen)
        pieces.append([s,len(chosen),n,average([values[i] for k in chosen for i in by_group[k]]),average([g[k] for k in chosen]),average([a[k] for k in chosen]),sum(g[k]>0 for k in chosen),sum(g[k]<0 for k in chosen),sum(g[k]==0 for k in chosen),contribution])
    if sum(r[-1] for r in pieces)!=micro-macro:raise AssertionError('Exact additive decomposition failed')
    return (micro,macro,age,micro-macro,cov,cov/mean_size,age-macro,sum(v>0 for v in g.values()),sum(v<0 for v in g.values()),sum(v==0 for v in g.values())),pieces


def write(path,header,rows):
    with path.open('w',newline='') as f:w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)


def build(src,pred,metrics,out):
    if sha(metrics)!=METRICS_SHA:raise ValueError('Archived metrics fingerprint mismatch')
    historical=json.loads(metrics.read_text());d,g,a,groups,ages=source(src);errors=predictions(pred,d,g,a);out.mkdir(parents=True,exist_ok=True)
    est=[];contrast=[];strata=[];stored={}
    for p in PROTOCOLS:
        for m in MODELS:
            values=errors[p,m];row,recipe,age,*_=estimates(values,groups,ages)
            original=historical['primary'][p]['metrics'][m]
            if abs(float(row)-original['mae'])>1e-12 or abs(float(recipe)-original['recipe_macro_mae'])>1e-12:raise ValueError('Archived metric mismatch')
            stored[p,m]=(row,recipe,age);est.append([p,m,1030,428,996,str(row),str(recipe),str(age)])
    for p in ('input','recipe'):
        for m in MODELS:
            diff=[x-y for x,y in zip(errors[p,m],errors['row',m])];vals,pieces=decompose(diff,groups,ages)
            assert vals[:3]==tuple(x-y for x,y in zip(stored[p,m],stored['row',m]))
            contrast.append([p+'-row',m,*map(str,vals)])
            strata.extend([p+'-row',m,*map(str,x)] for x in pieces)
    write(out/'error_estimands.csv',['protocol','model','records','recipe_keys','recipe_age_keys','row_micro_mae_exact','recipe_macro_mae_exact','recipe_age_macro_mae_exact'],est)
    write(out/'contrast_decomposition.csv',['contrast','model','row_micro_delta_exact','recipe_macro_delta_exact','recipe_age_macro_delta_exact','micro_minus_macro_exact','population_covariance_size_delta_exact','covariance_divided_mean_size_exact','age_minus_recipe_delta_exact','positive_recipe_delta_count','negative_recipe_delta_count','zero_recipe_delta_count'],contrast)
    write(out/'multiplicity_strata.csv',['contrast','model','recipe_size_stratum','recipe_keys','records','conditional_row_micro_delta_exact','conditional_recipe_macro_delta_exact','conditional_recipe_age_macro_delta_exact','positive_recipe_delta_count','negative_recipe_delta_count','zero_recipe_delta_count','contribution_micro_minus_macro_exact'],strata)
    coverage={'source_zip_sha256':ZIP_SHA,'source_xls_sha256':XLS_SHA,'linux_oof_sha256':PRED_SHA,'archived_metrics_sha256':METRICS_SHA,'records':1030,'recipe_keys':428,'recipe_age_keys':996,'seeds':3,'protocols':3,'folds_verified':45,'oof_records_verified':9270,'model_prediction_errors':37080,'legacy_micro_macro_metrics_verified':24,'estimand_rows':12,'contrast_rows':8,'stratum_rows':32}
    (out/'coverage.json').write_text(json.dumps(coverage,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--metrics',type=Path,default=ROOT/'results/metrics.json');p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.source,a.predictions,a.metrics,a.out)
