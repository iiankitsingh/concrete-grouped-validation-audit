"""Independent exact row-weight oracle, no import of implementation."""
import argparse,csv,hashlib,json,zipfile
from collections import Counter,defaultdict
from decimal import Decimal,ROUND_HALF_EVEN
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import xlrd

ROOT=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))

def audit(src,pred,metrics,out):
    assert sha(src)=='dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7'
    assert sha(pred)=='d63d74a13386d7ca9c56e80dd274783545c5fd47e7a3ac7472b292163c2d5bae'
    assert sha(metrics)=='182cf22c95c9eab388130e70b3ef4f5b6f2606d987de323200666d2f6b74d18f';original=json.loads(metrics.read_text())
    with zipfile.ZipFile(src) as z:raw=z.read('Concrete_Data.xls')
    assert hashlib.sha256(raw).hexdigest()=='710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4'
    sheet=xlrd.open_workbook(file_contents=raw).sheet_by_index(0);assert (sheet.nrows,sheet.ncols)==(1031,9)
    source=[sheet.row_values(i+1) for i in range(1030)];keys=[];ages=[]
    for r in source:
        assert int(r[7])==r[7];ages.append(int(r[7]));keys.append(tuple(Decimal(str(v)).quantize(Decimal('.001'),rounding=ROUND_HALF_EVEN) for v in r[:7]))
    # Check independently created Decimal partitions against original NumPy key convention, not used for oracle weighting.
    mapping=defaultdict(set);back=defaultdict(set)
    for k,r in zip(keys,np.round(np.asarray(source)[:,:7],3)):
        x=tuple(r);mapping[k].add(x);back[x].add(k)
    assert all(len(v)==1 for v in mapping.values()) and all(len(v)==1 for v in back.values())
    rg=Counter(keys);ag=Counter(zip(keys,ages));age_count=Counter(k for k,a in ag);G=len(rg);N=len(keys);assert (N,G,len(ag))==(1030,428,996)
    preds=read(pred);expected={(s,p,i) for s in (17,41,83) for p in ('row','input','recipe') for i in range(N)};actual={};folds=defaultdict(set)
    for r in preds:
        s,p,i=int(r['seed']),r['protocol'],int(r['row_id']);k=(s,p,i);assert k in expected and k not in actual;assert float(r['actual'])==source[i][8];actual[k]=r;folds[s,p,int(r['fold'])].add(i)
    assert set(actual)==expected and len(preds)==9270 and len(folds)==45
    for (s,p,f),te in folds.items():
        tr=set(range(N))-te;kg={keys[i] for i in tr};ka={(keys[i],ages[i]) for i in tr}
        for i in te:
            r=actual[s,p,i];assert int(r['n_train'])==len(tr) and int(r['n_test'])==len(te);assert int(r['recipe_seen'])==int(keys[i] in kg) and int(r['input_seen'])==int((keys[i],ages[i]) in ka)
            assert p!='recipe' or keys[i] not in kg;assert p not in ('recipe','input') or (keys[i],ages[i]) not in ka
    # Direct per-record weights, then separately aggregate each archived repeat row.
    weights=[(Q(1,N*3),Q(1,G*rg[k]*3),Q(1,G*age_count[k]*ag[k,a]*3)) for k,a in zip(keys,ages)]
    assert tuple(sum(w[j] for w in weights)*3 for j in range(3))==(1,1,1)
    estimands={};model_names=('mean','ridge','knn','hgb')
    for p in ('row','input','recipe'):
        for m in model_names:
            v=[Q(0),Q(0),Q(0)]
            for (s,pp,i),r in actual.items():
                if pp!=p:continue
                e=abs(Q(r[m])-Q(r['actual']))
                for j in range(3):v[j]+=weights[i][j]*e
            estimands[p,m]=tuple(v)
            legacy=original['primary'][p]['metrics'][m];assert abs(float(v[0])-legacy['mae'])<=1e-12 and abs(float(v[1])-legacy['recipe_macro_mae'])<=1e-12
    rows=read(out/'error_estimands.csv');seen=set()
    for r in rows:
        k=(r['protocol'],r['model']);assert k in estimands and k not in seen;seen.add(k);assert tuple(int(r[x]) for x in ('records','recipe_keys','recipe_age_keys'))==(N,G,len(ag));assert tuple(Q(r[x]) for x in ('row_micro_mae_exact','recipe_macro_mae_exact','recipe_age_macro_mae_exact'))==estimands[k]
    assert seen==set(estimands)
    contrast_rows={(r['contrast'],r['model']):r for r in read(out/'contrast_decomposition.csv')};strata_rows={(r['contrast'],r['model'],r['recipe_size_stratum']):r for r in read(out/'multiplicity_strata.csv')};assert len(contrast_rows)==8 and len(strata_rows)==32
    sizes={'1':lambda n:n==1,'2-3':lambda n:2<=n<=3,'4-7':lambda n:4<=n<=7,'8+':lambda n:n>=8}
    for p in ('input','recipe'):
        for m in model_names:
            z=p+'-row';row=contrast_rows[z,m];v=tuple(a-b for a,b in zip(estimands[p,m],estimands['row',m]));assert tuple(Q(row[x]) for x in ('row_micro_delta_exact','recipe_macro_delta_exact','recipe_age_macro_delta_exact'))==v
            # Direct per-repeat contributions, group sign counted from exact weighted row-repeat means.
            terms=[];by_group=defaultdict(Q)
            for s in (17,41,83):
                for i,k in enumerate(keys):
                    r=actual[s,p,i];base=actual[s,'row',i];delta=abs(Q(r[m])-Q(r['actual']))-abs(Q(base[m])-Q(base['actual']));terms.append((i,k,delta));by_group[k]+=delta/Q(3*rg[k])
            mu=Q(N,G);cov=sum((rg[k]-mu)*(d-v[1]) for k,d in by_group.items())/G
            assert Q(row['population_covariance_size_delta_exact'])==cov;assert cov/mu==v[0]-v[1]==Q(row['micro_minus_macro_exact'])==Q(row['covariance_divided_mean_size_exact']);assert Q(row['age_minus_recipe_delta_exact'])==v[2]-v[1]
            signs=(sum(d>0 for d in by_group.values()),sum(d<0 for d in by_group.values()),sum(d==0 for d in by_group.values()));assert tuple(int(row[x]) for x in ('positive_recipe_delta_count','negative_recipe_delta_count','zero_recipe_delta_count'))==signs
            contribution=Q(0)
            for size,match in sizes.items():
                selected={k for k,n in rg.items() if match(n)};ns=sum(rg[k] for k in selected);gs=len(selected);rr=strata_rows[z,m,size];assert int(rr['records'])==ns and int(rr['recipe_keys'])==gs
                a=b=c=part=Q(0)
                for i,k,delta in terms:
                    if k not in selected:continue
                    a+=delta/Q(ns*3);b+=delta/Q(gs*rg[k]*3);c+=delta/Q(gs*age_count[k]*ag[k,ages[i]]*3);part+=delta*(weights[i][0]-weights[i][1])
                assert tuple(Q(rr[x]) for x in ('conditional_row_micro_delta_exact','conditional_recipe_macro_delta_exact','conditional_recipe_age_macro_delta_exact','contribution_micro_minus_macro_exact'))==(a,b,c,part)
                assert tuple(int(rr[x]) for x in ('positive_recipe_delta_count','negative_recipe_delta_count','zero_recipe_delta_count'))==(sum(by_group[k]>0 for k in selected),sum(by_group[k]<0 for k in selected),sum(by_group[k]==0 for k in selected))
                contribution+=part
            assert contribution==v[0]-v[1]
    coverage=json.loads((out/'coverage.json').read_text());assert coverage=={'source_zip_sha256':sha(src),'source_xls_sha256':hashlib.sha256(raw).hexdigest(),'linux_oof_sha256':sha(pred),'archived_metrics_sha256':sha(metrics),'records':N,'recipe_keys':G,'recipe_age_keys':len(ag),'seeds':3,'protocols':3,'folds_verified':len(folds),'oof_records_verified':len(preds),'model_prediction_errors':len(preds)*4,'legacy_micro_macro_metrics_verified':24,'estimand_rows':12,'contrast_rows':8,'stratum_rows':32}
    print('PASS: 1,030 independent XLS rows, 428 recipe and 996 recipe-age keys, 9,270 archived OOF rows, 45 fold complements, 37,080 model errors, 12 estimands, 8 covariance contrasts, 32 fixed strata and 24 legacy MAE checks')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--metrics',type=Path,default=ROOT/'results/metrics.json');p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.source,a.predictions,a.metrics,a.out)
