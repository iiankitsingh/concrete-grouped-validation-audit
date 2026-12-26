import csv,hashlib,io,math,zipfile
from collections import defaultdict
from pathlib import Path
from fractions import Fraction as F
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
HASH='dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7'
SEEDS=[17,41,83]; LEVELS=[F(1,2),F(7,10),F(4,5),F(9,10),F(1)]
SCORES=['distance','disagreement']
def load():
    raw=Path('data/source.zip').read_bytes(); assert hashlib.sha256(raw).hexdigest()==HASH
    with zipfile.ZipFile(io.BytesIO(raw)) as z: book=z.read('Concrete_Data.xls')
    d=pd.read_excel(io.BytesIO(book),engine='xlrd').to_numpy(dtype=float)
    assert d.shape==(1030,9) and np.isfinite(d).all()
    return d
def groups(d):
    lookup={}; ids=np.array([lookup.setdefault(tuple(r),len(lookup)) for r in np.round(d[:,:7],3)]); return ids,np.array(list(lookup))
def distances(recipes,fit,other):
    assert len(set(fit)&set(other))==0
    x=recipes[fit]; s=x.std(0); s[s==0]=1
    return np.sqrt((((recipes[other,None,:]-x[None,:,:])/s)**2).sum(2)).min(1)
def cutoff(scores,level):
    if level==1: return math.inf
    return sorted(scores)[math.ceil(level*len(scores))-1]
def models():
    return (HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1,min_samples_leaf=10,early_stopping=False,random_state=42),make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=5,weights='distance')))
def risk_report(rr,score,threshold):
    e=[x['error'] for x in rr]; n=len(e); selected=[x['error'] for x in rr if x[score]<=threshold]; k=len(selected)
    if k==n: rejected=[]
    else: rejected=[x['error'] for x in rr if x[score]>threshold]
    top=sorted(e,reverse=True)[math.ceil(n/4)-1]
    hard=sum(x['error']>=top for x in rr); hard_rejected=sum(x['error']>=top and x[score]>threshold for x in rr)
    return dict(groups=n,accepted=k,error_sum=math.fsum(selected),rejected_error_sum=math.fsum(rejected),random_error_sum=math.fsum(e)*k/n,oracle_error_sum=math.fsum(sorted(e)[:k]),hard_groups=hard,hard_rejected=hard_rejected)
def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    d=load(); g,recipes=groups(d); assert len(recipes)==428
    out=[]; membership=[]; group_rows=[]; risk=[]; correlations=[]
    for seed in SEEDS:
        for fold,(pool,test) in enumerate(GroupKFold(5,shuffle=True,random_state=seed).split(d,groups=g)):
            poolg=np.unique(g[pool]); testg=np.unique(g[test])
            perm=np.random.default_rng(1000*seed+fold).permutation(poolg)
            split=math.ceil(len(poolg)/4); calg=np.sort(perm[:split]); fitg=np.sort(perm[split:])
            fit=np.flatnonzero(np.isin(g,fitg)); cal=np.flatnonzero(np.isin(g,calg))
            assert len(fit)+len(cal)+len(test)==len(d)
            assert not (set(fitg)&set(calg) or set(fitg)&set(testg) or set(calg)&set(testg))
            for gg,kind in [(fitg,'fit'),(calg,'cal'),(testg,'test')]:
                membership.extend(dict(seed=seed,fold=fold,group=int(k),partition=kind) for k in gg)
            with threadpool_limits(limits=1):
                h,k=models(); h.fit(d[fit,:8],d[fit,8]); k.fit(d[fit,:8],d[fit,8])
                grouped={}
                for ii,gg,kind in [(cal,calg,'cal'),(test,testg,'test')]:
                    hp=h.predict(d[ii,:8]); kp=k.predict(d[ii,:8]); dist=distances(recipes,fitg,gg)
                    records=[]
                    for group,dd in zip(gg,dist):
                        indices=np.flatnonzero(g[ii]==group); rows=ii[indices]
                        hpred=hp[indices]; kpred=kp[indices]; y=d[rows,8]
                        entry=dict(seed=seed,fold=fold,group=int(group),partition=kind,rows=len(rows),distance=float(dd),disagreement=float(np.abs(hpred-kpred).mean()),error=float(np.abs(hpred-y).mean()))
                        records.append(entry); group_rows.append(entry)
                        for row,a,b in zip(rows,hpred,kpred):
                            out.append(dict(seed=seed,fold=fold,group=int(group),partition=kind,row=int(row),actual=float(d[row,8]),hgb=float(a),knn=float(b)))
                    grouped[kind]=records
            for score in SCORES:
                correlations.append(dict(seed=seed,fold=fold,score=score,cal_spearman=float(spearmanr([r[score] for r in grouped['cal']],[r['error'] for r in grouped['cal']]).statistic),test_spearman=float(spearmanr([r[score] for r in grouped['test']],[r['error'] for r in grouped['test']]).statistic)))
                for level in LEVELS:
                    t=cutoff([r[score] for r in grouped['cal']],level)
                    risk.append(dict(seed=seed,fold=fold,score=score,target=str(level),threshold=t,**risk_report(grouped['test'],score,t)))
    save('membership.csv',membership); save('predictions.csv',out); save('group_scores.csv',group_rows); save('risk.csv',risk); save('correlations.csv',correlations)
if __name__=='__main__': main()
