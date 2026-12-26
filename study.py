import csv,hashlib,io,json,math,random,sys,zipfile
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,pandas as pd,sklearn,scipy,xlrd
from sklearn.model_selection import KFold,GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
HASH="dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"
PROTOCOLS=("row","input","recipe")
MODELS=("mean","ridge","knn","hgb")
SEEDS=(17,41,83)
def load(path):
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==HASH
 with zipfile.ZipFile(path) as z:raw=z.read("Concrete_Data.xls")
 d=pd.read_excel(io.BytesIO(raw),engine="xlrd").to_numpy(dtype=np.float64)
 assert d.shape==(1030,9) and np.isfinite(d).all()
 assert np.array_equal(d[:,7],np.floor(d[:,7]))
 return d,hashlib.sha256(raw).hexdigest()
def keys(d):
 recipe=[tuple(x) for x in np.round(d[:,:7],3)]
 input_keys=[(*x,float(a)) for x,a in zip(recipe,d[:,7])]
 return recipe,input_keys
def model(name):
 if name=="mean": return DummyRegressor(strategy="mean")
 if name=="ridge":return make_pipeline(StandardScaler(),Ridge(alpha=10))
 if name=="knn":return make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=5,weights="distance"))
 if name=="hgb":return HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1,min_samples_leaf=10,early_stopping=False,random_state=42)
 raise ValueError(name)
def group_ids(groups):
 lookup={};return np.array([lookup.setdefault(k,len(lookup)) for k in groups])
def splits(d,seed,p):
 recipe,full=keys(d)
 if p=="row":yield from KFold(5,shuffle=True,random_state=seed).split(d)
 else:yield from GroupKFold(5,shuffle=True,random_state=seed).split(d,groups=group_ids(recipe if p=="recipe" else full))
def evaluate(d,source_ids,seeds):
 recipe,full=keys(d);out=[]
 for seed in seeds:
  for p in PROTOCOLS:
   for fold,(tr,te) in enumerate(splits(d,seed,p)):
    rt={recipe[i] for i in tr};ft={full[i] for i in tr}
    if p=="recipe":assert not rt & {recipe[i] for i in te}
    if p in ("recipe","input"):assert not ft & {full[i] for i in te}
    y=d[:,8];x=d[:,:8]
    preds=[model(m).fit(x[tr],y[tr]).predict(x[te]) for m in MODELS]
    for i,j in enumerate(te):
     q={"row_id":int(source_ids[j]),"seed":seed,"protocol":p,"fold":fold,"n_train":len(tr),"n_test":len(te),
           "recipe_seen":int(recipe[j] in rt),"input_seen":int(full[j] in ft),"actual":y[j]}
     q.update({m:float(a[i]) for m,a in zip(MODELS,preds)});out.append(q)
 return out
def metrics(rows,m,rx):
 e=[r[m]-r["actual"] for r in rows];group=defaultdict(list)
 for r,x in zip(rows,e):group[rx[int(r["row_id"])]].append(abs(x))
 return {"n":len(e),"mae":math.fsum(map(abs,e))/len(e),"rmse":math.sqrt(math.fsum(x*x for x in e)/len(e)),
       "bias":math.fsum(e)/len(e),"recipe_macro_mae":math.fsum(math.fsum(x)/len(x) for x in group.values())/len(group)}
def contrast_bootstrap(rec,recipe,modelname,p):
 rows={(r["seed"],r["row_id"],r["protocol"]):r for r in rec};groups=defaultdict(list)
 for (seed,i,k),a in sorted(rows.items()):
  if k!="row":continue
  b=rows[seed,i,p];groups[recipe[i]].append(abs(b[modelname]-b["actual"])-abs(a[modelname]-a["actual"]))
 gs=[(len(v),math.fsum(v)) for v in groups.values()];rng=random.Random(824);sims=[]
 for _ in range(2000):
  z=[rng.choice(gs) for __ in gs];sims.append(math.fsum(a[1] for a in z)/sum(a[0] for a in z))
 v=sorted(sims)
 def pct(p):
  i=p*(len(v)-1);lo=int(i);hi=math.ceil(i);return v[lo]+(i-lo)*(v[hi]-v[lo])
 return {"difference":math.fsum(x[1] for x in gs)/sum(x[0] for x in gs),"ci":[pct(.025),pct(.975)],"recipe_clusters":len(gs)}
def summarize(d,raw,r,dup):
 recipe,full=keys(d)
 rr=Counter(recipe);fr=Counter(full);allr=Counter(map(tuple,d))
 targets=defaultdict(set);ages=defaultdict(set)
 for k,x,a,y in zip(full,recipe,d[:,7],d[:,8]):targets[k].add(y);ages[x].add(a)
 def report(rec):
  return {p:{"metrics":{m:metrics([x for x in rec if x["protocol"]==p],m,recipe) for m in MODELS},
      "recipe_seen_fraction":sum(x["recipe_seen"] for x in rec if x["protocol"]==p)/sum(x["protocol"]==p for x in rec),
      "full_input_seen_fraction":sum(x["input_seen"] for x in rec if x["protocol"]==p)/sum(x["protocol"]==p for x in rec),
      "fold_test_sizes":sorted(set(x["n_test"] for x in rec if x["protocol"]==p))}
      for p in PROTOCOLS}
 return {"python":sys.version.split()[0],"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__,"scipy":scipy.__version__,"xlrd":xlrd.__version__,
   "archive_sha256":HASH,"raw_xls_sha256":raw,"protocol_sha256":hashlib.sha256(Path(__file__).with_name("PROTOCOL.md").read_bytes()).hexdigest(),
   "n_rows":len(d),"recipe_groups":len(rr),"full_input_groups":len(fr),"exact_duplicate_copies":len(d)-len(allr),
   "rows_in_repeated_recipes":sum(v for v in rr.values() if v>1),"rows_in_repeated_input_groups":sum(v for v in fr.values() if v>1),
   "repeated_input_groups_with_different_targets":sum(len(v)>1 for v in targets.values()),"recipes_measured_at_multiple_ages":sum(len(v)>1 for v in ages.values()),
   "max_rows_per_recipe":max(rr.values()),"dedup_rows":len(set(x["row_id"] for x in dup)),
   "primary":report(r),"repeat_metrics":{str(seed):report([x for x in r if x["seed"]==seed]) for seed in SEEDS},
   "dedup_sensitivity":report(dup),"bootstrap":{p:{m:contrast_bootstrap(r,recipe,m,p) for m in MODELS} for p in ("input","recipe")}}
def main():
 path,out=sys.argv[1:];out=Path(out);out.mkdir(parents=True,exist_ok=True);d,raw=load(path)
 rec=evaluate(d,np.arange(len(d)),SEEDS)
 ids=np.sort(np.unique(d,axis=0,return_index=True)[1]);dup=evaluate(d[ids],ids,(17,))
 for p,rs in [("predictions.csv",rec),("dedup_predictions.csv",dup)]:
  with (out/p).open("w",newline="") as f:w=csv.DictWriter(f,rs[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rs)
 (out/"metrics.json").write_text(json.dumps(summarize(d,raw,rec,dup),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
