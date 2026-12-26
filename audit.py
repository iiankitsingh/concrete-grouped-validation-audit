import unittest,sys,csv,json,hashlib,math,random,zipfile
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,xlrd,pandas as pd
import study
SRC=Path(sys.argv.pop(1));OUT=Path(sys.argv.pop(1))
class Audit(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with zipfile.ZipFile(SRC) as z:raw=z.read("Concrete_Data.xls")
  cls.rawsha=hashlib.sha256(raw).hexdigest()
  b=xlrd.open_workbook(file_contents=raw);s=b.sheet_by_index(0);cls.d=np.array([s.row_values(i) for i in range(1,s.nrows)],dtype=float)
  cls.m=json.loads((OUT/"metrics.json").read_text())
  def read(name):
   with (OUT/name).open(newline="") as f:return list(csv.DictReader(f))
  cls.rec=read("predictions.csv");cls.dup=read("dedup_predictions.csv")
  cls.recipes=[tuple(round(x,3) for x in r[:7]) for r in cls.d]
  cls.inputs=[k+(int(a),) for k,a in zip(cls.recipes,cls.d[:,7])]
 def test_source_and_duplicates(self):
  self.assertEqual(self.rawsha,self.m["raw_xls_sha256"])
  self.assertEqual(hashlib.sha256(SRC.read_bytes()).hexdigest(),self.m["archive_sha256"])
  self.assertEqual(len(self.d),1030);self.assertEqual(len(set(self.recipes)),self.m["recipe_groups"])
  self.assertEqual(len(set(self.inputs)),self.m["full_input_groups"])
  self.assertEqual(len(self.d)-len(set(map(tuple,self.d))),self.m["exact_duplicate_copies"])
 def test_fold_coverage_and_no_group_leakage(self):
  for data,seeds,ids in ((self.rec,[17,41,83],set(range(len(self.d)))),(self.dup,[17],set(np.sort(np.unique(self.d,axis=0,return_index=True)[1])))):
   for seed in seeds:
    for p in study.PROTOCOLS:
     rs=[x for x in data if int(x["seed"])==seed and x["protocol"]==p]
     self.assertEqual(Counter(int(x["row_id"]) for x in rs),Counter(ids))
     for f in range(5):
      te=[x for x in rs if int(x["fold"])==f];test={int(x["row_id"]) for x in te};train=ids-test
      rt={self.recipes[i] for i in train};ft={self.inputs[i] for i in train}
      for x in te:
       i=int(x["row_id"]);self.assertEqual(int(x["n_train"]),len(train));self.assertEqual(int(x["n_test"]),len(te))
       self.assertEqual(int(x["recipe_seen"]),int(self.recipes[i] in rt));self.assertEqual(int(x["input_seen"]),int(self.inputs[i] in ft))
       self.assertEqual(float(x["actual"]),self.d[i,8])
      if p=="recipe":self.assertFalse(rt&{self.recipes[i] for i in test})
      if p in ("input","recipe"):self.assertFalse(ft&{self.inputs[i] for i in test})
 def test_model_replay_from_saved_fold(self):
  # Independent reconstruction of training complements and predictions for every primary protocol's first seed.
  # Sorting indices reproduces sklearn splitter train order; no target from test used.
  for p in study.PROTOCOLS:
   rs=[x for x in self.rec if int(x["seed"])==17 and x["protocol"]==p]
   for f in range(5):
    te=[x for x in rs if int(x["fold"])==f];ix=np.array([int(x["row_id"]) for x in te]);tr=np.array(sorted(set(range(len(self.d)))-set(ix)))
    for m in study.MODELS:
     expected=study.model(m).fit(self.d[tr,:8],self.d[tr,8]).predict(self.d[ix,:8])
     np.testing.assert_allclose(expected,[float(x[m]) for x in te],rtol=1e-10,atol=1e-10)
 def test_all_metrics(self):
  groups=[(self.rec,self.m["primary"]),(self.dup,self.m["dedup_sensitivity"])]+[([r for r in self.rec if int(r["seed"])==seed],self.m["repeat_metrics"][str(seed)]) for seed in study.SEEDS]
  for data,report in groups:
   for p,pr in report.items():
    rows=[x for x in data if x["protocol"]==p]
    for m,v in pr["metrics"].items():
     e=[float(x[m])-float(x["actual"]) for x in rows];a=defaultdict(list)
     for x,er in zip(rows,e):a[self.recipes[int(x["row_id"])]].append(abs(er))
     self.assertEqual(v["n"],len(e))
     self.assertAlmostEqual(v["mae"],sum(map(abs,e))/len(e),places=10)
     self.assertAlmostEqual(v["rmse"],math.sqrt(sum(x*x for x in e)/len(e)),places=10)
     self.assertAlmostEqual(v["bias"],sum(e)/len(e),places=10)
     self.assertAlmostEqual(v["recipe_macro_mae"],sum(sum(x)/len(x) for x in a.values())/len(a),places=10)
 def test_bootstrap_independent(self):
  for p in ("input","recipe"):
   for m in study.MODELS:
    lookup={(int(r["seed"]),int(r["row_id"]),r["protocol"]):r for r in self.rec};groups=defaultdict(list)
    for (seed,i,k),a in sorted(lookup.items()):
     if k!="row":continue
     b=lookup[(seed,i,p)];y=float(a["actual"])
     groups[self.recipes[i]].append(abs(float(b[m])-y)-abs(float(a[m])-y))
    gs=[(len(v),sum(v)) for v in groups.values()];rng=random.Random(824);values=[]
    for _ in range(2000):
     z=[gs[rng.randrange(len(gs))] for __ in gs];values.append(sum(x[1] for x in z)/sum(x[0] for x in z))
    values.sort();v=self.m["bootstrap"][p][m]
    self.assertAlmostEqual(v["difference"],sum(x[1] for x in gs)/sum(x[0] for x in gs),places=10)
    for q,a in zip((.025,.975),v["ci"]):
     i=q*(len(values)-1);l=int(i);h=math.ceil(i)
     self.assertAlmostEqual(a,values[l]*(1-(i-l))+values[h]*(i-l),places=10)
if __name__=="__main__":unittest.main()
