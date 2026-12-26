"""Independent workbook parse, disjointness, per-group metric and selective audit."""
import csv,math,zipfile,statistics
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import xlrd
def read(name): return list(csv.DictReader(open(name)))
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
def main():
    with zipfile.ZipFile('data/source.zip') as z: blob=z.read('Concrete_Data.xls')
    sheet=xlrd.open_workbook(file_contents=blob).sheet_by_index(0)
    keys=[]; ids=[]; values=[]; lookup={}
    for i in range(1,sheet.nrows):
        r=sheet.row_values(i); values.append(r)
        key=tuple(Decimal(str(v)).quantize(Decimal('.001')) for v in r[:7])
        if key not in lookup: lookup[key]=len(keys); keys.append(tuple(map(float,key)))
        ids.append(lookup[key])
    assert len(ids)==1030 and len(keys)==428
    mem=defaultdict(dict)
    for r in read('membership.csv'):
        f=(int(r['seed']),int(r['fold'])); g=int(r['group']); assert g not in mem[f]
        mem[f][g]=r['partition']
    for f,parts in mem.items():
        assert set(parts)==set(range(428)); assert set(parts.values())=={'fit','cal','test'}
    for seed in (17,41,83):
        for group in range(428): assert sum(p[group]=='test' for f,p in mem.items() if f[0]==seed)==1
    pred=defaultdict(list); seen=set()
    for r in read('predictions.csv'):
        seed,fold,group,row=(int(r[k]) for k in ('seed','fold','group','row'))
        assert (seed,fold,row) not in seen; seen.add((seed,fold,row))
        assert ids[row]==group and mem[seed,fold][group]==r['partition']
        close(values[row][8],r['actual'])
        pred[seed,fold,group].append(r)
    for (seed,fold),parts in mem.items():
        for row,gg in enumerate(ids): assert ((seed,fold,row) in seen)==(parts[gg] in ('cal','test'))
    group_scores=defaultdict(list); distance_checks=0
    for r in read('group_scores.csv'):
        seed,fold,gg=(int(r[k]) for k in ('seed','fold','group'))
        rr=pred[seed,fold,gg]; assert len(rr)==int(r['rows'])
        fit=[keys[g] for g,p in mem[seed,fold].items() if p=='fit']
        sigma=[statistics.pstdev(col) or 1 for col in zip(*fit)]
        target=keys[gg]
        dist=min(math.sqrt(math.fsum(((a-b)/s)**2 for a,b,s in zip(target,k,sigma))) for k in fit)
        close(dist,r['distance']); distance_checks+=1
        close(statistics.mean(abs(float(z['hgb'])-float(z['knn'])) for z in rr),r['disagreement'])
        close(statistics.mean(abs(float(z['hgb'])-float(z['actual'])) for z in rr),r['error'])
        group_scores[seed,fold,r['partition']].append(r)
    count=0
    for r in read('risk.csv'):
        seed,fold=int(r['seed']),int(r['fold']); score=r['score']; lev=Fraction(r['target'])
        cal=group_scores[seed,fold,'cal']; test=group_scores[seed,fold,'test']
        cut=math.inf if lev==1 else sorted(float(x[score]) for x in cal)[math.ceil(lev*len(cal))-1]
        close(cut,r['threshold'])
        accepted=[float(x['error']) for x in test if float(x[score])<=cut]
        rejected=[float(x['error']) for x in test if float(x[score])>cut]
        errors=[float(x['error']) for x in test]; n=len(errors); k=len(accepted)
        assert n==int(r['groups']) and k==int(r['accepted'])
        close(sum(accepted),r['error_sum']); close(sum(rejected),r['rejected_error_sum'])
        close(statistics.mean(errors)*k,r['random_error_sum']); close(sum(sorted(errors)[:k]),r['oracle_error_sum'])
        top=sorted(errors,reverse=True)[math.ceil(n/4)-1]
        assert sum(v>=top for v in errors)==int(r['hard_groups'])
        assert sum(v>=top for v in rejected)==int(r['hard_rejected'])
        count+=1
    print(f'Independent audit PASS: {len(seen):,} held-out row predictions; {distance_checks:,} independent group distances/score/MAE checks; {count} risk records; 428 groups exactly once/seed on test.')
if __name__=='__main__': main()
