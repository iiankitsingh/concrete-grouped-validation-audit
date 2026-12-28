"""Independent bookkeeping and calibrated threshold tests."""
import importlib.util
import json
import math
import unittest
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("group_interval_study", HERE / "study.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)

class Tests(unittest.TestCase):
    def test_rank_inclusive_and_infinite(self):
        for n in range(1, 23):
            values = list(range(n, 0, -1))
            for p in (Fraction(4,5), Fraction(9,10), Fraction(19,20)):
                rank = ((n+1)*p.numerator + p.denominator-1)//p.denominator
                expected = rank if rank <= n else math.inf
                self.assertEqual(s.conformal_cutoff(values,p),expected)
        self.assertEqual(s.conformal_cutoff([2]*10,Fraction(4,5)),2)

    def test_invalid_score(self):
        for scores in ([], [float('nan')],[-1],[float('inf')],[[1,2]]):
            with self.assertRaises(ValueError):s.conformal_cutoff(scores,Fraction(4,5))

    def test_group_max_and_closed_interval(self):
        group=np.array([3,3,3,5,8,8]); error=np.array([0.,1.,3.,2.,2.,2.])
        np.testing.assert_array_equal(s.group_max(error,group),[3.,2.,2.])
        c=s.counts(error,group,2.)
        self.assertEqual((c['rows'],c['row_hits'],c['groups'],c['whole_group_hits']),(6,5,3,2))
        self.assertAlmostEqual(c['group_fraction_sum'],8/3)
        self.assertEqual(c['strata']['1'],{'groups':1,'hits':1})
        self.assertEqual(c['strata']['2-4'],{'groups':2,'hits':1})
        self.assertEqual((c['row_width_sum'],c['group_width_sum']),(24.,12.))

    def test_group_disjoint_partition(self):
        d,_=s.load(HERE.parent/'data/source.zip'); g=s.group_ids(s.keys(d)[0])
        for seed in s.SEEDS:
            seen=[]
            for fold,fit,cal,test in s.partition(d,g,seed):
                partitions=[set(g[ids]) for ids in (fit,cal,test)]
                self.assertTrue(all(not (partitions[i]&partitions[j]) for i,j in ((0,1),(0,2),(1,2))))
                self.assertEqual(len(set(fit)|set(cal)|set(test)),1030)
                seen.extend(test)
            self.assertEqual(sorted(seen),list(range(1030)))

    def test_report_coverage_and_ranks(self):
        report=json.loads((HERE/'results.json').read_text()); records=report['records']
        self.assertEqual(len(records),180)
        for row in records:
            n=row['n_scores']; p=Fraction(row['level']); rank=((n+1)*p.numerator+p.denominator-1)//p.denominator
            self.assertEqual(row['rank'],rank)
            self.assertEqual(n,row['n_cal_rows'] if row['method']=='pooled-row' else row['n_cal_groups'])
            self.assertLessEqual(row['whole_group_hits'],row['groups'])
            self.assertLessEqual(row['row_hits'],row['rows'])
            self.assertEqual(sum(x['groups'] for x in row['strata'].values()),row['groups'])
            self.assertEqual(sum(x['hits'] for x in row['strata'].values()),row['whole_group_hits'])
        for key, result in report['summary'].items():
            name,method,level=key.split('/',2)
            rs=[r for r in records if (r['model'],r['method'],r['level'])==(name,method,level)]
            self.assertEqual(len(rs),15); p=result['pooled']
            self.assertEqual(p['rows'],3090); self.assertEqual(p['groups'],1284)
            self.assertAlmostEqual(p['row_coverage'],sum(r['row_hits'] for r in rs)/3090)
            self.assertAlmostEqual(p['whole_group_coverage'],sum(r['whole_group_hits'] for r in rs)/1284)
            self.assertAlmostEqual(p['group_macro_row_coverage'],sum(r['group_fraction_sum'] for r in rs)/1284)
            self.assertAlmostEqual(p['row_mean_width'],sum(2*r['cutoff']*r['rows'] for r in rs)/3090)
            self.assertAlmostEqual(p['group_mean_width'],sum(2*r['cutoff']*r['groups'] for r in rs)/1284)
            for levelset in result['by_seed'].values():self.assertEqual((levelset['rows'],levelset['groups']),(1030,428))

    def test_calibration_scores_independent_refit_first_fold(self):
        from threadpoolctl import threadpool_limits
        d,_=s.load(HERE.parent/'data/source.zip');g=s.group_ids(s.keys(d)[0]); _, fit,cal,test=next(s.partition(d,g,17))
        report=json.loads((HERE/'results.json').read_text()); records=report['records']
        for name in s.MODELS:
            with threadpool_limits(limits=1):
                e=s.model(name).fit(d[fit,:8],d[fit,8]); calerr=abs(e.predict(d[cal,:8])-d[cal,8]); te=abs(e.predict(d[test,:8])-d[test,8])
            groups={int(k):[] for k in g[cal]}
            for k,v in zip(g[cal],calerr):groups[int(k)].append(v)
            for method, scores in [('pooled-row',list(calerr)),('recipe-max',[max(v) for v in groups.values()])]:
                for p in s.LEVELS:
                    expected=sorted(scores)[((len(scores)+1)*p.numerator+p.denominator-1)//p.denominator-1]
                    r=next(r for r in records if (r['seed'],r['fold'],r['model'],r['method'],r['level'])==(17,0,name,method,str(p)))
                    self.assertAlmostEqual(r['cutoff'],expected,places=10)
                    self.assertEqual(r['row_hits'],sum(v<=expected for v in te))
                    self.assertEqual(r['whole_group_hits'],sum(all(v<=expected for k,v in zip(g[test],te) if k==group) for group in set(g[test])))

if __name__=='__main__':unittest.main()
