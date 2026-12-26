import unittest,math
from fractions import Fraction as F
import numpy as np
from study import cutoff,risk_report,distances,groups
class Tests(unittest.TestCase):
    def test_threshold_ties(self):
        self.assertEqual(cutoff([2,1,2,9],F(1,2)),2)
        self.assertTrue(math.isinf(cutoff([1,2],F(1))))
    def test_none(self):
        r=risk_report([{'s':1,'error':2},{'s':2,'error':4}],'s',0)
        self.assertEqual((r['accepted'],r['error_sum'],r['random_error_sum'],r['oracle_error_sum']),(0,0,0,0))
    def test_weighting(self):
        r=risk_report([{'s':1,'error':2},{'s':2,'error':4}],'s',1)
        self.assertEqual((r['accepted'],r['error_sum'],r['random_error_sum'],r['oracle_error_sum']),(1,2,3,2))
    def test_distance(self):
        x=np.array([[0,0],[2,0],[4,3]])
        self.assertEqual(distances(x,[0,1],[2])[0],math.sqrt(13))
    def test_overlap(self):
        with self.assertRaises(AssertionError): distances(np.array([[0,0],[2,0]]),[0],[0])
    def test_age_ignored(self):
        x=np.array([[1,2,3,4,5,6,7,28,15],[1,2,3,4,5,6,7,90,23]],float)
        ids,_=groups(x); self.assertEqual(list(ids),[0,0])
if __name__=='__main__': unittest.main()
