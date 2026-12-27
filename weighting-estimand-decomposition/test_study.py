from fractions import Fraction as F
import unittest
from study import estimates,decompose,group_estimates,stratum

class Controls(unittest.TestCase):
    def test_unequal_group_weights(self):
        v=list(map(F,[0,6,6,6]));g={'a':[0],'b':[1,2,3]};a={'a':{0:[0]},'b':{0:[1,2],1:[3]}}
        self.assertEqual(estimates(v,g,a)[:3],(F(9,2),F(3),F(3)))
    def test_hierarchical_age_weights(self):
        v=list(map(F,[0,0,9,12]));g={'a':[0,1,2],'b':[3]};a={'a':{0:[0,1],1:[2]},'b':{0:[3]}}
        self.assertEqual(estimates(v,g,a)[:3],(F(21,4),F(15,2),F(33,4)))
    def test_exact_covariance_and_contribution(self):
        v=list(map(F,[0,6,6,6]));g={'a':[0],'b':[1,2,3]};a={'a':{0:[0]},'b':{0:[1,2],1:[3]}}
        vals,parts=decompose(v,g,a);self.assertEqual(vals[3],F(3,2));self.assertEqual(vals[4],F(3));self.assertEqual(vals[5],F(3,2));self.assertEqual(sum(r[-1] for r in parts),vals[3])
    def test_negative_and_zero_group_contrasts(self):
        v=list(map(F,[-2,1,-1,3]));g={'a':[0],'b':[1,2],'c':[3]};a={k:{0:ids} for k,ids in g.items()}
        vals,_=decompose(v,g,a);self.assertEqual(vals[-3:],(1,1,1))
    def test_strata_boundary(self):
        self.assertEqual([stratum(i) for i in (1,2,3,4,7,8,20)],['1','2-3','2-3','4-7','4-7','8+','8+'])
    def test_zero_difference(self):
        g={'a':[0],'b':[1,2]};a={k:{0:ids} for k,ids in g.items()};vals,_=decompose([F(0)]*3,g,a);self.assertEqual(vals[:7],(F(0),)*7);self.assertEqual(vals[-3:],(0,0,2))

if __name__=='__main__':unittest.main()
