import unittest
import numpy as np
from metrics08 import collect,counts,summary

class Fake:
    def __init__(self,x):
        self.x=np.array(x)
    def max(self,dim):
        return Fake(self.x.max(dim)),Fake(self.x.argmax(dim))
    def cpu(self):
        return self
    def numpy(self):
        return self.x

class Metrics(unittest.TestCase):
    def test_pooling(self):
        a=np.array(counts(np.array([0,1,1]),np.array([.8,.5,.9]),np.array([0,0,-1]),np.ones(3,bool),.6))
        self.assertEqual(len(a),98)
        r=summary(2*a)
        self.assertEqual(r['points'],4)
        self.assertAlmostEqual(r['ece15'],.35)
        self.assertEqual(r['miou'],.25)
        self.assertEqual(r['coverage'],.5)
        self.assertEqual(r['pseudo_accuracy'],1.)
    def test_masks(self):
        p=Fake([[.2,.8],[.9,.1],[.3,.7]])
        masks={'gcra_kitti':np.array([1,1,0],bool),'gcra_suma':np.array([0,1,1],bool),
               'propagation_kitti':np.array([1,0,1],bool)}
        out=collect(dict.fromkeys([*masks,'source','tta'],p),masks,np.array([1,0,0]),np.ones(3,bool),.6)
        self.assertEqual(out['tta/common_pose'][-4],1)
        self.assertEqual(out['tta/common'][-4],0)
        self.assertEqual(out['tta/before_gcra_suma'],out['gcra_suma/transferred'])
