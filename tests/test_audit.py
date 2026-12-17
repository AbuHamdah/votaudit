"""No imaging data or internet access needed."""
import itertools
import unittest
import numpy as np
from votaudit import audit, audit_study, decompose, pairs, compare_pairs
from votaudit.study import _counts, _nnls


def population(k, v):
    # Synthetic rows with an exactly prescribed empirical covariance.
    ref = np.arange(2*k)%2
    run = np.arange(2*k)//2
    p,h,t,e = v
    cov = p+h*(ref[:,None]==ref)+t*(run[:,None]==run)+e*np.eye(2*k)
    a = np.linalg.cholesky(cov).T
    return (np.vstack((a,-a))*np.sqrt((4*k-1)/2)).reshape(4*k,k,2)


class Study(unittest.TestCase):
    def test_prescribed(self):
        for k in (2,3,4,8):
            v = [.1,.2,.3,.4]
            x = population(k,v)
            z = audit_study(x,bootstrap=0)
            np.testing.assert_allclose([a["raw"] for a in z["components"].values()], v)
            self.assertEqual(z["projections"]["fixedA"]["runs"]["estimate"],10)
            self.assertEqual(z["projections"]["fixedmean"]["runs"]["estimate"],10)
            self.assertEqual(z["projections"]["random2"]["runs"]["estimate"],np.inf)
            self.assertAlmostEqual(z["projections"]["random2"]["limit"]["estimate"],.5)

    def test_bootstrap(self):
        x=population(4,[.4,.1,.2,.3])
        first=audit_study(x,bootstrap=131,seed=17)
        self.assertEqual(first,audit_study(x,bootstrap=131,seed=17))
        grid = np.random.default_rng(33).normal(size=(1,4,2))
        second=audit_study(x+grid,bootstrap=131,seed=17)
        for key,comp in first["components"].items():
            for field in ("estimate","lower","upper"):
                self.assertAlmostEqual(comp["share"][field],second["components"][key]["share"][field])

    def test_boundary(self):
        raw,x=_nnls(np.array([[.1,.8,.8,.2]]),2)
        self.assertLess(raw[0,0],0)
        self.assertAlmostEqual(x[0,0],0)
        self.assertGreater(np.abs(x-np.maximum(raw,0)).max(),.01)
        for a,b,c,k in ((.5,0,.5,4),(.08,.02,.1,np.inf),(.08,.02,0,1),
                        (0,0,1,np.inf),(.42,.05,.34,7)):
            self.assertEqual(float(_counts(a,b,c,.8)),k)

    def test_invalid(self):
        for bad in (np.zeros((5,2,2)),np.ones((1,2,2)),np.zeros((5,3,3)),np.full((6,2,2),np.nan)):
            with self.assertRaises(ValueError):
                audit_study(bad)
        with self.assertRaises(ValueError):
            audit_study(population(4,[.1,.2,.3,.4]),bootstrap=-1)


class Decisions(unittest.TestCase):
    def test_enumerate_all_binary_grids(self):
        x=np.array(list(itertools.product([0,1], repeat=8)))
        r=decompose(x.reshape(-1,2,2,2),individual=True)
        left,right=np.triu_indices(8,1)
        f=(x[:,left]!=x[:,right]).mean(1)
        np.testing.assert_allclose(r["by_reader"]["disagreement"], f)
        np.testing.assert_allclose(sum(np.array(v) for v in r["by_reader"]["contributions"].values()),f)

    def test_xor(self):
        x=np.repeat(np.array([[[0,1],[1,0]]])[:,:,:,None],2,axis=-1)
        r=decompose(x)
        self.assertAlmostEqual(r["disagreement"],4/7)
        np.testing.assert_allclose(list(r["shares"].values()),[.5,.5,0.])
        self.assertTrue(all(v is None for v in decompose(x*0)["shares"].values()))

    def test_mixed_levels(self):
        x=np.random.default_rng(99).integers(2,size=(7,2,2,12))
        a=decompose(x,["run","task","proc"])
        b=decompose(x.transpose(0,3,2,1),["proc","task","run"])
        for key,val in a["shares"].items():
            self.assertAlmostEqual(b["shares"][key],val)
        for bad in [np.ones((7,1)), np.full((5,2),.9)]:
            with self.assertRaises(ValueError):
                decompose(bad)

    def test_pair_table(self):
        x=np.array([[1,3],[3,1],[2,2],[4,4]])
        y=np.array([1,1,0,0])
        z=pairs(x,y)
        self.assertEqual([z[t]for t in ("both_correct","losses","gains","both_wrong")],[2,1,1,0])
        after=pairs(x[:,[0,0]],y)
        result=compare_pairs(z,after)
        self.assertTrue(result["stable_error_increased"])
        self.assertAlmostEqual(result["change_in_stable_error"],
                               result["required_auc_change"]-result["delta_mean_auc"])
        x[0,0]=2
        with self.assertRaises(ValueError):
            pairs(x,y)
        self.assertEqual(pairs(x,y,ties="exclude")["excluded"],1)

    def test_combined(self):
        x=np.random.default_rng(11).normal(size=(40,2,2))
        z=audit(x,labels=np.arange(40)%2,threshold=0,bootstrap=5)
        self.assertEqual(z["pairs"]["pairs"],400)
        self.assertEqual(z["decisions"]["settings"],4)
        self.assertAlmostEqual(sum(z["decisions"]["contributions"].values()),
                               z["decisions"]["disagreement"])


if __name__=="__main__":
    unittest.main()
