"""Maximizing polytope (units of balls per round) for each graph: maximize sum_r log a_r - sum_i a_i, a>=0.
Then segment a + t sigma, endpoints t-, t+ (claim's formulas)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy.optimize import minimize
from common import GRAPHS
def maxpoint(nv, edges):
    f = lambda a: -(sum(np.log(a[i]+a[j]) for i,j in edges) - a.sum())
    r = minimize(f, np.ones(nv), bounds=[(1e-12,None)]*nv, method='L-BFGS-B', options=dict(ftol=1e-15,gtol=1e-12))
    return r.x
for name,(nv,edges,sigma) in GRAPHS.items():
    a = maxpoint(nv, edges); s=np.array(sigma)
    tm = -min(a[s==1]); tp = min(a[s==-1])
    q = [sum(1/(a[i]+a[j]) for (i,j) in edges if k in (i,j)) for k in range(nv)]
    print(f"{name}: a={np.round(a,6)} sum={a.sum():.6f} m={len(edges)}  t-={tm:.6f} t+={tp:.6f}  rates q={np.round(q,6)}")
