"""Independent replicate for C4 seeds (3,1,1,2): frozen-urn mean/var of Z_n in 4 independent batches
(different RNG seed from sim.py) vs the exact rho_N mean (digamma mixture) and a Rao-Blackwellised rho_64 mean."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy.special import digamma, polygamma
from common import GRAPHS
from sim import simulate, Zof
nv, edges, sigma = GRAPHS["C4=K22"]; K=(3,1,1,2); s=np.array(sigma,float)
rng = np.random.default_rng(777)
means=[]; vars_=[]
for batch in range(4):
    b,_ = simulate(edges,K,100000,3000,"frozen",rng)
    Z = Zof(b,sigma); means.append(Z.mean()); vars_.append(Z.var()+(1/b).sum(1).mean())
    print(f"batch {batch}: mean {means[-1]:+.4f}  var {vars_[-1]:.4f}", flush=True)
m=np.mean(means); se=np.std(means,ddof=1)/2
print(f"pooled frozen mean {m:+.4f} +- {se:.4f} (batch s.e.); pooled var {np.mean(vars_):.4f}")
b64,_ = simulate(edges,K,200000,64,"frozen",rng)
mu = digamma(b64)@s; v = polygamma(1,b64).sum(1)
print(f"rho_64 (RB, 200000 runs): mean {mu.mean():+.4f} +- {mu.std()/np.sqrt(len(mu)):.4f}; var {v.mean()+mu.var():.4f}")
