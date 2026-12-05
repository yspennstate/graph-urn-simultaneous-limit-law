"""Endpoint exponent (5) on the unit-seed square: Pr(t-t_- < delta) = Pr(Z < 2 log delta + O(1)); claim: exponent
l_+ * min_{+}K_i = 2*1 = 2, i.e. log Pr(Z<-u)/u -> -1. Uses the exact rho_32 density (law.py); and the (3,1,1,2) case:
left exponent l_+*min(K_0,K_2)=2*1 -> slope -1/2 per unit of 2log(delta)... reported as the slope of log Pr(Z<-u) in u
(expected -min_{+}K = -1) and of log Pr(Z>u) (expected -min_{-}K = -1)."""
import numpy as np, os
H=os.path.dirname(os.path.abspath(__file__))
for f in ["dens_C4_K22_1111.npz","dens_C4_K22_3112.npz"]:
    d=np.load(os.path.join(H,f)); z=d["z"]; key=max((k for k in d.files if k[0]=="N"), key=lambda k:int(k[1:]))
    g=np.clip(d[key],0,None); F=np.cumsum(g)*0.02; S=F[-1]-F
    print(f, key)
    for u in (4,8,12,16,20):
        i=np.searchsorted(z,-u); j=np.searchsorted(z,u)
        sl=(np.log(F[i+50])-np.log(F[i-50]))/(z[i+50]-z[i-50]); sr=(np.log(S[j+50])-np.log(S[j-50]))/(z[j+50]-z[j-50])
        print(f"  u={u:2d}: dlogP(Z<-u)/du={sl:+.3f}  dlogP(Z>u)/du={-sr:+.3f}   (log P/u: {np.log(F[i])/u:+.3f}, {np.log(S[j])/u:+.3f})")
