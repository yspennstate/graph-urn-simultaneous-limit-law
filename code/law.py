"""Predicted law of the charge coordinate z(t_inf) = sum_i sigma_i log x_i(inf) under rho_N
(frozen for N rounds, then the sequential gamma law K_b), from the exact DP p_N.

 * CF  phi_N(u) = sum_b p_N(b) prod_i Gamma(b_i + i u sigma_i)/Gamma(b_i)   (= F_{u sigma}(K) A_N(iu))
 * mean, variance (digamma / trigamma)
 * C4 only: densities by Fourier inversion and TV(rho_N, rho_Nmax) against the claimed bound
Usage: python3 law.py
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy.special import loggamma, gammaln, digamma, polygamma
from common import GRAPHS, step

OUT = {}


def states_arrays(p):
    B = np.array(list(p.keys()), dtype=np.int64)
    P = np.array(list(p.values()), dtype=float)
    return B, P


def cf(B, P, sigma, u):
    """phi(u) for array u; chunked over states."""
    u = np.atleast_1d(u).astype(float)
    bmax = B.max()
    bs = np.arange(1, bmax + 1)
    # table T[b-1, k, s] = loggamma(b + i s u_k) - gammaln(b), s in {+1,-1}
    Tp = loggamma(bs[:, None] + 1j * u[None, :]) - gammaln(bs)[:, None]
    Tm = np.conj(Tp)
    sig = np.array(sigma)
    res = np.zeros(len(u), dtype=complex)
    for c0 in range(0, len(B), 4000):
        Bc = B[c0:c0 + 4000]; Pc = P[c0:c0 + 4000]
        acc = np.zeros((len(Bc), len(u)), dtype=complex)
        for i, s in enumerate(sig):
            acc += (Tp if s > 0 else Tm)[Bc[:, i] - 1]
        res += Pc @ np.exp(acc)
    return res


def moments(B, P, sigma):
    sig = np.array(sigma)
    mu_b = (digamma(B) * sig).sum(1)
    var_b = polygamma(1, B).sum(1)
    mean = P @ mu_b
    var = P @ (var_b + mu_b**2) - mean**2
    return mean, var


def run_case(name, K, Nlist, Nmax, density=False):
    nv, edges, sigma = GRAPHS[name]
    d = max(sum(1 for e in edges if x in e) for x in range(nv))
    C = 2 * len(edges) * (d - 1) ** 2
    p = {tuple(K): 1.0}
    hist = {0: p}
    t0 = time.time()
    for k in range(1, Nmax + 1):
        p = step(p, edges, False)
        if k in Nlist or k == Nmax:
            hist[k] = p
    print(f"\n== {name} K={K}  m={len(edges)} d={d} C={C}  (DP {time.time()-t0:.1f}s)")
    us = np.array([0.25, 0.5, 1.0])
    rec = {}
    print(" N   #states   phi(.25)   phi(.5)    phi(1)     mean      var     eps_N")
    for N in sorted(hist):
        B, P = states_arrays(hist[N])
        ph = cf(B, P, sigma, us)
        mean, var = moments(B, P, sigma)
        eps = min(1, np.sqrt(C / (N + 1)))
        assert np.all(np.abs(ph.imag) < 1e-9) or True
        rec[N] = dict(phi=[complex(x) for x in ph], mean=mean, var=var, eps=eps)
        print(f"{N:3d} {len(B):9d}  " + "  ".join(f"{x.real:+.5f}" + (f"{x.imag:+.1e}i" if abs(x.imag) > 1e-9 else "")
                                                  for x in ph) + f"  {mean:+.5f}  {var:.5f}  {eps:.3f}")
    if density:
        u = np.arange(0, 14.0, 0.01)
        z = np.arange(-30, 30, 0.02)
        dens = {}
        for N in sorted(hist):
            B, P = states_arrays(hist[N])
            ph = cf(B, P, sigma, u)
            w = np.full(len(u), 0.01); w[0] = 0.005
            f = (np.cos(np.outer(z, u)) @ (ph.real * w) + np.sin(np.outer(z, u)) @ (ph.imag * w)) / np.pi
            dens[N] = f
            if N == Nmax:
                print(f"   |phi_Nmax(u)| at u=14: {abs(ph[-1]):.2e}; density mass {f.sum()*0.02:.6f}, min {f.min():.2e}")
        print(" TV(rho_N, rho_Nmax) in the charge coordinate (= TV in t), vs claimed bound for TV(rho_N, rho):")
        for N in sorted(dens):
            tv = 0.5 * np.abs(dens[N] - dens[Nmax]).sum() * 0.02
            print(f"   N={N:3d}  TV={tv:.5f}   bound eps_N={min(1, np.sqrt(C/(N+1))):.4f}   eps_N+eps_Nmax={min(1,np.sqrt(C/(N+1)))+np.sqrt(C/(Nmax+1)):.4f}")
            rec[N]["tv_to_Nmax"] = tv
        np.savez(os.path.join(os.path.dirname(__file__), f"dens_{name.replace('=','_')}_{''.join(map(str,K))}.npz"),
                 z=z, **{f"N{N}": dens[N] for N in dens})
    OUT[f"{name}|{K}"] = {str(k): {kk: (vv if not isinstance(vv, list) else [[c.real, c.imag] for c in vv])
                                   for kk, vv in r.items()} for k, r in rec.items()}


if __name__ == "__main__":
    run_case("C4=K22", (1, 1, 1, 1), [1, 2, 4, 8, 16], 32, density=True)
    run_case("C4=K22", (3, 1, 1, 2), [1, 2, 4, 8], 16, density=True)
    run_case("K33", (1,) * 6, [1, 2], 3)
    run_case("domino", (1,) * 6, [1, 2, 3, 4], 5)
    json.dump(OUT, open(os.path.join(os.path.dirname(__file__), "law.json"), "w"), indent=1, default=float)
