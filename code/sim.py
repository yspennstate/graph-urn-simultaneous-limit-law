"""Direct simulation of the graph-based Polya urn (BBCL / Lima): every edge adds one ball to one endpoint,
chosen independently with prob. proportional to counts frozen at the start of the round ('frozen');
and the sequential version ('seq': edges in a fixed order, counts updated immediately).
Compares the law of Z_n = sum sigma_i log b_i(n) (-> z(t_inf)) with rho_N (exact CF from law.json,
and samples of rho_N obtained as: N frozen rounds, then independent Gamma(b_i(N)) draws -- formula (4)).
Usage: python3 sim.py CASE   (CASE in c4unit c4asym k33 domino)
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy.stats import ks_2samp
from scipy.special import loggamma, gammaln, digamma, polygamma
from common import GRAPHS

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {
    "c4unit": ("C4=K22", (1, 1, 1, 1), 200000, 4000),
    "c4asym": ("C4=K22", (3, 1, 1, 2), 200000, 4000),
    "k33": ("K33", (1,) * 6, 200000, 2000),
    "domino": ("domino", (1,) * 6, 200000, 2000),
}


def simulate(edges, K, R, n, mode, rng, checkpoints=()):
    b = np.tile(np.array(K, dtype=float), (R, 1))
    snaps = {}
    for k in range(1, n + 1):
        U = rng.random((R, len(edges)))
        if mode == "frozen":
            inc = np.zeros_like(b)
            for r, (i, j) in enumerate(edges):
                ch = U[:, r] < b[:, i] / (b[:, i] + b[:, j])
                inc[:, i] += ch; inc[:, j] += ~ch
            b += inc
        else:
            for r, (i, j) in enumerate(edges):
                ch = U[:, r] < b[:, i] / (b[:, i] + b[:, j])
                b[:, i] += ch; b[:, j] += ~ch
        if k in checkpoints:
            snaps[k] = b.copy()
    return b, snaps


def Zof(b, sigma):
    return np.log(b) @ np.array(sigma, dtype=float)


def ecf(Z, u):
    return np.array([np.mean(np.exp(1j * x * Z)) for x in u])


def rb_cf(b, sigma, u):
    """Rao-Blackwellised CF of rho_N from simulated b(N): mean of prod Gamma(b+iu s)/Gamma(b)."""
    s = np.array(sigma, dtype=float)
    return np.array([np.mean(np.exp((loggamma(b + 1j * x * s) - gammaln(b)).sum(1))) for x in u])


def main(case):
    name, K, R, n = CASES[case]
    nv, edges, sigma = GRAPHS[name]
    rng = np.random.default_rng(20261205 + list(CASES).index(case))
    us = np.array([0.25, 0.5, 1.0])
    law = json.load(open(os.path.join(HERE, "law.json")))[f"{name}|{tuple(K)}"]
    Nex = max(int(k) for k in law)
    phi_ex = {int(k): np.array([complex(*c) for c in v["phi"]]) for k, v in law.items()}
    print(f"== {case}: {name} K={K}, R={R} runs, n={n} rounds; exact rho_N available for N<={Nex}")

    t0 = time.time()
    bF, snF = simulate(edges, K, R, n, "frozen", rng, checkpoints=(n // 4,))
    t1 = time.time()
    bS, _ = simulate(edges, K, R, n, "seq", rng)
    t2 = time.time()
    print(f"   sim times: frozen {t1-t0:.0f}s, sequential {t2-t1:.0f}s")
    ZF, ZF4, ZS = Zof(bF, sigma), Zof(snF[n // 4], sigma), Zof(bS, sigma)
    sn2F = (1 / bF).sum(1).mean()
    # samples of rho_N via formula (4)
    Nbig = 64
    Rh = 100000
    samp = {}
    for N in (0, 1, 2, Nbig):
        bN, _ = simulate(edges, K, Rh, N, "frozen", rng) if N > 0 else (np.tile(np.array(K, float), (Rh, 1)), None)
        G = rng.gamma(bN)
        samp[N] = Zof(G, sigma)
        if N == Nbig:
            phi_big = rb_cf(bN, sigma, us)
    print(f"   rho_{Nbig} CF (Rao-Blackwellised, {Rh} frozen runs of {Nbig} rounds): "
          + "  ".join(f"{x.real:+.4f}" for x in phi_big))
    se = np.sqrt(0.5 / R)
    print(f"   empirical CF (s.e. ~{se:.4f}) at u={list(us)}")
    print(f"     frozen sim  Z_n   : " + "  ".join(f"{x.real:+.4f}{x.imag:+.4f}i" for x in ecf(ZF, us)))
    print(f"     frozen sim  Z_n/4 : " + "  ".join(f"{x.real:+.4f}{x.imag:+.4f}i" for x in ecf(ZF4, us)))
    print(f"     sequential  Z_n   : " + "  ".join(f"{x.real:+.4f}{x.imag:+.4f}i" for x in ecf(ZS, us)))
    for N in sorted(phi_ex):
        print(f"     exact rho_{N:<3d}     : " + "  ".join(f"{x.real:+.4f}{x.imag:+.4f}i" for x in phi_ex[N]))
    def rbvar(b):
        """Var of the hybrid law 'run to n, then gamma variables' (= rho_n for the urn, rho_0 for the sequential urn):
        E sum_i psi'(B_i(n)) + Var sum_i eta_i psi(B_i(n))."""
        s_ = np.array(sigma, dtype=float)
        return polygamma(1, b).sum(1).mean() + (digamma(b) @ s_).var()
    print(f"   Var (digamma/trigamma estimator): frozen sim {rbvar(bF):.4f}; sequential sim {rbvar(bS):.4f}; "
          f"plain sample Var(Z_n): frozen {ZF.var():.4f}, sequential {ZS.var():.4f}")
    vF = ZF.var() + sn2F
    print(f"   Var: frozen sim Var(Z_n)+E s_n^2 = {vF:.4f} (s_n^2~{sn2F:.4f}); sequential sim {ZS.var()+(1/bS).sum(1).mean():.4f}; "
          f"exact rho_0 {law['0']['var']:.4f}, rho_{Nex} {law[str(Nex)]['var']:.4f}")
    print(f"   mean: frozen sim {ZF.mean():+.4f}, seq sim {ZS.mean():+.4f}, exact rho_0 {law['0']['mean']:+.4f}, rho_{Nex} {law[str(Nex)]['mean']:+.4f}  (s.e. ~{np.sqrt(vF/R):.4f})")
    print("   two-sample KS distances (D, p-value):")
    for N in sorted(samp):
        a = ks_2samp(ZF, samp[N]); c = ks_2samp(ZS, samp[N])
        print(f"     vs rho_{N:<3d}: frozen sim D={a.statistic:.4f} p={a.pvalue:.2g}   | sequential sim D={c.statistic:.4f} p={c.pvalue:.2g}")
    a = ks_2samp(ZF, ZS)
    print(f"     frozen sim vs sequential sim: D={a.statistic:.4f} p={a.pvalue:.2g}")
    print("   left/right tails P(Z<-u), P(Z>u):  frozen sim | rho_64 samples | rho_0")
    for u in (2, 4, 6):
        print(f"     u={u}: {np.mean(ZF<-u):.4f} {np.mean(ZF>u):.4f} | {np.mean(samp[Nbig]<-u):.4f} {np.mean(samp[Nbig]>u):.4f} | "
              f"{np.mean(samp[0]<-u):.4f} {np.mean(samp[0]>u):.4f}")
    print(f"   total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
