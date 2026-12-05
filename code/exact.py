"""Exact rational checks of the finite claims on the unit-seed square C4 = K_{2,2}:
 * 16 orientations -> 15 distinct count vectors after one round; 65 states after two rounds
 * A_1(v) = 1 - 15/32 v^2 + 1/32 v^4 ; A_2(v)
 * ratio E_f F_sigma(b(1)) / F_sigma(K) = A_1(i) = 3/2 (vs 1 for sequential)
 * single-edge ratio = 1 (frozen == sequential for one edge)
 * KL(frozen round || sequential round) <= C/(n+1)^2, bound (3), exact on random states
"""
import sys, os, random, math
sys.path.insert(0, os.path.dirname(__file__))
from fractions import Fraction
import sympy as sp
from common import GRAPHS, p_N, round_kernel, check_bipartite

v = sp.symbols('v')


def A_poly(pN, K, sigma):
    tot = 0
    for b, p in pN.items():
        term = sp.Rational(p.numerator, p.denominator)
        for i, (Ki, bi) in enumerate(zip(K, b)):
            for j in range(Ki, bi):
                term *= (1 + sigma[i] * v / j)
        tot += term
    return sp.expand(tot)


nv, edges, sigma = GRAPHS["C4=K22"]
check_bipartite(nv, edges, sigma)
K = (1, 1, 1, 1)
hist = p_N(K, edges, 3)
print("C4 unit seeds: #states after rounds 0..3:", [len(h) for h in hist])
A1 = A_poly(hist[1], K, sigma)
A2 = A_poly(hist[2], K, sigma)
A3 = A_poly(hist[3], K, sigma)
print("A_1(v) =", A1)
print("claimed  1 - 15/32 v^2 + 1/32 v^4 ; match:", sp.simplify(A1 - (1 - sp.Rational(15, 32) * v**2 + sp.Rational(1, 32) * v**4)) == 0)
print("A_2(v) =", A2)
print("A_N(i) = E_f F_sigma(b(N))/F_sigma(K):", [sp.nsimplify(sp.expand(A.subs(v, sp.I))) for A in (A1, A2, A3)])
# the 16 equally likely outcomes of one frozen step from unit seeds, grouped by gain vector,
# with the value of prod_i prod_{j=1}^{g_i} (1 + eta_i v / j) at v = i  (hand-checkable proof of A_1(i) = 3/2)
import itertools
classes = {}
for ch in itertools.product((0, 1), repeat=4):
    g = [0] * 4
    for e_, c_ in zip(edges, ch):
        g[e_[c_]] += 1
    classes[tuple(g)] = classes.get(tuple(g), 0) + 1
tot = 0
for g, c in sorted(classes.items()):
    f = 1
    for i, gi in enumerate(g):
        for j in range(1, gi + 1):
            f *= (1 + sigma[i] * sp.I / j)
    f = sp.expand(f); tot += c * f
    print("  gain", g, "x", c, " value at v=i:", f)
print("  sum of the 16 values:", sp.expand(tot), " -> A_1(i) =", sp.expand(tot) / 16)
# sequential version: F_theta is a martingale, ratio must be 1 -- check by exact sequential round
def seq_round(b, edges):
    dist = {tuple(b): Fraction(1)}
    for (i, j) in edges:
        new = {}
        for c, p in dist.items():
            S = c[i] + c[j]
            for k in (i, j):
                cc = list(c); cc[k] += 1; cc = tuple(cc)
                new[cc] = new.get(cc, 0) + p * Fraction(c[k], S)
        dist = new
    return dist
sq = seq_round(K, edges)
print("sequential one round: A(i) =", sp.nsimplify(sp.expand(A_poly(sq, K, sigma).subs(v, sp.I))), "(expected 1)")
# check martingale for generic theta*sigma, sequential: A(v) identically 1?
print("sequential A(v) identically:", A_poly(sq, K, sigma))

# single edge
e1 = [(0, 1)]
for K1 in [(1, 1), (2, 3), (5, 1)]:
    h = p_N(K1, e1, 2)
    print("single edge K=", K1, "A_1(v)=", A_poly(h[1], K1, (1, -1)), " A_2(v)=", A_poly(h[2], K1, (1, -1)))

# KL bound (3): exact KL(P_f round || Q round) for random states at round n
def kl_round(b, edges):
    # enumerate all choice vectors; frozen: independent b_i/S; sequential: in given order with updates
    m = len(edges)
    tot = 0.0
    for mask in range(1 << m):
        c = list(b); pf = 1.0; q = 1.0
        for r, (i, j) in enumerate(edges):
            k = i if (mask >> r) & 1 else j
            pf *= b[k] / (b[i] + b[j])
            q *= c[k] / (c[i] + c[j])
            c[k] += 1
        tot += pf * math.log(pf / q)
    return tot

random.seed(1)
for name in ["C4=K22", "K33", "domino"]:
    nv, edges, sigma = GRAPHS[name]
    d = max(sum(1 for e in edges if x in e) for x in range(nv))
    C = 2 * len(edges) * (d - 1) ** 2
    worst = 0.0
    for trial in range(300):
        n = random.choice([0, 1, 2, 5, 20, 100])
        # random reachable-like state: start at ones, add n rounds of random awards
        b = [1] * nv
        for _ in range(n):
            for (i, j) in edges:
                b[random.choice((i, j))] += 1
        kl = kl_round(b, edges)
        worst = max(worst, kl * (n + 1) ** 2 / C)
    print(f"{name}: m={len(edges)} d={d} C={C}; max over 300 states of KL*(n+1)^2/C = {worst:.4f} (claim: <=1)")
