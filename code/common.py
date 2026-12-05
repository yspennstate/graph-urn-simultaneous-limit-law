"""Shared graph definitions and exact frozen-round transition kernel (independent edge choices,
counts frozen at the start of the round = BBCL / Lima model)."""
from fractions import Fraction
from collections import defaultdict

GRAPHS = {
    # name: (n_vertices, edges, sigma)
    "C4=K22": (4, [(0, 1), (1, 2), (2, 3), (3, 0)], (1, -1, 1, -1)),
    "K33": (6, [(i, j) for i in (0, 1, 2) for j in (3, 4, 5)], (1, 1, 1, -1, -1, -1)),
    # 2x3 grid ("domino"): vertices (r,c)->3r+c ; parity classes
    "domino": (6, [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)], (1, -1, 1, -1, 1, -1)),
    "C6": (6, [(i, (i + 1) % 6) for i in range(6)], (1, -1, 1, -1, 1, -1)),
}


def check_bipartite(nv, edges, sigma):
    assert sum(sigma) == 0
    for i, j in edges:
        assert sigma[i] == -sigma[j]


def round_kernel(b, edges, exact=True):
    """Distribution of the increment vector u in one frozen round from counts b:
    coefficients of prod_r (sum_{i in r} b_i y_i)/(sum_{i in r} b_i)."""
    nv = len(b)
    dist = {tuple([0] * nv): Fraction(1) if exact else 1.0}
    for (i, j) in edges:
        S = b[i] + b[j]
        pi = Fraction(b[i], S) if exact else b[i] / S
        pj = 1 - pi
        new = defaultdict(lambda: Fraction(0) if exact else 0.0)
        for u, p in dist.items():
            ui = list(u); ui[i] += 1; new[tuple(ui)] += p * pi
            uj = list(u); uj[j] += 1; new[tuple(uj)] += p * pj
        dist = dict(new)
    return dist


def step(pj, edges, exact=True):
    out = defaultdict(lambda: Fraction(0) if exact else 0.0)
    for b, p in pj.items():
        for u, w in round_kernel(b, edges, exact).items():
            out[tuple(x + y for x, y in zip(b, u))] += p * w
    return dict(out)


def p_N(K, edges, N, exact=True):
    p = {tuple(K): Fraction(1) if exact else 1.0}
    hist = [p]
    for _ in range(N):
        p = step(p, edges, exact)
        hist.append(p)
    return hist
