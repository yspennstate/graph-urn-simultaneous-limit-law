# Code for "The law of the limit of the graph-based Pólya urn on balanced bipartite graphs"

These scripts recompute every number in Section 7 (numerical illustration) and the polynomial A_1 after Proposition 6.4 of the paper.
They need Python 3 with numpy, scipy and sympy. Each script runs single-threaded on one core in under five minutes.
The recorded outputs are the `*.out` files next to the scripts.

Run the scripts in this order, from any directory:

| Script | Output | What it does | Paper |
|---|---|---|---|
| `exact.py` | `exact.out` | Exact rational arithmetic on the square C4 = K_{2,2} with unit counts: number of count vectors after 1, 2, 3 steps (15, 65, 175); A_1, A_2; A_k(i); the 16-outcome enumeration giving A_1(i) = 3/2; the identity A ≡ 1 for one sequential step and for a single edge; relative entropy of one step against the bound C/(n+1)^2 on random count vectors | Prop. 6.4, Lemma 3.1 |
| `polytope.py` | `polytope.out` | Point a and endpoints t_± of the segment for C4, K_{3,3}, the 2×3 grid and C6 | Sec. 7 |
| `law.py` | `law.out`, `law.json`, `dens_*.npz` | Exact DP for p_k (eq. (3)); characteristic function, mean and variance of z under ρ_k; densities on C4 by Fourier inversion; TV(ρ_k, ρ_max) | Prop. 6.1, Sec. 7 |
| `sim.py CASE` | `sim_CASE.out` | Simulates the urn (all edges at once, frozen counts) and the sequential urn, and compares Z_n = Σ η_i log B_i(n) with ρ_k and ρ_0 (CF, variance (incl. the digamma/trigamma estimator), KS, tails). CASE is one of `c4unit`, `c4asym`, `k33`, `domino`; needs `law.json` | Table 1 |
| `replicate_c4asym.py` | `replicate_c4asym.out` | Independent replicate of the mean of z on C4 with counts (3,1,1,2) | Sec. 7 check |
| `tail.py` | `tail.out` | Tail slopes of ρ_32 and ρ_16 on C4; needs `dens_*.npz` | Thm 1.1(c), Sec. 7 |

`common.py` holds the graphs and the exact one-step kernel. The 2×3 grid is called `domino` in the code.

Random seeds are fixed in the scripts. The simulations are illustrations and are not used in any proof.
