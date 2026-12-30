# The law of the limit of the graph-based Pólya urn on balanced bipartite graphs

Paper: [main.pdf](main.pdf)

Yitzchak Shmalo, December 2026.

DOI: https://doi.org/10.5281/zenodo.24856785

In the graph-based Pólya urn of Benaïm, Benjamini, Chen and Lima, every edge of a finite graph adds a ball to one of
its endpoints at each step, with probability proportional to the counts. On a connected balanced bipartite graph the
proportions converge to a point of a segment, and Lima (Stoch. Dyn. 16 (2016), Question 1) asked for the law of that
point. The paper shows that, when the segment is not a single point, the law is equivalent to Lebesgue measure on it.
Its density is the limit of explicit mixtures of log-gamma densities, with total variation error at most
sqrt(C/(k+1)) after k steps, and the paper finds the exponent of the probability of lying within δ of each endpoint.
The proof compares the urn with its one-edge-at-a-time version, whose limit law is explicit. On every finite
hypergraph whose polytope of possible limits is not a point, the limit law is equivalent to Lebesgue measure on its
relative interior. The paper gives no closed form for the density.

## Files

- `main.tex`, `main.pdf`: the paper.
- `code/`: the scripts that recompute every number in Section 7 and the polynomial A_1 after Proposition 6.4, with
  their recorded outputs; see `code/README.md`. Python 3 with numpy, scipy and sympy.

## License

Text: CC BY 4.0. Code: MIT.
