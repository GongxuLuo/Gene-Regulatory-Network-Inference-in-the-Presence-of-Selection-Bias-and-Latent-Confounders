# Two-stage structure learning that skips the FGES forward (edge-adding) phase,
# which is where the memory blowup happens at p=5000: instead of scoring pairs
# with BIC to add edges, we
#
#   1. estimate an undirected Markov network from the precision matrix
#      (partial correlations thresholded by effect size + Fisher-z), then
#   2. hand that graph to BES (edu.cmu.tetrad.search.utils.Bes), which is
#      exactly the backward/delete half of FGES, to prune and orient.
#
# BES memory scales with the Markov network's edges rather than with all
# p*(p-1)/2 candidate pairs, so the JVM heap stays small. The undirected
# starting graph is legal input: FGES's own forward phase also leaves edges
# undirected until the final Meek pass, and BES re-orients after each delete.
#
# Usage (matches the SLURM setup of run_continuous*.py):
#   PYTETRAD_JVM_XMX=48g python run_markov_bes.py \
#       --data non_targeting_random_20000x5000_log1p_cp10k.csv \
#       --out non-target-ske-5000-bes.csv --penalty 20

import argparse
import time
from statistics import NormalDist

import numpy as np
import pandas as pd

# NOTE: pytetrad.tools.translate starts the JVM on import, and mixing a live
# JVM with numpy's threaded BLAS on large matrices can segfault. All Java
# imports therefore happen inside run_bes(), only after the numpy-heavy
# Markov network stage is finished.


def blocked_covariance(values, ddof=1):
    # Two-pass covariance accumulated over row blocks, same as
    # translate.pandas_data_to_tetrad_covariance: avoids materializing a
    # centered copy of the full n x p frame.
    n, p = values.shape
    means = values.mean(axis=0)
    cov = np.zeros((p, p), dtype=np.float64)
    block_rows = max(1, int(64e6 // max(p, 1)))
    for start in range(0, n, block_rows):
        block = values[start:start + block_rows] - means
        cov += block.T @ block
    cov /= (n - ddof)
    return cov


def markov_network(cov, n, pc_threshold, alpha, ridge, max_degree):
    """Boolean upper-triangular adjacency of the Markov network.

    An edge i--j is kept when the partial correlation (off-diagonal of the
    scaled inverse covariance) clears both the effect-size threshold and the
    Bonferroni-corrected Fisher-z critical value. With n in the tens of
    thousands the z test is nearly vacuous, so pc_threshold is what actually
    controls density.
    """
    p = cov.shape[0]
    if ridge > 0:
        cov = cov + ridge * np.eye(p)
    precision = np.linalg.inv(cov)
    d = np.sqrt(np.diag(precision))
    pcor = -precision / np.outer(d, d)
    np.fill_diagonal(pcor, 0.0)

    # Fisher-z critical partial correlation, conditioning on the other p-2
    # variables, Bonferroni-corrected over all pairs.
    dof = n - (p - 2) - 3
    if alpha <= 0:
        print("Fisher-z test disabled (alpha <= 0); using pc_threshold alone.")
        r_crit = 0.0
    elif dof > 0:
        z_crit = NormalDist().inv_cdf(1 - (alpha / (p * (p - 1) / 2)) / 2)
        r_crit = np.tanh(z_crit / np.sqrt(dof))
    else:
        print(f"WARNING: n={n} too small for Fisher-z with p={p} conditioning "
              f"variables; using pc_threshold alone.")
        r_crit = 0.0
    threshold = max(pc_threshold, r_crit)
    print(f"partial-correlation threshold: effect-size={pc_threshold}, "
          f"fisher-z critical={r_crit:.5f} -> using {threshold:.5f}")

    adj = np.abs(pcor) >= threshold

    if max_degree > 0:
        # Mutual top-k: keep i--j only if j is among i's k strongest partners
        # AND vice versa. Guarantees every node's degree <= max_degree, which
        # bounds BES's NaYX subset enumeration (2^|NaYX| per delete).
        strength = np.abs(pcor)
        order = np.argsort(-strength, axis=1)[:, :max_degree]
        topk = np.zeros_like(adj)
        rows = np.repeat(np.arange(p), max_degree)
        topk[rows, order.ravel()] = True
        adj &= topk & topk.T

    adj = np.triu(adj, k=1)
    return adj, pcor


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="CSV of samples x variables, all continuous")
    ap.add_argument("--sep", default=",", help="column separator of --data")
    ap.add_argument("--out", required=True, help="output CSV for the endpoint-matrix graph")
    ap.add_argument("--markov-out", default=None,
                    help="optional CSV to save the Markov network as an edge list")
    ap.add_argument("--penalty", type=float, default=20.0, help="SEM-BIC penalty discount for BES")
    ap.add_argument("--pc-threshold", type=float, default=0.03,
                    help="minimum |partial correlation| for a Markov network edge")
    ap.add_argument("--alpha", type=float, default=0.01,
                    help="Fisher-z significance level (Bonferroni-corrected over pairs); "
                         "<= 0 disables the test so pc_threshold alone controls density")
    ap.add_argument("--ridge", type=float, default=0.0,
                    help="add ridge*I to the covariance before inverting, for stability")
    ap.add_argument("--max-degree-mn", type=int, default=0,
                    help="cap Markov network degree via mutual top-k (0 = no cap)")
    ap.add_argument("--depth", type=int, default=-1,
                    help="BES depth (bounds subset enumeration; -1 = unlimited)")
    ap.add_argument("--verbose", action="store_true", help="verbose BES output")
    ap.add_argument("--markov-only", action="store_true",
                    help="stop after the Markov network stage (for tuning thresholds)")
    args = ap.parse_args()

    t0 = time.time()
    df = pd.read_csv(args.data, sep=args.sep)
    df = df.astype({col: "float64" for col in df.columns})
    values = np.asarray(df.to_numpy(dtype=np.float64, copy=False), order="C")
    n, p = values.shape
    print(f"data: {n} x {p} [{time.time() - t0:.1f}s]")

    t0 = time.time()
    cov = blocked_covariance(values)
    del values
    print(f"covariance done [{time.time() - t0:.1f}s]")

    t0 = time.time()
    adj, pcor = markov_network(cov, n, args.pc_threshold, args.alpha,
                               args.ridge, args.max_degree_mn)
    degrees = adj.sum(0) + adj.sum(1)
    print(f"Markov network: {int(adj.sum())} edges, max degree {int(degrees.max())}, "
          f"mean degree {degrees.mean():.2f}, isolated {int((degrees == 0).sum())} "
          f"[{time.time() - t0:.1f}s]")
    if args.max_degree_mn <= 0 and degrees.max() > 30:
        print(f"WARNING: hub nodes with degree {int(degrees.max())} can make BES "
              f"enumerate 2^|NaYX| subsets per delete; consider --max-degree-mn "
              f"or a higher --pc-threshold.")

    cols = list(df.columns)
    if args.markov_out:
        ii, jj = np.nonzero(adj)
        pd.DataFrame({"var1": [cols[i] for i in ii],
                      "var2": [cols[j] for j in jj],
                      "pcor": pcor[ii, jj]}).to_csv(args.markov_out, index=False)
        print(f"Markov network edge list -> {args.markov_out}")

    if args.markov_only:
        return

    run_bes(cov, adj, cols, n, args)


def run_bes(cov, adj, cols, n, args):
    import pytetrad.tools.translate as tr  # starts the JVM on import
    import jpype
    import edu.cmu.tetrad.data as td
    import edu.cmu.tetrad.graph as gr
    import edu.cmu.tetrad.search.score as score_
    import edu.cmu.tetrad.search.utils as search_utils
    import edu.cmu.tetrad.util as tu
    import java.util as util

    # Build the Tetrad covariance and the undirected starting graph over the
    # same Node objects the score will use.
    t0 = time.time()
    variables = util.ArrayList()
    for col in cols:
        variables.add(td.ContinuousVariable(str(col)))
    matrix = tu.Matrix(jpype.JArray(jpype.JDouble, 2)(cov))
    del cov
    cov_java = td.CovarianceMatrix(variables, matrix, n)

    nodes = cov_java.getVariables()
    graph = gr.EdgeListGraph(nodes)
    for i, j in zip(*np.nonzero(adj)):
        graph.addUndirectedEdge(nodes.get(int(i)), nodes.get(int(j)))
    print(f"Tetrad graph built [{time.time() - t0:.1f}s]")

    score = score_.SemBicScore(cov_java)
    score.setPenaltyDiscount(args.penalty)

    t0 = time.time()
    bes = search_utils.Bes(score)
    bes.setVerbose(args.verbose)
    bes.setDepth(args.depth)
    bes.bes(graph, nodes)
    print(f"BES done: {graph.getNumEdges()} edges remain [{time.time() - t0:.1f}s]")

    adj_out = tr.graph_to_matrix(graph)
    adj_out.to_csv(args.out, index=False)
    print(f"graph -> {args.out}")


if __name__ == "__main__":
    main()
