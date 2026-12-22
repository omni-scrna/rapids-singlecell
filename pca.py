#!/usr/bin/env python3
"""
PCA module (rapids-singlecell-backed) for omnibenchmark. Every parameter is
required (no defaults); --solver decides which ones the command line takes:

  solver            input    parameters (besides --n_components, --dtype)
  covariance-eigh   sparse
  lanczos           sparse   --random_seed
  randomized-halko  sparse   --random_seed --n_iter --n_oversamples
  full              dense
  jacobi            dense
  incremental       sparse   --chunk_size (>= --n_components)

Output
------
embedding_tsv   cell_id  PC1 .. PC{n_components}, one row per cell
loadings_tsv    gene_id  PC1 .. PC{n_components}, one row per gene

Tab-separated, float64, one row per cell (embedding) or per gene (loadings).
Same layout as the scanpy module: header ``cell_id``/``gene_id`` then PC1..PCn.
embedding_tsv is a shared output id -- PCA, ISOMAP and CNTFCT all emit it, so
downstream stages fan out over whichever producers are in the plan.

Implementation notes
--------------------
- Genes are centered but not scaled to unit variance: rsc.pp.pca(zero_center=True)
  centers, and there is no rsc.pp.scale step.
- Each solver maps to an rsc svd_solver via SOLVERS below, pinned to the input
  density it is valid for; the matrix is read at that density. rsc dispatches
  on density before the solver and substitutes silently, so run_pca also
  raises on a mismatch rather than let a run report a solver it did not use.
- RMM is reinitialized with a non-managed, non-pooled allocator. This makes
  GPU memory accounting predictable for benchmark runs (a pool allocator
  would mask the true working-set cost).
"""

import argparse
import sys
from pathlib import Path

import cupyx.scipy.sparse as cusp
import numpy as np
import rapids_singlecell as rsc
import scipy.sparse as sp
from obkit import cli
from obkit.logger import init_logger, phase

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local helpers
from gpu import setup_gpu, to_host  # noqa: E402
import rsc_api  # noqa: E402
from loaders import load_matrix  # noqa: E402
from writers import Embedding, write_embeddings, write_loadings  # noqa: E402


# solver -> (rsc svd_solver, input density it is valid for)
SOLVERS = {
    "covariance-eigh":  ("covariance_eigh", "sparse"),
    "lanczos":          ("lanczos",         "sparse"),
    "randomized-halko": ("randomized",      "sparse"),
    "full":             ("full",            "dense"),
    "jacobi":           ("jacobi",          "dense"),
    # rsc chunked=True: cuML IncrementalPCA over chunk_size cells at a time. rsc
    # ignores svd_solver and the seed there, hence a solver rather than a flag.
    "incremental":      (None,              "sparse"),
}

# rsc only forwards random_state to lanczos and randomized: covariance_eigh is a
# deterministic gram+eigh, and the dense path lands in cuml.PCA, which has no
# random_state at all. For randomized, rsc's default of 2 power iterations leaves
# O(1) error on the trailing PCs (vs covariance_eigh: 2.4 at n_iter=2, 0.15 at 7).
ARGS_BY_SOLVER = {
    "covariance-eigh": {},
    "lanczos": {"random_seed": int},
    "randomized-halko": {"random_seed": int, "n_iter": int, "n_oversamples": int},
    "full": {},
    "jacobi": {},
    "incremental": {"chunk_size": int},
}


def parse_args():
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--solver", choices=SOLVERS, required=True)
    solver = peek.parse_known_args()[0].solver
    args = (
        cli.schema("src/common/schema/PCA.json")
        .params(
            solver=cli.param(str, choices=list(SOLVERS)),
            n_components=int,
            dtype=cli.param(str, choices=["input", "float32", "float64"]),
            **ARGS_BY_SOLVER[solver],
        )
        .outputs("embedding_tsv", "loadings_tsv")
        .parse()
    )
    if solver == "incremental" and args.chunk_size < args.n_components:
        raise SystemExit(f"--chunk_size ({args.chunk_size}) must be >= --n_components ({args.n_components})")
    return args


def run_pca(adata, solver, n_components, **solver_opts):
    """GPU-only PCA, center-only. Pre/post: adata stays on GPU. Mutates in place.

    solver_opts are the solver's own parameters, named as in ARGS_BY_SOLVER[solver].
    """
    svd_solver, wants = SOLVERS[solver]
    density = "sparse" if (cusp.issparse(adata.X) or sp.issparse(adata.X)) else "dense"
    print(f"  X: {type(adata.X).__name__} dtype={adata.X.dtype} "
          f"shape={adata.X.shape} density={density}")
    if density != wants:
        raise SystemExit(f"solver {solver} is {wants}-only but X is {density}; "
                         "rsc would silently run a different solver")
    kwargs = dict(solver_opts)
    if "random_seed" in kwargs:
        kwargs["rng"] = kwargs.pop("random_seed")
    if "chunk_size" in kwargs:
        kwargs["chunked"] = True
    rsc_api.call(
        "pp.pca",
        data=adata,
        n_comps=n_components,
        zero_center=True,
        svd_solver=svd_solver,
        # dtype is left at rsc's "float32" default on purpose: it casts only the
        # embedding, and sc.pp.pca defaults to float32 too, so the scanpy module
        # emits the same precision. 
        **kwargs,
    )


def main():
    args = parse_args()
    solver = args.solver
    solver_opts = {k: getattr(args, k) for k in ARGS_BY_SOLVER[solver]}
    print(f"Full command: {' '.join(sys.argv)}")
    for k, v in vars(args).items():
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    out = args.outputs["embedding_tsv"]
    loadings_out = args.outputs["loadings_tsv"]
    init_logger(dir=str(out.parent))   # obkit-events.jsonl next to the outputs

    setup_gpu()

    with phase("load") as attrs:
        adata = load_matrix(args.normalized_selected_h5, dense=SOLVERS[solver][1] == "dense")
        cell_ids = np.array(adata.obs_names)
        if args.dtype != "input":
            adata.X = adata.X.astype(args.dtype)
        attrs["n_cells"], attrs["n_genes"] = adata.shape
        attrs["dtype"] = str(adata.X.dtype)
        print(f"  matrix (cells x genes): {adata.shape} dtype={adata.X.dtype}")

    with phase("gpu_upload"):
        rsc.get.anndata_to_GPU(adata)

    with phase("compute") as attrs:
        run_pca(adata, solver, args.n_components, **solver_opts)
        # dict(), not key-by-key: a solver option named like a fixed attr is a
        # TypeError here instead of silently replacing it in the event log.
        attrs.update(dict(solver=solver, n_components=args.n_components, **solver_opts))

    with phase("gpu_download"):
        rsc.get.anndata_to_CPU(adata, convert_all=True)
        # convert_all does not reliably bring obsm/varm back (see gpu.to_host),
        # so the embedding's transfer is asked for explicitly -- HERE, in the
        # phase named for it, rather than at write time. Measured on
        # tenx-0020k it is 3ms -- this is correctness of attribution, not a
        # saving. (`rsc.pp.pca` already returns synchronized, checked with an
        # explicit Device().synchronize() that costs 0.000s, so `compute` is
        # not hiding queued work behind this either.)
        embedding = np.asarray(to_host(adata.obsm["X_pca"]), dtype=np.float64)
        loadings = np.asarray(to_host(adata.varm["PCs"]), dtype=np.float64)

    with phase("write") as attrs:
        col_names = [f"PC{i + 1}" for i in range(embedding.shape[1])]
        write_embeddings(Embedding(embedding, list(cell_ids), col_names), out)

        # Embedding is just a (matrix, row_ids) holder; write_loadings is what
        # stamps the gene_id header.
        gene_ids = np.array(adata.var_names)
        write_loadings(Embedding(loadings, list(gene_ids), col_names), loadings_out)

        attrs["path"] = str(out)
        attrs["loadings_path"] = str(loadings_out)
        print(f"  embedding: {embedding.shape}, loadings: {loadings.shape}")
        print(f"  wrote: {out}")
        print(f"  wrote: {loadings_out}")


if __name__ == "__main__":
    main()
