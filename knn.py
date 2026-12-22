#!/usr/bin/env python3
"""kNN graph module (rapids-singlecell-backed) for omnibenchmark.

Input
-----
File: ``--embedding_tsv`` from any producer of the shared embedding_tsv output id.
Header = cell_id + dimension names (PC* or dim_*), each data row prefixed by cell barcode.

Output
------
neighbors_h5 (NNG stage output):

  /distances/{data,indices,indptr,shape}        CSR sparse, n_cells x n_cells
  /connectivities/{data,indices,indptr,shape}   CSR sparse, n_cells x n_cells
  /cell_ids                                     1D string array of length n_cells

cell_ids is preserved on the output so downstream stages can join on
identity, not on row order. Both sparse matrices share that ordering.

Implementation notes
--------------------
- ``--flavor`` selects the ANN backend / precision. ``rapids`` leaves
  rsc.pp.neighbors at its cuVS default (currently CAGRA, FP32). Add new
  tokens (rapids-ivf-flat, rapids-brute, ...) to the ``--flavor`` choices
  to expose other backends.
- The synthetic ``X = zeros((n_cells, 1))`` is just a stand-in to give
  AnnData a well-formed obs axis; the actual neighbors computation runs
  on ``obsm["X_pca"]`` (use_rep="X_pca").
- ``random_seed`` is best-effort: only some ANN backends consult it
  (IVF training, for instance). For a fully deterministic graph, prefer
  brute-force once that token is added.
"""

import sys
from pathlib import Path

import rapids_singlecell as rsc
from obkit import cli
from obkit.logger import init_logger, phase

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local helpers
import rsc_api  # noqa: E402
from gpu import setup_gpu  # noqa: E402
from loaders import embedding_to_adata  # noqa: E402
from writers import NeighborGraph, read_embeddings, write_graph  # noqa: E402


def run_knn(adata, args):
    """GPU-only neighbors. Pre/post: adata stays on GPU. Mutates in place."""
    rsc_api.call(
        "pp.neighbors",
        adata=adata,
        n_neighbors=args.n_neighbors,
        use_rep="X_pca",
        rng=args.random_seed,
    )


def main():
    args = (
        cli.schema("src/common/schema/NNG.json")
        .params(
            n_neighbors=int,
            flavor=cli.param(str, choices=["rapids"]),   # see module docstring
            random_seed=int,
        )
        .outputs("neighbors_h5")
        .parse()
    )
    print(f"Full command: {' '.join(sys.argv)}")
    for k, v in vars(args).items():
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    out = args.outputs["neighbors_h5"]
    init_logger(dir=str(out.parent))   # obkit-events.jsonl next to the output

    setup_gpu()

    with phase("load") as attrs:
        emb = read_embeddings(args.embedding_tsv)
        adata = embedding_to_adata(emb)
        attrs["n_cells"], attrs["n_components"] = emb.matrix.shape
        print(f"  embedding: {emb.matrix.shape}")

    with phase("gpu_upload"):
        rsc.get.anndata_to_GPU(adata)

    with phase("compute") as attrs:
        run_knn(adata, args)
        attrs["n_neighbors"] = args.n_neighbors

    with phase("gpu_download"):
        rsc.get.anndata_to_CPU(adata, convert_all=True)

    with phase("write") as attrs:
        graph = NeighborGraph(
            distances=adata.obsp["distances"],
            connectivities=adata.obsp["connectivities"],
            row_ids=list(emb.row_ids),
        )
        write_graph(graph, out)
        attrs["distances_nnz"] = int(graph.distances.nnz)
        attrs["connectivities_nnz"] = int(graph.connectivities.nnz)
        attrs["path"] = str(out)
        print(f"  distances nnz:      {attrs['distances_nnz']}")
        print(f"  connectivities nnz: {attrs['connectivities_nnz']}")
        print(f"  wrote: {out}")


if __name__ == "__main__":
    main()
