#!/usr/bin/env python3
"""Graph clustering (rapids-singlecell-backed) for omnibenchmark. Every parameter
is required (no defaults); --method decides which ones the command line takes:

  method          parameters
  rapids-leiden   --resolution --random_seed
  rapids-louvain  --resolution                (rsc louvain has no seed)

Input
-----
File: ``--neighbors_h5`` produced by the knn entrypoint (NeighborGraph layout:
two CSR matrices + cell_ids).

Output
------
clusters_tsv:

  Header row:    cluster
  Each data row: cell_barcode <TAB> cluster_label

Implementation notes
--------------------
- Both methods are graph-based community detection on the connectivities
  matrix. Embedding-based methods (kmeans / hdbscan / dbscan) take
  ``--embedding_tsv`` instead (see cluster_embedding.py).
- The synthetic ``X = zeros((n_cells, 1))`` is just a stand-in to give
  AnnData a well-formed obs axis; the actual computation runs on
  ``obsp["connectivities"]``. ``obsp["distances"]`` is loaded for
  round-trip fidelity but unused by the graph algorithms.
- Louvain in rsc has no seed parameter and is non-deterministic, so it
  takes no ``--random_seed``: a seed it cannot use would give the
  false impression that the run is seed-controlled.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import rapids_singlecell as rsc
from obkit import cli
from obkit.logger import init_logger, phase

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local helpers
from gpu import setup_gpu  # noqa: E402
from loaders import graph_to_adata  # noqa: E402
from writers import Labels, read_graph, write_labels  # noqa: E402


ARGS_BY_METHOD = {
    "rapids-leiden": {"resolution": float, "random_seed": int},
    "rapids-louvain": {"resolution": float},
}


def run_cluster(adata, method, args):
    """GPU-only clustering. Pre/post: adata stays on GPU. Mutates in place.

    Stores cluster labels in ``adata.obs["cluster"]`` regardless of method,
    so downstream extraction is method-agnostic.
    """
    match method:
        case "rapids-leiden":
            rsc.tl.leiden(
                adata,
                resolution=args.resolution,
                obsp="connectivities",
                random_state=args.random_seed,
                key_added="cluster",
            )
        case "rapids-louvain":
            rsc.tl.louvain(
                adata,
                resolution=args.resolution,
                obsp="connectivities",
                key_added="cluster",
            )
        case _:
            raise ValueError(f"unknown method: {method!r}")


def main():
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--method", choices=ARGS_BY_METHOD, required=True)
    method = peek.parse_known_args()[0].method
    args = (
        cli.schema("src/common/schema/CLUST.json")
        .params(
            method=cli.param(str, choices=list(ARGS_BY_METHOD)),
            **ARGS_BY_METHOD[method],
        )
        .outputs("clusters_tsv")
        .parse()
    )
    print(f"Full command: {' '.join(sys.argv)}")
    for k, v in vars(args).items():
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    out = args.outputs["clusters_tsv"]
    init_logger(dir=str(out.parent))   # obkit-events.jsonl next to the output

    setup_gpu()

    with phase("load") as attrs:
        graph = read_graph(args.neighbors_h5)
        adata = graph_to_adata(graph)
        attrs["n_cells"] = adata.n_obs
        attrs["distances_nnz"] = int(graph.distances.nnz)
        attrs["connectivities_nnz"] = int(graph.connectivities.nnz)
        print(f"  graph: {adata.n_obs} cells, "
              f"{graph.connectivities.nnz} connectivity edges")

    with phase("gpu_upload"):
        rsc.get.anndata_to_GPU(adata)

    with phase("compute") as attrs:
        run_cluster(adata, method, args)
        attrs["method"] = method
        attrs["resolution"] = args.resolution

    with phase("gpu_download"):
        rsc.get.anndata_to_CPU(adata, convert_all=True)

    with phase("write") as attrs:
        labels_arr = adata.obs["cluster"].astype(str).to_numpy()
        write_labels(
            Labels(values=labels_arr, row_ids=list(graph.row_ids)),
            out,
        )
        n_clusters = len(np.unique(labels_arr))
        attrs["n_clusters"] = int(n_clusters)
        attrs["path"] = str(out)
        print(f"  n_clusters: {n_clusters}")
        print(f"  wrote: {out}")


if __name__ == "__main__":
    main()
