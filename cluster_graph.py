#!/usr/bin/env python3
"""Graph clustering (rapids-singlecell-backed) for omnibenchmark. Every parameter
is required (no defaults); --flavor decides which ones the command line takes:

  flavor   parameters
  leiden   --resolution --random_seed
  louvain  --resolution                (rsc louvain has no seed)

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
- Both flavors are graph-based community detection on the connectivities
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
import rsc_api  # noqa: E402
from gpu import setup_gpu  # noqa: E402
from loaders import graph_to_adata  # noqa: E402
from writers import Labels, read_graph, write_labels  # noqa: E402


ARGS_BY_FLAVOR = {
    "leiden": {"resolution": float, "random_seed": int},
    "louvain": {"resolution": float},
}


def run_cluster(adata, flavor, args):
    """GPU-only clustering. Pre/post: adata stays on GPU. Mutates in place.

    Stores cluster labels in ``adata.obs["cluster"]`` regardless of flavor,
    so downstream extraction is flavor-agnostic.
    """
    match flavor:
        case "leiden":
            rsc_api.call(
                "tl.leiden",
                adata=adata,
                resolution=args.resolution,
                obsp="connectivities",
                rng=args.random_seed,
                key_added="cluster",
            )
        case "louvain":
            rsc_api.call(
                "tl.louvain",
                adata=adata,
                resolution=args.resolution,
                obsp="connectivities",
                key_added="cluster",
            )
        case _:
            raise ValueError(f"unknown flavor: {flavor!r}")


def main():
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--flavor", choices=ARGS_BY_FLAVOR, required=True)
    flavor = peek.parse_known_args()[0].flavor
    args = (
        cli.schema("src/common/schema/CLUST.json")
        .params(
            flavor=cli.param(str, choices=list(ARGS_BY_FLAVOR)),
            **ARGS_BY_FLAVOR[flavor],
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
        run_cluster(adata, flavor, args)
        attrs["flavor"] = flavor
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
