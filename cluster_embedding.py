#!/usr/bin/env python3
"""Embedding-based clustering (rapids-singlecell-backed) for omnibenchmark. Every
parameter is required (no defaults); --method decides which ones the command
line takes:

  method          parameters
  rapids-kmeans   --n_clusters --random_seed
  rapids-hdbscan  --min_samples --min_cluster_size   (no seed)
  rapids-dbscan   --eps --min_samples                (no seed)

Input
-----
File: ``--embedding_tsv`` from any producer of the shared embedding_tsv output
id (cell-id-indexed embedding coordinates).

Output
------
clusters_embedding_tsv (CLUST_E):

  Header row:    cluster
  Each data row: cell_barcode <TAB> cluster_label

Implementation notes
--------------------
- kmeans uses ``rsc.tl.kmeans`` on obsm["X_pca"]. Labels are integers
  0..k-1, deterministic given ``--random_seed``.
- hdbscan uses ``cuml.cluster.HDBSCAN`` directly on obsm["X_pca"] (rsc does
  not expose HDBSCAN as a tl function). Noise points receive label -1 and are
  preserved as-is in the output; downstream metric stages must handle them.
- dbscan uses ``cuml.cluster.DBSCAN`` directly on obsm["X_pca"]; ``--eps`` is
  the neighborhood radius, ``--min_samples`` the min points per core
  neighborhood. Noise points receive label -1, as with hdbscan.
- hdbscan and dbscan have no seed parameter, so they take no
  ``--random_seed``: a seed they cannot use would give the false impression
  that the run is seed-controlled.
- eps is an absolute distance in PCA space, so a value is only meaningful for
  the dataset and n_components it was chosen against: too small and every
  cell is noise, too large and everything is one cluster. TODO: derive it per
  run (k-distance knee at min_samples, or a quantile of the kNN distances)
  rather than hard-coding it in a plan.
"""

import argparse
import sys
from pathlib import Path

import cuml.cluster
import cupy as cp
import numpy as np
import rapids_singlecell as rsc
from obkit import cli
from obkit.logger import init_logger, phase

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local helpers
from gpu import setup_gpu  # noqa: E402
from loaders import embedding_to_adata  # noqa: E402
from writers import Labels, read_embeddings, write_labels  # noqa: E402


ARGS_BY_METHOD = {
    "rapids-kmeans": {"n_clusters": int, "random_seed": int},
    "rapids-hdbscan": {"min_samples": int, "min_cluster_size": int},
    "rapids-dbscan": {"eps": float, "min_samples": int},
}


def run_cluster(adata, method, args):
    """GPU-only clustering on obsm["X_pca"]. Mutates adata.obs["cluster"] in place."""
    match method:
        case "rapids-kmeans":
            rsc.tl.kmeans(
                adata,
                n_clusters=args.n_clusters,
                use_rep="X_pca",
                n_pcs=adata.obsm["X_pca"].shape[1],
                random_state=args.random_seed,
                key_added="cluster",
            )
        case "rapids-hdbscan":
            model = cuml.cluster.HDBSCAN(
                min_samples=args.min_samples,
                min_cluster_size=args.min_cluster_size,
            )
            labels = model.fit_predict(adata.obsm["X_pca"])
            adata.obs["cluster"] = cp.asnumpy(labels).astype(str)
        case "rapids-dbscan":
            model = cuml.cluster.DBSCAN(
                eps=args.eps,
                min_samples=args.min_samples,
            )
            labels = model.fit_predict(adata.obsm["X_pca"])
            adata.obs["cluster"] = cp.asnumpy(labels).astype(str)
        case _:
            raise ValueError(f"unknown method: {method!r}")


def main():
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--method", choices=ARGS_BY_METHOD, required=True)
    method = peek.parse_known_args()[0].method
    args = (
        cli.schema("src/common/schema/CLUST_E.json")
        .params(
            method=cli.param(str, choices=list(ARGS_BY_METHOD)),
            **ARGS_BY_METHOD[method],
        )
        .outputs("clusters_embedding_tsv")
        .parse()
    )
    print(f"Full command: {' '.join(sys.argv)}")
    for k, v in vars(args).items():
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    out = args.outputs["clusters_embedding_tsv"]
    init_logger(dir=str(out.parent))   # obkit-events.jsonl next to the output

    setup_gpu()

    with phase("load") as attrs:
        embedding = read_embeddings(args.embedding_tsv)
        adata = embedding_to_adata(embedding)
        attrs["n_cells"], attrs["n_dims"] = adata.obsm["X_pca"].shape
        print(f"  embedding: {adata.n_obs} cells x {adata.obsm['X_pca'].shape[1]} dims")

    with phase("gpu_upload"):
        rsc.get.anndata_to_GPU(adata)

    with phase("compute") as attrs:
        run_cluster(adata, method, args)
        attrs["method"] = method

    with phase("gpu_download"):
        rsc.get.anndata_to_CPU(adata, convert_all=True)

    with phase("write") as attrs:
        labels_arr = adata.obs["cluster"].astype(str).to_numpy()
        write_labels(
            Labels(values=labels_arr, row_ids=list(embedding.row_ids)),
            out,
        )
        n_noise = int(np.sum(labels_arr == "-1"))
        n_clusters = len(set(labels_arr) - {"-1"})
        attrs["n_clusters"] = n_clusters
        attrs["n_noise"] = n_noise
        attrs["path"] = str(out)
        print(f"  n_clusters: {n_clusters}")
        if n_noise:
            print(f"  n_noise:    {n_noise}")
        print(f"  wrote: {out}")


if __name__ == "__main__":
    main()
