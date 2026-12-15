#!/usr/bin/env python3
"""CLUST_O stage, rapids-singlecell Leiden / Louvain told the number of clusters.

Searches the resolution that gives the count in --rawdata_clusters_truth_num (src/resolution_search.py, the
same schedule as the other modules' cluster-with-oracle) and writes that
partition, so arms compare at matched granularity. Otherwise as
cluster_graph.py, whose loading and clustering it reuses. rapids-louvain has
no seed, so the resolution it lands on can change between runs.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rapids_singlecell as rsc
from obkit.logger import init_logger

sys.path.insert(0, str(Path(__file__).parent / "src"))
from cluster_graph import run_cluster  # noqa: E402
from common import cli  # noqa: E402
from gpu import setup_gpu  # noqa: E402
from loaders import graph_to_adata  # noqa: E402
from options import ClusterOptions, _check_seed  # noqa: E402
from phases import phase  # noqa: E402
from resolution_search import search_resolution  # noqa: E402
from writers import Labels, read_graph, write_labels  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_base_args(p)              # --output_dir, --name
    cli.add_stage_args(p, "CLUST")    # --neighbors_h5
    p.add_argument("--method", type=str, required=True,
                   choices=["rapids-leiden", "rapids-louvain"])
    p.add_argument("--rawdata_clusters_truth_num", type=Path, required=True,
                   help="file holding the true number of clusters")
    p.add_argument("--random_seed", type=int, default=None,
                   help="Random seed (required for rapids-leiden; rejected for rapids-louvain)")
    args = p.parse_args()
    args.n_clusters = int(args.rawdata_clusters_truth_num.read_text().split()[0])
    if args.n_clusters < 1:
        p.error(f"{args.rawdata_clusters_truth_num}: no positive cluster count")
    return args


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    _check_seed(args.method, args.random_seed)
    opts = ClusterOptions(method=args.method, resolution=None, random_seed=args.random_seed)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    init_logger(str(args.output_dir))
    setup_gpu()

    with phase("load") as attrs:
        graph = read_graph(args.neighbors_h5)
        adata = graph_to_adata(graph)
        attrs["n_cells"] = adata.n_obs

    with phase("gpu_upload"):
        rsc.get.anndata_to_GPU(adata)

    with phase("compute") as attrs:
        def cluster_at(resolution):
            opts.resolution = resolution
            run_cluster(adata, opts)
            return adata.obs["cluster"].astype(str).to_numpy()

        hit = search_resolution(cluster_at, args.n_clusters)
        attrs.update(method=opts.method, resolution=hit["resolution"], probes=hit["probes"])
        print(f"  resolution {hit['resolution']:.5g} gives {hit['k']} clusters "
              f"(target {args.n_clusters}), {hit['probes']} runs")
        # under the -prof entrypoint denet drops this process's output, so the result is also a file
        Path(args.output_dir, "oracle.json").write_text(
            json.dumps({"resolution": hit["resolution"], "clusters": hit["k"], "probes": hit["probes"]}))

    with phase("write") as attrs:
        out = cli.output_path(args, "clusters_tsv", "_clusters.tsv")
        write_labels(Labels(values=hit["labels"], row_ids=list(graph.row_ids)), out)
        attrs["n_clusters"] = int(len(np.unique(hit["labels"])))
        attrs["path"] = str(out)
        print(f"  wrote: {out}")


if __name__ == "__main__":
    main()
