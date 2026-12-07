"""cluster-with-oracle: the probes pinned in the cases shared with
resolution_search.R (bixverse), and an exact hit through the entrypoint."""

import json
import sys
from pathlib import Path

import pytest

from resolution_search import search_resolution
from test_cluster_graph import _run
from writers import read_labels

CASES = json.loads((Path(__file__).parent / "resolution_search_cases.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_matches_shared_cases(case):
    probes = []

    def at(r):
        probes.append(r)
        return list(range([k for b, k in case["breaks"] if b <= r][-1]))   # k of the last break <= r

    got = search_resolution(at, case["n"], log=lambda m: None)
    want = case["expect"]
    assert (probes, got["k"], got["resolution"]) == (want["probes"], want["k"], want["resolution"])


def test_oracle_hits_a_reachable_count(monkeypatch, tmp_path, neighbors_h5):
    k = len(set(read_labels(_run(monkeypatch, tmp_path / "fixed", neighbors_h5,
                                 "rapids-leiden", resolution=3.0)).values))
    assert k > 2
    (tmp_path / "truth_num.txt").write_text(f"{k}\n")
    monkeypatch.setattr(sys, "argv", [
        "cluster_with_oracle.py", "--neighbors_h5", str(neighbors_h5), "--method", "rapids-leiden",
        "--rawdata_clusters_truth_num", str(tmp_path / "truth_num.txt"), "--random_seed", "42",
        "--output_dir", str(tmp_path / "o"), "--name", "test",
    ])
    from cluster_with_oracle import main
    main()
    labels = read_labels(tmp_path / "o" / "test_clusters.tsv")
    assert labels.row_ids == read_labels(tmp_path / "fixed" / "test_clusters.tsv").row_ids
    assert len(set(labels.values)) == k
