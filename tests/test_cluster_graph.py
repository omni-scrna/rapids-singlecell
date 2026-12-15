import sys

import pytest

from writers import read_graph, read_labels


def _run(monkeypatch, tmp_path, neighbors_h5, method, resolution=0.5, extra=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "test_clusters.tsv"
    if extra is None:
        extra = ["--random_seed", "42"] if method == "rapids-leiden" else []
    monkeypatch.setattr(sys, "argv", [
        "cluster_graph.py",
        "--neighbors_h5", str(neighbors_h5),
        "--method", method,
        "--resolution", str(resolution),
        *extra,
        "--output", f"clusters_tsv={out}",
    ])
    from cluster_graph import main
    main()
    return out


def _check(out, neighbors_h5):
    assert out.exists()
    labels = read_labels(out)
    graph = read_graph(neighbors_h5)
    assert labels.col_name == "cluster"
    assert labels.row_ids == graph.row_ids
    assert len(set(labels.values)) > 1
    assert out.read_text().splitlines()[0].split("\t") == ["cell_id", "cluster"]


def test_leiden(monkeypatch, tmp_path, neighbors_h5):
    out = _run(monkeypatch, tmp_path, neighbors_h5, "rapids-leiden")
    _check(out, neighbors_h5)


def test_louvain(monkeypatch, tmp_path, neighbors_h5):
    out = _run(monkeypatch, tmp_path, neighbors_h5, "rapids-louvain")
    _check(out, neighbors_h5)


def test_louvain_rejects_seed(monkeypatch, tmp_path, neighbors_h5):
    with pytest.raises(SystemExit):
        _run(monkeypatch, tmp_path, neighbors_h5, "rapids-louvain", extra=["--random_seed", "42"])


def test_leiden_needs_seed(monkeypatch, tmp_path, neighbors_h5):
    with pytest.raises(SystemExit):
        _run(monkeypatch, tmp_path, neighbors_h5, "rapids-leiden", extra=[])


def test_leiden_resolution_affects_n_clusters(monkeypatch, tmp_path, neighbors_h5):
    out_lo = _run(monkeypatch, tmp_path / "lo", neighbors_h5, "rapids-leiden", resolution=0.2)
    out_hi = _run(monkeypatch, tmp_path / "hi", neighbors_h5, "rapids-leiden", resolution=1.5)
    n_lo = len(set(read_labels(out_lo).values))
    n_hi = len(set(read_labels(out_hi).values))
    assert n_hi > n_lo
