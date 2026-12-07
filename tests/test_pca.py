import sys

import h5py

from writers import read_embeddings


def _n_cells(normalized_h5):
    with h5py.File(normalized_h5) as h5:
        return int(h5["matrix"]["shape"][1])


def _run(monkeypatch, tmp_path, normalized_h5, n_components=20, seed=None,
         solver="covariance-eigh", extra=()):
    monkeypatch.setattr(sys, "argv", [
        "pca.py",
        "--normalized_selected_h5", str(normalized_h5),
        "--solver", solver,
        "--n_components", str(n_components),
        *(() if seed is None else ("--random_seed", str(seed))),
        "--output_dir", str(tmp_path),
        "--name", "test",
        *extra,
    ])
    from pca import main
    main()
    return tmp_path / "test_embedding.tsv"


def test_pca_output_shape(monkeypatch, tmp_path, normalized_h5):
    n_components = 20
    out = _run(monkeypatch, tmp_path, normalized_h5, n_components=n_components)
    assert out.exists()
    emb = read_embeddings(out)
    assert emb.matrix.shape == (_n_cells(normalized_h5), n_components)


def test_pca_column_names(monkeypatch, tmp_path, normalized_h5):
    n_components = 15
    out = _run(monkeypatch, tmp_path, normalized_h5, n_components=n_components)
    emb = read_embeddings(out)
    assert emb.col_names == [f"PC{i + 1}" for i in range(n_components)]


def test_pca_row_ids_match_barcodes(monkeypatch, tmp_path, normalized_h5):
    out = _run(monkeypatch, tmp_path, normalized_h5)
    emb = read_embeddings(out)
    with h5py.File(normalized_h5) as h5:
        expected = list(h5["matrix"]["barcodes"][:].astype(str))
    assert emb.row_ids == expected


def test_pca_loadings_output(monkeypatch, tmp_path, normalized_h5):
    n_components = 20
    out = _run(monkeypatch, tmp_path, normalized_h5, n_components=n_components)
    loadings = out.parent / "test_loadings.tsv"
    assert loadings.exists()
    load = read_embeddings(loadings)
    with h5py.File(normalized_h5) as h5:
        n_genes = int(h5["matrix"]["shape"][0])
        gene_ids = list(h5["matrix"]["genes"][:].astype(str))
    assert load.matrix.shape == (n_genes, n_components)
    assert load.col_names == [f"PC{i + 1}" for i in range(n_components)]
    assert load.row_ids == gene_ids

    # Named first column (scanpy layout); unnamed, R's read.table calls it "X".
    pcs = [f"PC{i + 1}" for i in range(n_components)]
    assert out.read_text().splitlines()[0].split("\t") == ["cell_id"] + pcs
    assert loadings.read_text().splitlines()[0].split("\t") == ["gene_id"] + pcs


def test_n_iter_reaches_the_solver(monkeypatch, tmp_path, normalized_h5):
    """Same seed, 0 vs 7 power iterations: the embeddings differ, so --n_iter is not dropped."""
    import numpy as np
    embs = []
    for n_iter in ("0", "7"):
        out = _run(monkeypatch, tmp_path / n_iter, normalized_h5,
                   solver="randomized-halko", seed=42, extra=("--n_iter", n_iter))
        embs.append(np.abs(read_embeddings(out).matrix))
    assert not np.allclose(embs[0], embs[1], atol=1e-3)


def test_n_iter_rejected_for_other_solvers(monkeypatch, tmp_path, normalized_h5):
    import pytest
    with pytest.raises(SystemExit, match="randomized-halko only"):
        _run(monkeypatch, tmp_path, normalized_h5, extra=("--n_iter", "7"))


def test_incremental(monkeypatch, tmp_path, normalized_h5):
    """--solver incremental (rsc chunked=True) on sparse and dense input: one row per cell,
    and close to the exact solver's leading component."""
    import numpy as np
    exact = read_embeddings(_run(monkeypatch, tmp_path / "exact", normalized_h5)).matrix
    for dense in ("false", "true"):
        out = _run(monkeypatch, tmp_path / dense, normalized_h5, solver="incremental",
                   extra=("--chunk_size", "500", "--dense", dense))
        emb = read_embeddings(out).matrix
        assert emb.shape == exact.shape
        assert abs(np.corrcoef(emb[:, 0], exact[:, 0])[0, 1]) > 0.99


def test_chunk_size_checked(monkeypatch, tmp_path, normalized_h5):
    import pytest
    with pytest.raises(SystemExit, match="needs --chunk_size"):
        _run(monkeypatch, tmp_path, normalized_h5, solver="incremental")
    with pytest.raises(SystemExit, match="incremental only"):
        _run(monkeypatch, tmp_path, normalized_h5, extra=("--chunk_size", "500"))


def test_seed_checked(monkeypatch, tmp_path, normalized_h5):
    """A seed a solver cannot use is an error, and so is a seeded solver without one."""
    import pytest
    with pytest.raises(SystemExit, match="takes no --random_seed"):
        _run(monkeypatch, tmp_path, normalized_h5, seed=42)   # covariance-eigh
    with pytest.raises(SystemExit, match="pass --random_seed"):
        _run(monkeypatch, tmp_path, normalized_h5, solver="lanczos")
