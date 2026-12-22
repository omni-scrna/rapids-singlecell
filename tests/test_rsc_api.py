"""The dispatch table. test_adapt_* need no GPU: pytest --noconftest tests/test_rsc_api.py"""
import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import rsc_api  # noqa: E402


@pytest.mark.parametrize("func", ["pp.pca", "pp.neighbors", "tl.leiden", "tl.kmeans"])
def test_adapt_seed_name(func):
    assert rsc_api.adapt(func, {"rng": 42, "x": 1}, "0.16.1") == {"random_state": 42, "x": 1}
    for version in ("0.17.0", "0.18.0", "0.18.1", "0.19.0rc3", "0.19.0"):
        assert rsc_api.adapt(func, {"rng": 42, "x": 1}, version) == {"rng": 42, "x": 1}


@pytest.mark.parametrize("version", ["0.15.2", "0.20.0", "0.20.0rc1", "1.0.0"])
def test_adapt_rejects_unsupported_release(version):
    with pytest.raises(SystemExit, match="outside the range"):
        rsc_api.adapt("pp.pca", {}, version)


# Every name the entrypoints pass, in the newest spelling. Bound against the
# INSTALLED release's real signature, so a wrong table row fails in that env.
CALLS = {
    "pp.pca": ["data", "n_comps", "zero_center", "svd_solver", "rng",
               "n_iter", "n_oversamples", "chunked", "chunk_size"],
    "pp.neighbors": ["adata", "n_neighbors", "use_rep", "rng"],
    "tl.leiden": ["adata", "resolution", "obsp", "rng", "key_added"],
    "tl.louvain": ["adata", "resolution", "obsp", "key_added"],
    "tl.kmeans": ["adata", "n_clusters", "use_rep", "n_pcs", "rng", "key_added"],
}


@pytest.mark.parametrize("func", CALLS)
def test_adapted_names_bind_to_installed_release(func):
    import rapids_singlecell as rsc

    namespace, name = func.split(".")
    fn = inspect.unwrap(getattr(getattr(rsc, namespace), name))
    params = inspect.signature(fn).parameters
    adapted = rsc_api.adapt(func, dict.fromkeys(CALLS[func]), rsc.__version__)
    via_kwargs = {"n_iter", "n_oversamples"}   # pp.pca takes these through **kwargs
    assert set(adapted) - via_kwargs <= set(params), (rsc.__version__, set(adapted) - set(params))
