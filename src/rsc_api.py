"""Version-adapted calls into rapids-singlecell.

The entrypoints call `rsc_api.call("pp.pca", data=..., rng=...)` with every
argument named, spelled as the newest supported release spells it. `call` reads
the installed `rapids_singlecell.__version__` and renames whatever that release
spells differently, so one module commit runs under any of the environments in
envs/rapids-singlecell-VERSION.yaml.

A release outside SUPPORTED is a hard error, not a best-effort call: nobody has
read its changelog against this table.

Release notes, where each row below can be checked:
  0.16.0  https://github.com/scverse/rapids_singlecell/blob/v0.16.0/docs/release-notes/0.16.0.md
  0.16.1  https://github.com/scverse/rapids_singlecell/blob/v0.16.1/docs/release-notes/0.16.1.md
  0.17.0  https://github.com/scverse/rapids_singlecell/blob/v0.17.0/docs/release-notes/0.17.0.md
  0.18.0  https://github.com/scverse/rapids_singlecell/blob/v0.18.0/docs/release-notes/0.18.0.md
  0.18.1  https://github.com/scverse/rapids_singlecell/blob/v0.18.1/docs/release-notes/0.18.1.md
  0.19.0  https://github.com/scverse/rapids_singlecell/blob/v0.19.0rc3/docs/release-notes/0.19.0.md
          (release candidate; DRAFT support, see NOT_ADAPTED_0_19)
"""

# (major, minor), both ends included.
# The floor is 0.16 because that release renamed pp.pca's first argument from
# `adata` to `data` (scverse/rapids_singlecell#699); below it `data=` is unknown.
SUPPORTED = ((0, 16), (0, 19))

# 0.19 (read at rc3) needs no rename for the calls made here, but it is not the
# same computation as 0.18, and none of this is adapted: the module runs each
# release as shipped.
NOT_ADAPTED_0_19 = """
- tl.leiden: native CUDA implementation, flavor="rsc", replaces cuGraph as the
  default; n_iterations now counts Leiden iterations (default 2) and self-loops
  are ignored, "so labels differ from 0.18". flavor="cugraph" is deprecated.
  https://github.com/scverse/rapids_singlecell/pull/837
- use_rep, obsp, key_added (all passed here) are deprecated in favour of the
  accessor-based `use` / `out`. They still work and still write to the same
  obsp/obs keys. https://github.com/scverse/rapids_singlecell/pull/882
- tl.louvain is deprecated, and cuGraph is an optional extra.
  https://github.com/scverse/rapids_singlecell/pull/876
- pp.pca svd_solver="covariance_eigh" has new deterministic reductions.
  https://github.com/scverse/rapids_singlecell/pull/895
"""

_RNG_0_17 = (
    (0, 17), "random_state", "rng",
    "https://github.com/scverse/rapids_singlecell/pull/761",
)

# function -> [(first release with the new name, old name, new name, where to check)]
#
# 0.17.0 "Add support for numpy.random.Generator to the Scanpy-aligned APIs that
# previously accepted a random_state parameter". 0.17+ still takes
# `random_state`, but the two are NOT the same stream: `random_state=42` hands
# 42 to cuML/cuGraph untouched, `rng=42` seeds a Generator and hands over an
# integer drawn from it. So a seed gives different numbers on 0.16 and on 0.17+.
RENAMED = {
    "pp.pca":       [_RNG_0_17],
    "pp.neighbors": [_RNG_0_17],
    "tl.leiden":    [_RNG_0_17],
    "tl.kmeans":    [_RNG_0_17],
    "tl.louvain":   [],   # unseeded, same names over SUPPORTED
}


def adapt(func, kwargs, version):
    """`kwargs` in the newest supported spelling -> the spelling `version` takes."""
    release = tuple(int(x) for x in version.split(".")[:2])
    if not SUPPORTED[0] <= release <= SUPPORTED[1]:
        lo, hi = (".".join(map(str, r)) for r in SUPPORTED)
        raise SystemExit(f"rapids-singlecell {version} is outside the range {lo} to {hi} "
                         "that src/rsc_api.py was written against")
    out = dict(kwargs)
    for since, old, new, _ in RENAMED[func]:
        if release < since and new in out:
            out[old] = out.pop(new)
    return out


def call(func, **kwargs):
    """Call rsc.<func>, e.g. "pp.pca", with `kwargs` adapted to the installed release."""
    import rapids_singlecell as rsc  # here, so adapt() is testable without a GPU

    namespace, name = func.split(".")
    return getattr(getattr(rsc, namespace), name)(**adapt(func, kwargs, rsc.__version__))
