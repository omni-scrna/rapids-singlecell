# rapids-singlecell

A omnibenchmark module to use rapids-singlecell

## rapids-singlecell versions

One module commit runs under several rapids-singlecell releases. Each has a conda
environment file for the plan to point at:

| rapids-singlecell | environment file | pixi environment | tests |
|---|---|---|---|
| 0.16.1 | `envs/rapids-singlecell-0.16.1.yaml` | `rsc-0-16-1` | `pixi run -e test-0-16-1 tests` |
| 0.17.0 | `envs/rapids-singlecell-0.17.0.yaml` | `rsc-0-17-0` | `pixi run -e test-0-17-0 tests` |
| 0.18.1 | `envs/rapids-singlecell-0.18.1.yaml` | `rsc-0-18-1` (also `default`) | `pixi run tests` |
| 0.19.0rc3 (draft) | `envs/rapids-singlecell-0.19.0rc3.yaml` | `rsc-0-19-0rc3` | `pixi run -e test-0-19-0rc3 tests` |

The entrypoints never call `rsc.pp.*` / `rsc.tl.*` directly. They go through
`src/rsc_api.py`, which reads `rapids_singlecell.__version__` at runtime and renames
the arguments that release spells differently. The table of renames, with a link
to the upstream release notes for each, is in that file. A release outside the
supported range is a hard error.

The same `--random_seed` does not give the same numbers on 0.16 and on 0.17+:
0.17 replaced `random_state` with `rng`, and the two seed the GPU libraries
differently (see the comment on `RENAMED`).

0.19 is a release candidate and its environment is a draft. It needs no renames,
but it is a different computation from 0.18 (native Leiden, for one); see
`NOT_ADAPTED_0_19` in `src/rsc_api.py`.

`pixi run export-env` regenerates the environment files.

## Tests

```
pixi run tests
```

Tests live in `tests/`. The GPU is initialized once per session; individual tests do not reinitialize it.

### Fixtures (`tests/data/`)

| File | Description |
|------|-------------|
| `datasets_normalized_selected.h5` | Normalized, feature-selected expression matrix (input to PCA) |
| `datasets_pcas.tsv` | PCA embedding produced from the above (input to kNN) |
| `datasets_knn.h5` | kNN graph produced from the above (input to clustering) |

The three files form a chain: normalized → PCA → kNN → cluster. Adding a new stage fixture means running the previous stage's entrypoint and committing the output to `tests/data/`.
