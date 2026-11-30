# rapids-singlecell

A omnibenchmark module to use rapids-singlecell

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

## Profiling (optional)

Every entrypoint has a profiled twin, `pca-prof`, `knn-prof`, `cluster-prof` and
`cluster_embedding-prof` (`prof-*.py`, `src/prof.py`): the same script, same
arguments, run under [denet](https://github.com/btraven00/denet), which writes
`<output_dir>/denet.jsonl` (CPU, memory, threads, GPU) and `module.log`. Each job
starts with cold compilation caches (numba, CuPy kernels, the CUDA PTX cache);
`PROF_CACHE=warm` keeps the shared ones. The scripts also log their phases to
`<output_dir>/obkit-events.jsonl` with [obkit](https://github.com/omnibenchmark/obkit).

Both are optional: without denet the `-prof` entrypoints run the script
unprofiled, and without obkit no phases are logged. Nothing else changes.
