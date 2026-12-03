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
`cluster_embedding-prof`, which runs the same script under
[denet](https://github.com/btraven00/denet): `denet --json --gpu run pca.py`. denet must
be on `PATH` in the job's environment. With `--json` the JSONL trace (CPU, memory,
threads, GPU) goes to stdout and the script's own output to stderr; under omnibenchmark
both land in the job's log. The script runs with the same arguments and writes the same
outputs, and the exit code is the script's.

The scripts also log their phases to `<output_dir>/obkit-events.jsonl` with
[obkit](https://github.com/omnibenchmark/obkit), if it is installed.
