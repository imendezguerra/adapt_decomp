# Containers

Maintainer notes on the `adapt_decomp` container image: what it is, how to build, run and test it,
and how it is released. Commands are for macOS and Linux, from the repository root. Users
have their own page, [`docs/how-to/run-in-a-container.md`](../docs/how-to/run-in-a-container.md).

- [The basics](#the-basics)
- [What is in the image](#what-is-in-the-image)
- [Build it](#build-it)
- [Run it](#run-it)
- [Test it](#test-it)
- [Publish it](#publish-it)
- [Update it](#update-it)
- [Troubleshooting](#troubleshooting)
- [To do](#to-do)

## The basics

- **Dockerfile:** the recipe. Each instruction makes a cached *layer*, and a rebuild only repeats
  the steps from the first change onwards.
- **Image:** the result of `docker build`: Linux, Python, the dependencies and `adapt_decomp`,
  all at fixed versions.
- **Container:** one run of an image. With `--rm` it is deleted afterwards, so results must go to a
  mounted folder.
- **Registry:** where images are published. Ours is GitHub's, `ghcr.io`.
- **Tag and digest:** a tag (`2.0.0`) is a name that can be moved to another image. A digest
  (`sha256:…`) is a fingerprint that always means the same image.
- **Architecture:** Intel and AMD computers use `amd64`, Apple Silicon Macs `arm64`. We publish both
  under one tag, and Docker downloads the right one.

## What is in the image

| File | Role |
|---|---|
| [`environment.runtime.yaml`](../environment.runtime.yaml) | Dependencies: the pins of `environment.yaml`, without the development tools |
| `dist/*.whl` | The package, as the same wheel that goes to PyPI |
| [`Dockerfile`](../Dockerfile) | Installs both. Stage `runtime` is the published image; stage `test` adds pytest and the tests |
| [`.dockerignore`](../.dockerignore) | Keeps everything else, such as `data/` and `.env`, out of the build |

- **CPU only:** `ADAPT_DECOMP_DEVICE=cpu` makes the CLI ignore the `device` set in a YAML. Python
  scripts must set `device="cpu"` themselves.
- **8 threads:** best on machines with 8 or more cores. See [Threads](#threads) to change it.
- **CBSS only:** SCD and Weights & Biases need the native install.
- **No data or configs:** you mount them when you run it.
- **Reproducibility:** amd64 and arm64 results agree within tolerance, not bit for bit. Published
  numbers use amd64.

## Build it

```sh
rm -f dist/*.whl                                       # only the wheels: dist/ also holds the Zenodo zips
python -m pip wheel --no-deps -w dist .                # repeat whenever src/ changes
docker build --target runtime -t adapt-decomp:dev .    # always pass --target
docker run --rm adapt-decomp:dev data list             # check that it works
```

This builds for your own machine's architecture. The release builds both.

## Run it

The user guide's
[Run in a container](https://imendezguerra.github.io/adapt_decomp/how-to/run-in-a-container/) explains
the options, Windows and Apptainer. To run the example on your own build, with the data already in
`data/`:

```sh
docker run --rm -v "${PWD}/data:/work/data" adapt-decomp:dev calibrate_and_process \
  data/fdsi_example/data/sub-01/noisy/sub-01_FDSI_triangular-ramp40s_snr30dB_emg.npz \
  --gt data/fdsi_example/data/sub-01/clean/sub-01_FDSI_triangular-ramp40s_spikes.npz \
  --calib_end 10240 --preset benchmarks --out_dir data/fdsi_example/outputs/container
```

Linux: add `--user "$(id -u):$(id -g)"` after `--rm`.

### Threads

The image uses 8 threads. On a machine with fewer cores, or a cluster job with fewer cores
allocated, it runs several times slower: set the threads to about the number of cores instead.
On larger machines, more threads can be a little faster.

```sh
docker run --rm -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 ...
apptainer exec --env OMP_NUM_THREADS=4,OPENBLAS_NUM_THREADS=4 ...
```

Timed on the example run, on a 15-core Mac:

| Threads | 1 | 2 | 4 | 8 | 12 | 15 (all) |
|---|---|---|---|---|---|---|
| ms per batch | 104 | 59 | 37 | 24 | 21 | 124 |

With 4 cores, 8 threads took 112 ms per batch and 4 threads 36 ms. Using every core is slow
because nothing is left for the rest of the system. Python scripts run in the container can also
set the threads with `torch.set_num_threads`.

## Test it

```sh
docker build --target test -t adapt-decomp:test .
docker run --rm adapt-decomp:test                      # fast tests

# Reproducibility test: needs the NeuroMotion data (make data) and ends with "4 passed"
docker run --rm -v "$PWD/data:/opt/adapt_decomp/data:ro" adapt-decomp:test tests/reproducibility -m repro -rs
```

The tests run against the installed wheel, not `src/`. Tests that need repository files outside
`tests/` are skipped in the `Dockerfile`'s last line (`-k "not pack_data"`).

## Publish it

You don't push images by hand. [`publish.yml`](workflows/publish.yml) releases the image with the
PyPI package: same trigger, same wheel, one approval.

```text
Publish a GitHub release (or Run workflow, to rehearse)
  └─ test               the full CI suite
     └─ build           one wheel; its version must match the tag
        └─ image        amd64 and arm64: build from that wheel, test, push without a tag
           └─ publish   PyPI after your approval (TestPyPI in a rehearsal)
              └─ tag-image   join both architectures as adapt-decomp:X.Y.Z
```

The image comes before the PyPI upload because an upload can't be undone. It gets its tag after,
so a version tag never exists without its PyPI release. A rehearsal tags it `X.Y.Z-rehearsal`.

The steps, the one-off setup and what to do when a job fails are in [`RELEASING.md`](RELEASING.md).

## Update it

- **Dependencies:** copy changed pins from `environment.yaml` to `environment.runtime.yaml`.
- **Base image:** the `FROM` line is pinned by digest, so every build starts from the same image but
  gets no security fixes. To update it, run the command below and copy the `Digest:` line at the
  **top** of the output into the `Dockerfile`. Those under `Manifests:` are for one architecture only.
    ```sh
    docker buildx imagetools inspect mambaorg/micromamba:2.5-debian12-slim
    ```

## Troubleshooting

| Symptom | Fix |
|---|---|
| A file "does not exist", but it does | The container only sees the folder in `-v`: put the file in `data/` and run from the folder that contains it. Docker creates a missing `data/`, empty, instead of failing. `\` only works on Windows |
| `Permission denied` writing outputs (Linux) | Add `--user "$(id -u):$(id -g)"` |
| Much slower than the native install | More threads than cores: lower them ([Threads](#threads)) |
| Exit code 137 | Out of memory: raise it in Docker Desktop's settings |
| `exec format error` | The image was built for the other architecture: rebuild it on this machine |
| Something else | Look inside: `docker run --rm -it --entrypoint bash adapt-decomp:dev` |

Docker keeps images and build caches on your machine, inside Docker Desktop's virtual disk on macOS
and Windows. Use `docker system df` to see the space they take, `docker image rm <image>` to delete
an image and `docker builder prune` to clear the unused cache.

## To do

1. Rehearse the release: `publish.yml`'s image jobs haven't run on GitHub yet.
2. Optional: build the image on pull requests that change it, and compare the two environment files
   in `ci/check_deps_sync.py`.
