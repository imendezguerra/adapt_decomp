# Containers

Maintainer notes: how to package `adapt_decomp` as a CPU-only container image that runs on
Linux, macOS and Windows. New to Docker: read [Background](#background), then work through the
[tutorial](#tutorial-build-the-image-yourself). The sections after it plan the rest: testing the
image in CI and releasing it alongside the PyPI package ([`RELEASING.md`](RELEASING.md)). Nothing
here is implemented yet.

- [Background](#background)
- [Design decisions](#design-decisions)
- [Tutorial: build the image yourself](#tutorial-build-the-image-yourself)
- [Passing inputs: YAML and the CLI](#passing-inputs-yaml-and-the-cli)
- [CI/CD](#cicd)
- [User documentation](#user-documentation)
- [Kubernetes](#kubernetes)
- [Order of work](#order-of-work)

## Background

**The pieces:**
- **Dockerfile:** a recipe, one instruction per line. Each instruction makes a cached
  *layer*, and a rebuild reuses every layer above the first one that changed, so slow,
  stable steps go first.
- **Image:** the result of `docker build`, identified by a tag (`adapt-decomp:2.0.0`) and a
  digest (`sha256:…`). Only the digest is immutable.
- **Container:** a running instance of an image, thrown away after the run (`--rm`).
  Anything worth keeping is written to a mounted folder.
- **Registry:** stores images (GitHub Container Registry, GHCR). `docker pull` copies an
  image to the machine that runs it.
- **Apptainer:** runs the same images on HPC clusters, without root access.

**Where a container runs:** wherever it is started. It is an ordinary process on the host's
Linux kernel, isolated by namespaces and capped by cgroups. It is not a virtual machine.
On macOS and Windows, Docker Desktop runs a small Linux VM (on Windows through WSL2) and the
containers run inside it. On the HPC, the job scheduler allocates a node and Apptainer runs
the image inside that job. For the files, see
[Where Docker stores everything](#where-docker-stores-everything).

**What the image fixes, and what the host decides:**

| Fixed by the image | Decided by the host at run time |
|---|---|
| OS libraries, Python, torch, numpy, the math library, `adapt_decomp`, their versions | CPU count, memory, GPU, CPU architecture, disk |

An image doesn't request resources. Mismatches are handled as follows:

| Mismatch | What happens | In this repo |
|---|---|---|
| CPU architecture | An amd64 image on arm64 runs under emulation (slow); without emulation it fails with `exec format error` | Publish a multi-architecture image: each host pulls its own variant |
| Memory | Not reserved, only capped; above the limit the kernel kills the process (exit 137) | The search reads the cgroup limit and fits to it; single `decompose` / `process_data` runs have no check |
| CPUs and threads | The container sees the cores its limits allow | `available_cores()` (`joblib.cpu_count`) respects container limits; a single run under `--cpus` alone may start too many torch threads (slower, not wrong) |
| GPU | Needs host support (`--gpus all`, `apptainer --nv`); MPS never reaches Linux containers | CPU-only image; `device: cuda` or `mps` in a YAML raises |
| Disk | Apptainer images are read-only; Docker discards writes outside mounts | Outputs must go to a mounted folder; `/dev/shm` is 64 MB by default (`--shm-size`) |

**Linux, macOS and Windows:** all three run the same Linux image; macOS and Windows run it in
Docker Desktop's VM. What differs:

| Topic | Linux | macOS | Windows |
|---|---|---|---|
| Image variant | amd64 or arm64 | arm64 (Apple Silicon) | amd64 (or arm64) |
| Resources | The machine, or `--cpus` / `--memory` | Docker Desktop settings | `%UserProfile%\.wslconfig` (WSL2 takes up to half the RAM by default) |
| Mount syntax | `-v "$PWD/data:/data"` | same | PowerShell `-v "${PWD}\data:/data"`, cmd `-v "%cd%\data:/data"` |
| Output file ownership | Needs `--user "$(id -u):$(id -g)"` | Handled by Docker Desktop | Handled by Docker Desktop |
| Mounted-file speed | Native | Good (VirtioFS) | Slow from `C:\`: keep large data in the WSL2 filesystem |
| GPU in containers | NVIDIA, with the container toolkit | Never | NVIDIA, through WSL2 |
| Apptainer | Yes (HPC) | No | No |

Docker Desktop is free for personal use, education, non-commercial open source and small
companies. Podman Desktop, Rancher Desktop and Colima (macOS) run the same images.

**Numerical reproducibility:** amd64 and arm64 use different math libraries, so their
results agree within tolerance (what the repro test checks), not bit for bit. The reference
for published numbers is **amd64**. Different Intel and AMD CPUs can also differ slightly.

## Design decisions

1. **CPU only, one Linux image for `linux/amd64` and `linux/arm64`.** The docs already say the
   GPU isn't much faster, and a CUDA image would be amd64-only and over 5 GB.
2. **The image contains the software only.** Data, configs and outputs stay with the user and
   are mounted at three fixed paths: `/data` (read-only), `/configs` (read-only) and
   `/outputs`.
3. **The image is built from the wheel, not from `src/` or from PyPI** (see below).
4. **Tests live in a separate `test` stage** of the Dockerfile, which CI builds and runs and
   which is never published.
5. **The `adapt-decomp` CLI is the image's interface.** It is the entry point, so a container
   takes the same arguments as the CLI.
6. **The hyperparameter search is in the image but not tested or documented there.** The CLI
   imports `optuna` and the `optimize` module at startup, so the package goes in whole.
7. **CBSS calibration only.** The `scd` and `wandb` extras are left out to keep the image small.
   A `--calib_config` with `method: scd` needs the native install.

### Build from the repository, from PyPI, or from the wheel?

| Source | Pros | Cons |
|---|---|---|
| `src/` in the repository (`pip install .`) | Works on any commit and PR | Builds the package a second time, separately from the PyPI wheel; needs `pyproject.toml`, `README.md`, `LICENSE` and a pinned setuptools in the image |
| PyPI (`pip install adapt-decomp==X.Y.Z`) | The exact file users install | Only exists after the PyPI upload, so PR images and pre-release tests are impossible; plain pip resolves pyproject's *ranges*, losing the conda pins and the math-library choice |
| **The wheel built once in CI (recommended)** | The **same file** goes to PyPI and into the image ("build once, publish everywhere"); works on PRs and pre-releases; the image needs no source, README or build tools | Building locally takes two commands (the wheel, then `docker build`) |

**How PyPI and the image relate:** both carry the same version and the same wheel, from the
same tagged commit.
- **PyPI:** the wheel with pyproject's lower bounds, for users who manage their own
  environment.
- **The image:** that wheel installed with `--no-deps` into the exact pins of
  `environment.runtime.yaml`, plus the OS libraries. It's the frozen, reproducible way to run
  that release.

Neither depends on the other: `publish.yml` builds the wheel once, and both publishing jobs
download that one artifact.

## Tutorial: build the image yourself

You write four things in the repository root, in this order: `environment.runtime.yaml`,
`.dockerignore`, the wheel and the `Dockerfile`. Each step ends with a check; don't move on
until it passes. The commands are for Windows PowerShell; on Linux and macOS, replace the
line-ending `` ` `` with `\` and `${PWD}\data` with `$PWD/data`.

### Step 0. Meet Docker

Start Docker Desktop, then:

```powershell
docker version                                  # needs a Client and a Server section
docker run --rm -it python:3.12-slim bash       # a shell inside a container
```

In that shell, run `ls /`, `whoami` and `touch /tmp/hello`, then `exit`. Start it again and look
for `/tmp/hello`.

**Check:** the file is gone, and you can say why (`--rm`, and each container starts from the
unchanged image). This is why results must go to a mounted folder.

### Step 1. `environment.runtime.yaml`: what to install

This file is a trimmed copy of `environment.yaml`: it keeps what the package needs to run, and
drops the tools only used to develop it.

1. **Copy the file:**
    ```powershell
    Copy-Item environment.yaml environment.runtime.yaml
    ```
2. **Delete what the image doesn't need:**

    | Delete | Why |
    |---|---|
    | The comment block at the top | It describes the development environment |
    | `wandb` | Optional: only used to log searches |
    | Everything from `# Dev` to the end | Testing, linting and docs tools, SCD, and `-e .`, which installs from the source folder; the image installs the wheel instead |

3. **Add `libblas=*=*openblas`** under `pip`. `libblas` does the matrix maths and comes in several
   builds (MKL, OpenBLAS...). The format is `name=version=build`: any version, but the OpenBLAS
   build. Without it, conda chooses, and may choose differently on Intel and ARM.

The result (if `environment.yaml` has newer pins, use those):

```yaml
# Runtime pins for the container image, copied from environment.yaml
name: adapt_decomp
channels:
  - conda-forge
  - nodefaults
dependencies:
  - python=3.12.3
  - pip
  - libblas=*=*openblas    # one math library on both architectures
  - pytorch==2.11.0
  - numpy==1.26.4
  - scipy==1.17.1
  - scikit-learn==1.9.1
  - joblib==1.5.3
  - psutil==7.2.2
  - pandas==3.0.2
  - h5py==3.16.0
  - matplotlib==3.10.9
  - seaborn==0.13.2
  - plotly==7.1.0
  - tqdm==4.67.3
  - loguru==0.7.3
  - pyyaml==6.0.3
  - optuna==4.8.0
  - cmaes==0.13.0
  - typer==0.27.2
```

**Check:** compare the two files:

```powershell
Compare-Object (Get-Content environment.yaml) (Get-Content environment.runtime.yaml)
```

`<=` marks lines only in the original: the ones you deleted. `=>` marks lines only in the new
file: the comment, `libblas`, and `nodefaults` if you removed its comment. A package there means
its version was changed by mistake. Whether conda can install these versions together on Linux is
tested by the build in Step 4.

Why does the file list `pytorch` and `numpy`, but not `adapt_decomp` itself? The two `COPY` lines
in Step 4 answer it.

### Step 2. `.dockerignore`: what the build can see

`docker build .` can send the whole folder, the *build context*, to Docker. Here that includes
tens of GB in `data/` and `dist/`, and `.env`, which must never end up in an image. So exclude
everything, then allow what is needed:

```gitignore
*
!environment.runtime.yaml
!dist/*.whl
!tests/
**/__pycache__
```

**Check:** in Step 4's output, the `transferring context` line shows well under 10 MB.

### Step 3. The wheel: your package as one file

```powershell
Remove-Item dist\*.whl                          # only the wheels: dist\ also holds the Zenodo zips
python -m pip wheel --no-deps -w dist .         # in the adapt_decomp conda environment
```

> **Never empty `dist/`.** `scripts/pack_data.py` writes the Zenodo archives there.

**Check:** `dist/` holds exactly one `.whl`, with the current version in its name. Rebuild it
whenever `src/` changes: the image only sees the wheel.

### Step 4. `Dockerfile`: the smallest one that works

```dockerfile
# syntax=docker/dockerfile:1
FROM mambaorg/micromamba:2.5-debian12-slim AS runtime
ENV PATH=/opt/conda/bin:$PATH

# Environment: slow, changes rarely
COPY environment.runtime.yaml /tmp/env.yaml
RUN micromamba install -y -n base -f /tmp/env.yaml && micromamba clean --all --yes

# Package: fast, changes often
COPY dist/*.whl /tmp/dist/
RUN pip install --no-deps --no-cache-dir /tmp/dist/*.whl

WORKDIR /work
ENTRYPOINT ["adapt-decomp"]
CMD ["--help"]
```

| Line | Why |
|---|---|
| `FROM` | The starting image: a small Debian with micromamba |
| `ENV PATH` | Finds the environment's commands without activating it |
| `COPY`, then `RUN` | Each makes a layer. The environment comes first, so a new wheel doesn't reinstall it |
| `micromamba clean` in the same `RUN` | Files deleted in a *later* layer still count towards the image size |
| `--no-deps` | pip must not replace the pinned conda packages |
| `ENTRYPOINT` and `CMD` | The command always run, and its default arguments. Yours replace `CMD` only |

```powershell
docker build --target runtime -t adapt-decomp:dev .
docker run --rm adapt-decomp:dev                # same as: adapt-decomp --help
docker run --rm adapt-decomp:dev data list
```

**Check:** the help text appears. Then learn the cache: build again without changing anything
and read which steps say `CACHED`. Rebuild the wheel after editing a docstring: which steps run
now? What would happen if the two `COPY` lines were swapped?

### Step 5. Run it on real data

The container can't see your files until you mount them: `-v host-path:container-path`, with
`:ro` for read-only. This calibrates on the first 5 s of the example recording and adapts the
rest.

Windows (PowerShell):

```powershell
docker run --rm `
  -v "${PWD}\data\fdsi_example\data:/data:ro" `
  -v "${PWD}\data\fdsi_example\outputs:/outputs" `
  adapt-decomp:dev calibrate_and_process `
  /data/sub-01/noisy/sub-01_FDSI_triangular-ramp40s_snr30dB_emg.npz `
  --gt /data/sub-01/clean/sub-01_FDSI_triangular-ramp40s_spikes.npz `
  --calib_stop 10240 --preset muniverse --out_dir /outputs/docker
```

macOS:

```sh
docker run --rm \
  -v "$PWD/data/fdsi_example/data:/data:ro" \
  -v "$PWD/data/fdsi_example/outputs:/outputs" \
  adapt-decomp:dev calibrate_and_process \
  /data/sub-01/noisy/sub-01_FDSI_triangular-ramp40s_snr30dB_emg.npz \
  --gt /data/sub-01/clean/sub-01_FDSI_triangular-ramp40s_spikes.npz \
  --calib_stop 10240 --preset muniverse --out_dir /outputs/docker
```

Linux:

```sh
mkdir -p data/fdsi_example/outputs
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/data/fdsi_example/data:/data:ro" \
  -v "$PWD/data/fdsi_example/outputs:/outputs" \
  adapt-decomp:dev calibrate_and_process \
  /data/sub-01/noisy/sub-01_FDSI_triangular-ramp40s_snr30dB_emg.npz \
  --gt /data/sub-01/clean/sub-01_FDSI_triangular-ramp40s_spikes.npz \
  --calib_stop 10240 --preset muniverse --out_dir /outputs/docker
```

On Linux, the image's own user (`mambauser`, from the base image) usually can't write to your
folder; `--user` runs as you instead, so the run can write and the files are yours. Create the
outputs folder first: if Docker creates it, it belongs to root and the run can't write to it.

If an input file "does not exist", check the host path: `-v` creates a missing host folder,
empty, instead of failing. On macOS and Linux, `\` in a path does exactly that.

Everything after the image name goes to `adapt-decomp`, so its paths are **container** paths.

**Check:** `data\fdsi_example\outputs\docker` holds `adapted.h5`, `calibration.h5` and `calibration_config.yaml`.
Run the same command without Docker and compare the number of units. Then leave out the
`/outputs` mount: where did the results go?

Your own configs work the same way: mount `configs` at `/configs:ro` and pass
`--calib_config /configs/cbss.yaml`.

### Step 6. Look inside when something breaks

The image's entry point is the CLI; `--entrypoint` replaces it:

```powershell
docker run --rm -it --entrypoint bash adapt-decomp:dev                  # look around
docker run --rm --entrypoint python adapt-decomp:dev -c "import torch; print(torch.__config__.show())"
docker history adapt-decomp:dev                                         # size of each layer
```

**Check:** you know which layer takes most of the space, and which BLAS torch uses (it should be
OpenBLAS, from Step 1).

### Step 7. Make it fit to publish

Three independent changes to the `Dockerfile`. Make one at a time and rebuild after each.

**1. Pin the base image, so that every build starts from the same one.** The `FROM` image is
published by someone else, and its tag can change:
- **Tag** (`2.5-debian12-slim`): a name. Its owners can point it at a new image at any time, so
  the same `Dockerfile` could give a different result next year.
- **Digest** (`sha256:…`): a fingerprint of the contents. It always means exactly the same image.
- **Manifest:** the description of one image for one architecture, listing its layers. A tag that
  covers several architectures points to an *index*, which is a list of manifests.

Look up the digests:

```sh
docker buildx imagetools inspect mambaorg/micromamba:2.5-debian12-slim
```

```text
2.5-debian12-slim  ->  index       sha256:96370c56...   <- use this one
                       |- amd64    sha256:7bc78f34...
                       |- arm64    sha256:6e202871...
                       `- ...
```

Use the index digest: the `Digest:` line at the top of the output, not one under `Manifests:`.
Docker then picks the right manifest for each machine; pinning a single architecture's manifest
would break the build for the other (Step 8).

Put it on the `FROM` line, after the tag, joined with `@` (value from December 2026):

```dockerfile
FROM mambaorg/micromamba:2.5-debian12-slim@sha256:96370c56a35f5151d9f70885f673e17c44f76c8872e5d29c7808c60519fd2e93 AS runtime
```

Docker uses the digest and ignores the tag, which stays to show people the version. A pinned image
no longer gets updates, security fixes included: to update it, look up the digest again and
replace it.

**2. Set environment variables, so that it works for any user.** With `--user` or Apptainer, the
user may have no writable home folder in the container, but `/tmp` is writable by everyone.

| Variable | Effect |
|---|---|
| `PYTHONUNBUFFERED=1` | Printed output appears immediately |
| `MPLBACKEND=Agg` | Matplotlib draws to files: there is no screen |
| `MPLCONFIGDIR`, `XDG_CACHE_HOME` | Caches go to `/tmp` |
| `ADAPT_DECOMP_DEVICE=cpu` | The CLI uses the CPU, whatever `device` a YAML sets |

**3. Add a `test` stage, to check the image itself.** Each `FROM` starts a stage, and
`FROM runtime AS test` continues from the finished `runtime` image. One file then gives two images:
- `runtime`: the one you publish, without pytest or the tests.
- `test`: the same software plus the tests. They run against the installed wheel, not `src/`.

The `Dockerfile` after the three changes:

```dockerfile
# syntax=docker/dockerfile:1
FROM mambaorg/micromamba:2.5-debian12-slim@sha256:<digest> AS runtime
ENV PATH=/opt/conda/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/.cache \
    ADAPT_DECOMP_DEVICE=cpu

# Environment: slow, changes rarely
COPY environment.runtime.yaml /tmp/env.yaml
RUN micromamba install -y -n base -f /tmp/env.yaml && micromamba clean --all --yes

# Package: fast, changes often
COPY dist/*.whl /tmp/dist/
RUN pip install --no-deps --no-cache-dir /tmp/dist/*.whl

# Recorded in every saved result; last, as they change with every build
ARG COMMIT=""
ARG IMAGE=""
ENV ADAPT_DECOMP_COMMIT=$COMMIT \
    ADAPT_DECOMP_IMAGE=$IMAGE

WORKDIR /work
ENTRYPOINT ["adapt-decomp"]
CMD ["--help"]

# Tests: never published
FROM runtime AS test
RUN micromamba install -y -n base -c conda-forge pytest=9.0.3 && micromamba clean --all --yes
COPY tests/ /opt/adapt_decomp/tests/
WORKDIR /opt/adapt_decomp
ENTRYPOINT ["python", "-m", "pytest"]
CMD ["-m", "not slow and not repro", "-k", "not pack_data", "--ignore=tests/benchmarks"]
```

Build both images and run the fast tests:

```sh
docker build --target runtime -t adapt-decomp:dev .    # the image to publish
docker build --target test -t adapt-decomp:test .      # reuses the cached runtime layers
docker run --rm adapt-decomp:test
```

The image has no git repository, so pass it the commit and its own tag for the results to record
(optional; they are null otherwise):

```sh
docker build --target runtime -t adapt-decomp:dev \
  --build-arg COMMIT="$(git describe --always --abbrev=40 --dirty --exclude '*')" \
  --build-arg IMAGE=adapt-decomp:dev .
```

Always pass `--target`: without it, Docker builds the last stage, which is now `test`.

Then run the reproducibility test, which needs the NeuroMotion data (`make data`).

Windows (PowerShell):

```powershell
docker run --rm -v "${PWD}\data:/opt/adapt_decomp/data:ro" adapt-decomp:test tests/reproducibility -m repro -rs
```

macOS and Linux:

```sh
docker run --rm -v "$PWD/data:/opt/adapt_decomp/data:ro" adapt-decomp:test tests/reproducibility -m repro -rs
```

**Check:** the fast tests pass, and the reproducibility run ends with `4 passed`. If it says
`4 skipped`, the data wasn't found: check the mount path (`-rs` prints the reason).

`-k "not pack_data"` skips two tests that need `scripts/pack_data.py`, which isn't in the image.
If another test fails only because it needs a repository file outside `tests/`, skip it the same
way. Any other failure is a real problem. Warnings about unknown marks and the pytest cache are
harmless.

### Step 8. Both architectures

`docker build` makes an image for the architecture of the machine it runs on: arm64 on an Apple
Silicon Mac, amd64 on an Intel or AMD PC. It runs natively there, but on the other architecture it
is slow (emulated) or fails with `exec format error`. To see which one you built:

```sh
docker image inspect adapt-decomp:dev --format '{{.Os}}/{{.Architecture}}'
```

To serve everyone, publish both variants under one tag: `docker pull` then picks the right one for
each machine, as it already does for the base image (Step 7). The match has two limits:
- **CPU model:** Docker matches the architecture, not the processor. OpenBLAS picks the fastest
  routines for the CPU at run time, so results can differ slightly between machines.
- **GPU:** never used, because the image is CPU-only. On a Mac, containers can't reach the GPU at
  all, so a native install with `device: mps` may be faster.

Build both variants:

```powershell
docker buildx create --use --name multi         # one-off: a builder for several platforms
docker buildx build --platform linux/amd64,linux/arm64 --target runtime .
```

One of the two is emulated, so this is slow. It only proves that both build: without `--push`,
the result stays in the build cache.

**Check:** both platforms finish, which means every pin also exists for Linux on ARM.

### Step 9. HPC (Apptainer)

Once the image is published ([CI/CD](#cicd)):

```sh
apptainer pull adapt-decomp_2.0.0.sif docker://ghcr.io/imendezguerra/adapt-decomp:2.0.0
apptainer exec --bind data:/data:ro,outputs:/outputs adapt-decomp_2.0.0.sif \
  adapt-decomp calibrate_and_process /data/rec_emg.npz ...
```

Pull the `.sif` once to shared storage; every job reuses it. Jobs keep their PBS or SLURM
allocation, and the CLI respects it.

### Where Docker stores everything

Images, containers, volumes and the build cache stay on your machine; only `docker push`, or a
build with `--push`, uploads anything. On Linux they are in `/var/lib/docker` by default. On macOS
and Windows they are inside Docker Desktop's VM, whose disk is a file on the host (on macOS, under
`~/Library/Containers/com.docker.docker/Data/vms`). Don't edit these files by hand: use `docker`
commands or the Docker Desktop app. Outputs in a mounted folder are ordinary files on the host.

| Item | What it is | List it |
|---|---|---|
| Images | `adapt-decomp:dev` and `:test`, about 3.5 GB each but sharing most layers | `docker images` |
| Containers | Runs without `--rm`, and the Step 8 builder (`buildx_buildkit_multi0`) | `docker ps -a --size` |
| Volumes | The Step 8 builder's own build cache | `docker volume ls` |
| Build cache | Saved layers that make rebuilds fast | `docker buildx du` |

To see what takes space, and free it:

```sh
docker system df             # space used by each type
docker buildx use default    # go back to the normal builder
docker buildx rm multi       # remove the Step 8 builder and its cache
docker builder prune         # remove unused build cache
```

Removing the builder or the cache only makes the next build slower. While `multi` is selected,
`docker build` may leave its result in that builder's cache, missing from `docker images`: add
`--load`, or switch back to `default`.

## Passing inputs: YAML and the CLI

**Keep YAML config files (mounted read-only), plus CLI arguments for data paths and per-run
options.** This is how the CLI already works, and it suits the repo:
- `CBSSConfig` and `AdaptConfig` serialise natively to YAML (`to_yaml` / `from_yaml`). The
  same files work natively and in the container.
- YAMLs can be partial (missing fields take their defaults), and `--preset` needs no file.
- For CBSS and the adaptation, configs contain no file paths, because data paths are CLI
  arguments. The container-path problem only affects the search's pool YAML, which is out of
  scope.

The alternatives are worse:
- **One flag per field:** over 50 fields, drifting from the dataclasses.
- **Environment variables:** flat strings, which can't express `ch_map` or `ch_mask`.
- **JSON:** a second format, no better than YAML.
- **Standard input:** no file to cite or re-run.
- **A single "run spec" file:** duplicates the CLI and brings container paths back.

**Gaps to fix before the first image release:**
1. **Device (done).** The image has no GPU, so a YAML with `device: cuda` or `mps` would fail in
   it, including a `calibration_config.yaml` saved by a native GPU run. The image sets
   `ADAPT_DECOMP_DEVICE=cpu`, which overrides `device` in the CLI. Python scripts run with
   `--entrypoint python` still set `device` themselves.
2. **Provenance (done).** Every result embeds its configs and a run record (`result.run`): the
   command, input, commit, image tag, machine and package versions. The release job must pass the
   `COMMIT` and `IMAGE` build arguments (Step 7). An image can't contain its own digest: find it
   from the tag.
3. **Old calibrations.** Outputs are HDF5, readable outside the container. Calibrations pickled
   by earlier versions still load, but unpickling a file can run code: only load your own.
4. **Input format.** Only `npz` (an array under the key `emg`) and the NeuroMotion HDF5 are
   read. Document `np.savez("rec_emg.npz", emg=array)`, or add `.mat` and `.csv` loaders.
5. **Seeds.** `random_seed` must stay fixed (1909 by default); `random_seed: null` gives a
   different decomposition on every run.

## CI/CD

The image follows the existing pattern: `ci.yml` tests every PR and push, and `publish.yml`,
on a GitHub release, re-runs CI, checks the version and waits for approval before
publishing.

### `container.yml`: build and test, never publish

- **Triggers:** `pull_request` and `push` to `main`, filtered to changes in `Dockerfile`,
  `.dockerignore`, `environment.runtime.yaml`, `src/**`, `tests/**` and `pyproject.toml`;
  plus `workflow_call` (for `publish.yml`) and `workflow_dispatch`.
- **Job `wheel`:** `python -m build --wheel`, uploaded as an artifact.
- **Job `deps`:** extend `ci/check_deps_sync.py` to fail if a pin in `environment.runtime.yaml`
  differs from `environment.yaml`.
- **Job `image`:** a matrix of native runners, with no emulation:

  | Runner | Platform |
  |---|---|
  | `ubuntu-latest` | `linux/amd64` |
  | `ubuntu-24.04-arm` | `linux/arm64` |

  Each runner downloads the wheel and builds the `test` target, then runs it. It then builds
  `runtime` and smoke-tests it: `--help`, `data list`, and a `calibrate_and_process` on a
  synthetic recording, written to a mounted temporary folder with `--user`.
- **Cache:** `docker/build-push-action` with `cache-from` / `cache-to: type=gha,scope=<arch>`,
  so an unchanged environment layer rebuilds in seconds.
- **Job `repro`:** restore the `neuromotion-data-zenodo.22880910` cache, as `ci.yml`'s
  `pinned-env` job does, and run Step 7's repro command on both architectures.

Skeleton of the image job:
```yaml
  image:
    needs: wheel
    strategy:
      fail-fast: false
      matrix:
        include:
          - { runner: ubuntu-latest,    platform: linux/amd64, arch: amd64 }
          - { runner: ubuntu-24.04-arm, platform: linux/arm64, arch: arm64 }
    runs-on: ${{ matrix.runner }}
    steps:
      - uses: actions/checkout@v7
      - uses: actions/download-artifact@v8
        with: { name: wheel, path: dist/ }
      - uses: docker/setup-buildx-action@v3
      - uses: docker/build-push-action@v6
        with:
          context: .
          target: test
          platforms: ${{ matrix.platform }}
          load: true
          tags: adapt-decomp:test
          cache-from: type=gha,scope=${{ matrix.arch }}
          cache-to: type=gha,mode=max,scope=${{ matrix.arch }}
      - run: docker run --rm adapt-decomp:test
```
Check the latest majors of the Docker actions when writing it.

### `publish.yml`: push only on a release

- **Gates:** call `container.yml` next to the existing `ci.yml` call. The image jobs depend on
  the existing `build` job, so they run only after the tag matches `__version__`,
  `CITATION.cff` and `CHANGELOG.md`, and they download its `dist` artifact: the same wheel
  PyPI receives.
- **Approval:** a new `ghcr` environment, with you as required reviewer and the `v*` tag rule,
  like `pypi`.
- **Publishing:**
  - each architecture builds `runtime` natively and pushes it **by digest only**
    (`outputs: type=image,push-by-digest=true,push=true`);
  - a final job joins the digests into one multi-architecture tag:
    `docker buildx imagetools create`;
  - `docker/metadata-action` derives the tags (`X.Y.Z`, `X.Y`, `latest`) and the OCI labels
    (source, version, revision, licences).
- **Permissions:** `packages: write` (push with `GITHUB_TOKEN`, no stored secret),
  `id-token: write` and `attestations: write`.
- **Supply chain:** `provenance: true` and `sbom: true` in `build-push-action`, plus
  `actions/attest-build-provenance`. Users can then verify the image was built by this
  workflow from this commit.
- **Citation:** attach `image-digest.txt` (the final digest) to the GitHub release, next to
  the wheel and the sdist.
- **Rehearsal:** `workflow_dispatch` pushes a pre-release tag (`X.Y.Zrc1`), the equivalent of
  the TestPyPI rehearsal.

### Policies (add to `RELEASING.md`)

- **Never re-push a released tag.** GHCR allows overwriting tags, unlike PyPI. A broken image
  gets a new patch version.
- **One-off setup:** the first push creates a *private* GHCR package. Make it public and link
  it to the repository. Create the `ghcr` environment.
- **Maintenance:** Dependabot is off, so add the base-image digest and the Docker actions to
  the manual-update list.
- **macOS and Windows:** hosted macOS runners can't run Docker, and Windows runners only run
  Windows containers. CI tests the Linux image, which is exactly what Docker Desktop runs.
  Release-checklist item: run the user docs' commands once on a Mac and once on Windows.

## User documentation

### New page: `docs/how-to/run-in-a-container.md`

Add it to `mkdocs.yml`'s *User guide*, after *Run on a cluster*. Outline:

1. **When to use it:** to reproduce results with a frozen software stack, or to run without
   installing Python. For speed and accurate timings, the native install is better.
2. **Install a container engine:** Docker Desktop (macOS, Windows), Docker Engine (Linux),
   Podman or Rancher Desktop as alternatives, Apptainer on clusters. Include the
   resource settings: Docker Desktop's *Resources*, and `.wslconfig` on Windows.
3. **Get the image:** `docker pull ghcr.io/imendezguerra/adapt-decomp:X.Y.Z`. Pin the version;
   don't use `latest` for work you will publish.
4. **Organise a study folder:** `data/`, `configs/`, `outputs/`, and the three mount points.
5. **Prepare the data:** the `npz` format, with a conversion snippet from MATLAB and CSV.
6. **Write the configs:** partial YAMLs, presets, `device` (always CPU in the image), and why
   `random_seed` must stay fixed.
7. **Run:** `decompose`, `process_data` and `calibrate_and_process`, with OS tabs (the theme
   already enables `pymdownx.tabbed`):

   ````markdown
   === "Linux"

       ```sh
       docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/data:ro" ...
       ```

   === "macOS"

       ```sh
       docker run --rm -v "$PWD/data:/data:ro" ...
       ```

   === "Windows (PowerShell)"

       ```powershell
       docker run --rm -v "${PWD}\data:/data:ro" ...
       ```
   ````

8. **Outputs:** `calibration.h5`, `calibration_config.yaml` and `adapted.h5`. Load them
   with `DecompositionResult.load` and `AdaptationResult.load`; `result.run` names the image.
9. **Use the Python API:** mount a script and run it with `--entrypoint python`.
10. **Reproduce and cite:** cite the image tag and digest
    (`docker inspect --format '{{index .RepoDigests 0}}' <image>`), and expect
    the same numbers on amd64, and agreement within tolerance on arm64.
11. **On a cluster:** `apptainer pull` / `apptainer exec`, with a PBS and a SLURM job example
    that links to *Run on a cluster*.
12. **Troubleshooting:**

    | Symptom | Cause | Fix |
    |---|---|---|
    | Exit code 137, no error | Out of memory in the container or VM | Raise Docker Desktop's or WSL2's memory, or `--memory` |
    | `exec format error` | Wrong architecture, no emulation | Pull without `--platform`; the image is multi-architecture |
    | `Permission denied` writing outputs (Linux) | Container runs as another user | Add `--user "$(id -u):$(id -g)"` |
    | Very slow on Windows | Data mounted from `C:\` | Keep data in the WSL2 filesystem |
    | Device error (`cuda`, `mps`) | GPU set in a YAML | The image is CPU-only. The CLI already overrides it (`ADAPT_DECOMP_DEVICE`); in a Python script, set `device="cpu"` |
    | `No such file` for a path that exists | Host path used instead of a container path | Use `/data/...`, `/configs/...`, `/outputs/...` |

### Other pages to update

- **`README.md` install section** (shown in `installation.md`): a third route, "Run with a
  container", linking to the new page.
- **`docs/how-to/run-on-a-cluster.md`:** an Apptainer section next to the conda one.
- **`docs/how-to/use-the-command-line.md`:** the files each command writes.
- **`docs/how-to/index.md`:** a row for the new page.
- **`CHANGELOG.md`:** the image, `environment.runtime.yaml`.
- **`RELEASING.md`:** the image steps in the overview table and the checklist, the one-off
  GHCR setup, and the policies above.
- **`CONTRIBUTING.md`:** building and testing the image locally (Steps 3, 4 and 7).

## Kubernetes

Kubernetes orchestrates containers across a cluster of machines: it schedules them, restarts
failures and scales services. It runs the same images unchanged, so nothing in this plan
blocks it. This repo doesn't need it:
- users run batch jobs on laptops and HPC clusters, where PBS or SLURM plus Apptainer is the
  standard;
- the adaptation isn't deployed as a long-running service.

**Where it would become relevant:**
- a lab whose compute is a Kubernetes cluster: one *Job* per recording, or an *Indexed Job*
  for a batch;
- serving the online adaptation as a streaming service.

**How the image would behave there:** a Job's `resources.requests` and `resources.limits`
become cgroup limits, which the search's planner already reads. Data would come from a
*PersistentVolumeClaim* mounted at `/data`. A minimal Job sets the image by digest, the
`args` (the CLI command), CPU and memory limits, and volume mounts.

**Recommendation:** don't maintain Kubernetes manifests. If a user asks, add one example Job
to the container page as an *advanced* note.

## Order of work

1. The tutorial's Steps 0–7: a tested image on your machine.
2. Step 8: both architectures, and compare the quickstart numbers.
3. `container.yml`: build and test on every PR.
4. The CLI gaps: done (`ADAPT_DECOMP_DEVICE` and the run record).
5. The release jobs in `publish.yml`, with the `ghcr` environment and a pre-release rehearsal.
6. User documentation: the new page and the updates above.
