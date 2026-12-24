# Reproduce the results

Rerun the benchmark on your computer and check that you get the published scores.

## 1. Set up

Clone the repository, create its environment and download the recordings (10.3 GB):

```sh
git clone https://github.com/imendezguerra/adapt_decomp.git
cd adapt_decomp
conda env create -f environment.yaml
conda activate adapt_decomp

adapt-decomp data get fdsi_benchmark-data
```

Download the inputs only. A step whose outputs already exist is skipped, so with the published
outputs in place nothing would run. If you have them, first move
`data/fdsi_benchmark/outputs/{{ fdsi.version }}/` somewhere else.

## 2. Run

Choose one:

=== "With the published settings (about 2 h)"

    Uses the adaptation settings that the benchmark's searches chose.

    ```sh
    python -m benchmarks.fdsi calibrate --workers 8
    python -m benchmarks.fdsi apply --workers 8
    python -m benchmarks.fdsi collect
    ```

=== "From scratch (about 6.5 h)"

    Also repeats the searches that choose the settings.

    ```sh
    python -m benchmarks.fdsi calibrate --workers 8
    python -m benchmarks.fdsi search
    python -m benchmarks.fdsi apply --workers 8
    python -m benchmarks.fdsi collect
    ```

The times are for a 24-core desktop (Intel i9-14900KF). Each `apply` worker can need up to 4.7 GB
of memory, so lower `--workers` if yours is short.

You can stop at any time: run the same command again and it carries on where it stopped.

## 3. Check

`collect` writes your scores over the published ones in `benchmarks/fdsi/results/{{ fdsi.version }}/`, so git
shows any difference:

```sh
git diff --ignore-cr-at-eol benchmarks/fdsi/results/{{ fdsi.version }}/units.csv
```

No output means that your scores are identical. With the environment above they should be; with
other library versions, expect small differences.

Other files in that folder change even so: `run.yaml` records your machine and the date, and
`trials.csv` the trials of your searches. If you used the published settings, `trials.csv` is left
empty, so restore it before opening the notebooks:

```sh
git restore benchmarks/fdsi/results/{{ fdsi.version }}/trials.csv
```

To plot your scores, run
[`4_results.ipynb`](https://github.com/imendezguerra/adapt_decomp/blob/main/benchmarks/fdsi/4_results.ipynb).
To go back to the published results:

```sh
git restore benchmarks/fdsi/results/{{ fdsi.version }}
```

## Advanced

### Try it quickly first

`--quick` runs a small version in about 20 minutes: 4 recordings and 4 trials per search. It
needs every step, `search` included, and writes to `{{ fdsi.version }}-quick`, apart from the published
results. Its scores mean nothing: it only checks that everything runs.

```sh
python -m benchmarks.fdsi calibrate --quick
python -m benchmarks.fdsi search --quick
python -m benchmarks.fdsi apply --quick
python -m benchmarks.fdsi collect --quick
```

### What each step does

| Step | Runs | Once per |
|---|---|---|
| [`calibrate`](1_calibrate.ipynb) | `Decomposition.from_config(...).decompose()` on the first 5 s, then `select_supervised(roa_th=0.9)` | Recording |
| [`search`](2_search.ipynb) | `optimize_adapt_decomp` on three recordings, after their calibration window | Search |
| [`apply`](3_apply.ipynb) | `AdaptDecomp.from_calibration(...).process_data()`, adapting after the calibration window, then the scores | Configuration and recording |
| `collect` | Gathers every score into `benchmarks/fdsi/results/<version>/` | Benchmark |

`apply` uses the settings your searches chose or, without any, the published ones in
`results/<version>/configs/`. The steps are functions of
[`pipeline.py`](https://github.com/imendezguerra/adapt_decomp/blob/main/benchmarks/fdsi/pipeline.py),
also called by the `RUN` cells of the notebooks.

| Option | Does |
|---|---|
| `--workers N` | Runs N `calibrate` or `apply` tasks at once. `search` uses every core by itself |
| `--quick` | Runs the small version |
| `--config PATH` | Uses another config file |
| `--count` | Prints the step's number of tasks |
| `--index I --chunk K` | Runs only tasks I·K to (I+1)·K − 1, for array jobs. `--index` defaults to `$PBS_ARRAY_INDEX` |

### Run on a PBS cluster

```sh
bash benchmarks/fdsi/pbs/submit.sh --dry-run    # print the jobs without submitting them
bash benchmarks/fdsi/pbs/submit.sh              # every step, each waiting for the previous one
bash benchmarks/fdsi/pbs/submit.sh --from apply # resubmit from one step
```

Set the cores, memory and time of each step at the top of
[`submit.sh`](https://github.com/imendezguerra/adapt_decomp/blob/main/benchmarks/fdsi/pbs/submit.sh),
and add your cluster's module and conda lines to
[`stage.pbs`](https://github.com/imendezguerra/adapt_decomp/blob/main/benchmarks/fdsi/pbs/stage.pbs).
Logs go to `.job_outputs/`.

### Change the settings, or use your own data

[`config.yaml`](https://github.com/imendezguerra/adapt_decomp/blob/main/benchmarks/fdsi/config.yaml)
declares the whole experiment. Give every change a new `version`, so that its outputs never mix with
the old ones, and set `previous` to the version to compare it with. `calibration.method` switches
between CBSS and SCD. A config file can also name another as its `base` and list only what differs.

For your own recordings, copy `benchmarks/fdsi/`, replace the paths and loaders of `fdsi.py`, and
edit `config.yaml`.

### Outputs and results

Each step saves its outputs under `data/fdsi_benchmark/outputs/<version>/`, laid out as in
[Download the data](data.md#3-outputs-only). `collect` gathers these tables in
`benchmarks/fdsi/results/<version>/`:

| File | One row per | Holds |
|---|---|---|
| `units.csv` | Configuration, recording and unit | `gt_unit` (the simulated motor unit it tracks), RoA over the calibration (`roa_calib`), the whole recording, after calibration and per phase of the triangular movements, SIL, spike counts |
| `calibration_units.csv` | Calibrated unit | `gt_unit`, `roa_calib`, `sil_calib`, `cov_isi_calib` |
| `trials.csv` | Search trial | The search, its parameters, losses and RoA, and whether it was `chosen` |
| `configs/` | | The calibration's settings, and those each search chose |
| `run.yaml` | | Package version, commit, date, machine, library versions and the whole config |

### Reproducibility

`calibrate` and `apply` run each task on one thread, so the number of cores changes the speed but
not the results. In `search`, the settings tried depend on the random seed and `n_jobs`, not on the
number of cores. With the pinned environment, CPU results are identical bit for bit. Other BLAS
libraries (MKL or OpenBLAS) change the last digits, which can occasionally reorder close trials.

### Previous version

v1.0.0's scores are in `benchmarks/fdsi/results/v1.0.0/`, its outputs at
[10.5281/zenodo.22882323](https://doi.org/10.5281/zenodo.22882323) and its notebooks at the
`v1.0.0` tag. It adapted each recording from its first sample, tuned only the two learning rates
(with `centroid_momentum` fixed at 0.95) and ran 50 trials per search. With the same calibrations
and settings, both versions give the same spike trains on the three tuning recordings, so their
scores differ because of the calibrations and settings.
