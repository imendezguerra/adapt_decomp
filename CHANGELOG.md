# Changelog

All notable changes to `adapt_decomp` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.0.0] - 2026-12-24

The main changes since 1.0.0 are a second calibration method (SCD), a single hyperparameter
search, an installable package with its own command line, and a documentation site. Calibrations
and tuned settings change on purpose, so results differ from 1.0.0: see
[Results that change](#results-that-change) and [Upgrading from 1.0.0](#upgrading-from-100).

On the [FDSI benchmark](https://imendezguerra.github.io/adapt_decomp/benchmarks/fdsi/4_results/)
(100 recordings), the `benchmarks` settings track units with a rate of agreement (RoA) of
83.98 ± 27.16 (97.67) %, against 79.62 ± 27.36 (95.37) % for the best 1.0.0 settings tuned without
ground truth: mean ± standard deviation (median) over the 754 units both versions found.

### Added

- **SCD calibration** (`SCD`, `SCDConfig`, the `scd` extra):
  [Swarm-Contrastive Decomposition](https://github.com/AgneGris/swarm-contrastive-decomposition)
  as an alternative to CBSS. Both share the same preprocessing, unit selection and result type,
  so the adaptation takes either.
- **One search function**, `optimize_adapt_decomp`, for one or several objectives and for pools
  in memory or on disk. It can select which units to score (`unit_selection`), choose the Pareto
  front member (`selection`), start from known settings (`initial_params`), spread over cores
  (`n_cores`) and check memory before it starts.
- **Adapting from any sample**: `adapt_start` and `adapt_end` in `process_data`,
  `calibrate_and_process`, their commands and each recording of a search pool. The calibration is
  applied as it is up to `adapt_start`, and the adaptation continues from those samples.
- **Presets**: `AdaptConfig.from_preset("benchmarks")`, also `"neuromotion"`, `"wrist"`,
  `"forearm"` and `"fixed"`, now installed with the package.
- **Command line**: `adapt-decomp`, with `decompose`, `process_data`, `calibrate_and_process`,
  `optimize_adapt_decomp`, `wandb_sweep` and `data`, which downloads the datasets. The
  environment variable `ADAPT_DECOMP_DEVICE`, when set, overrides the configs' `device`.
- **Container image**: `ghcr.io/imendezguerra/adapt-decomp`, CPU-only, for amd64 and arm64, with
  the same wheel as PyPI and pinned dependencies.
- **Spike-train comparison**: `compare_paired_spikes`, `compare_spikes` and `find_duplicates`.
  The first two return RoA, F1, precision and sensitivity for each pair of units.
- **Configs and run records saved with results**: calibrations and adaptations carry the configs
  that produced them and, in `result.run`, the code version and commit, machine, package versions,
  input and runtime. A search with `best_result_path` writes its settings to `search_run.yaml`.
- **Smaller result files**: results are saved with lossless compression.
- **Plots** of a search: `plot_search_landscape`, `plot_search_front` and
  `plot_search_parameters`.
- **Repeatable GPU calibration**: a seeded calibration repeats on the same CUDA GPU and software.
- **FDSI benchmark** (`benchmarks/fdsi/`): notebooks, a command line and PBS jobs running the
  same code, with the results of each version in the repository.
- **[Documentation site](https://imendezguerra.github.io/adapt_decomp/)**, PyPI releases, and
  tests on Linux, macOS and Windows.

### Results that change

- **CBSS finds different units.** It searches longer by default (`search_iter` and `ica_iter` are
  300, were 100), whitens in double precision, and removes duplicates differently: spikes must
  coincide within 0.5 ms (was 10 ms), and only the best unit of each group is kept.
- **`calibrate_and_process` adapts from the end of the calibration window**, and returns the
  calibration's output up to there. `adapt_start=0` adapts the whole
  recording, as 1.0.0 did.
- **The first adapted batches detect spikes with the sources that come before them**, from the
  calibration or from the samples before `adapt_start`. In 1.0.0 they started with none.
- **The presets are retuned.** `centroid_momentum` is 0.8 in `neuromotion`, `wrist` and `forearm`
  (was 0.95). `benchmarks` (`default_muniverse.yaml` in 1.0.0) takes the benchmark's new
  tuning: `wh_learning_rate` 3.6e-2 (was 4.7e-4), `sv_learning_rate` 5.3e-3 (was 1.0e-3),
  `centroid_momentum` 0.7 (was 0.95) and `wh_sv_coupling` off (was on).
- **`sv_loss_total` is averaged over units**, not summed, so each recording of a pool weighs the
  same. `sv_loss_reduction="sum"` restores the 1.0.0 values.
- **Searches suggest different trials**: the default sampler is a multivariate TPE, and `n_jobs`
  is the number of trials suggested together. Use `n_cores` to set the speed.
- **RoA can change slightly**: spike trains are aligned more accurately, and units are matched to
  the ground truth by the best overall pairing instead of one at a time.

### Upgrading from 1.0.0

Python 3.10 and PyTorch 2.7 are now the minimum versions. Names marked * still work, with a
deprecation warning.

| 1.0.0 | Now |
|---|---|
| `CBSSResult` (still an alias) | `DecompositionResult` |
| `cbss_config=` * | `calib_config=`, optional when the calibration carries its config |
| `PooledDatasetMemory(cbss_config=...)` | `PooledDatasetMemory(calib_config=...)` |
| `load_pooled_cbss_memory`, `load_pooled_cbss_disk` * | `load_pooled_calib_memory`, `load_pooled_calib_disk` |
| `optimize_adapt_decomp_pooled_*` * | `optimize_adapt_decomp` |
| `adaptation.Decomposition`, `AdaptDecomp.decomp` * | `adaptation.AdaptState`, `AdaptDecomp.state` |
| `rate_of_agreement_paired`, `rate_of_agreement` * | `compare_paired_spikes`, `compare_spikes` |
| `pair_ground_truth`, `remove_duplicates` | `compare_spikes`, `find_duplicates` |
| `load_config`, `configs/adapt_configs/default_*.yaml` | `AdaptConfig.from_yaml`, `AdaptConfig.from_preset` |
| `scripts/run.py`: `run`, `run_optuna`, `run_wandb` | `adapt-decomp`: `process_data`, `optimize_adapt_decomp`, `wandb_sweep` |
| `scripts/download_data.py` | `adapt-decomp data` |
| `environment.lock.yaml` | `environment.yaml` |

- **The rate-of-agreement functions return a `SpikeAgreement`**, not a tuple, under their old
  names too: read `.roa`, `.pairs` and `.lag`. The new functions need `fs`.
- **Results are saved as HDF5**, not pickles. Old pickles still load, with a warning; save them
  again to convert them.
- **wandb is optional**: `pip install "adapt-decomp[wandb]"`.
- **The 1.0.0 benchmark notebooks** are at the `v1.0.0` tag, and their scores in
  `benchmarks/fdsi/results/v1.0.0/`.

### Fixed

- `sv_epochs` above 1 had no effect: the update always stopped after the first epoch.
- `rate_of_agreement` ignored its limit on the lag between two sets of spike trains, and
  `rate_of_agreement_paired` failed on units without spikes and on short recordings.
- `load_example` returned CoV-ISI in percent instead of as a fraction.
- `CBSSConfig` accepted a `dtype` other than float32, which found no units. It now raises an error.
- `from adapt_decomp import *` raised an error.

## [1.0.0] - 2026-09-22

Full architectural rewrite of the package around two self-contained
subsystems, plus an hyperparameter optimisation, a test suite,
and a streaming/online decomposition. This is a breaking release: import
paths, config formats, and the CLI have all changed (see Migration below).

### Added

- **`cbss/` subpackage** — one-off calibration (convolutive blind source
  separation), independent of `adaptation/`: `CBSS` pipeline, `CBSSConfig`,
  `CBSSResult` with unit subsetting/selection (`select_unsupervised`,
  `select_supervised`), fixed-point ICA, PCA/whitening helpers.
- **`adaptation/` subpackage** — per-batch online adaptation, rebuilt around
  a precalibrated `Decomposition` model + explicit running state:
  - `AdaptDecomp` with three construction paths: `__init__` (calibration
    from anything), `from_calibration(calibration, cbss_config, ...)` (from
    an existing `CBSSResult`), and `calibrate_and_process(emg, ...)` (runs
    `CBSS` and adaptation in one call, returning
    `(AdaptationResult, CBSSResult)`).
  - Two processing modes: `"offline"` (whole recording preprocessed
    upfront) and `"online"` (each raw batch filtered/centred/extended as it
    arrives), both driven batch-by-batch by `process_batch`, which can also
    be called directly for unbounded streaming use.
  - Covariance-estimation stability improvements: FIFO buffering, shrinkage,
    PCA prewhitening, Toeplitz-structured extension.
  - Included adaptive error-scaled learning rate for the whitening/separation
    updates (although fixed-scale learnining rates is still the recommended approach).
  - HDF5 save/load for decomposition outputs and per-batch parameters
    (`io.py`).
- **Hyperparameter optimisation (`adaptation/optimize.py`)** — Optuna-based
  search, pooled across one or more datasets:
  - `optimize_adapt_decomp_pooled_memory` / `optimize_adapt_decomp_pooled_disk`
    for single objective search (in-memory vs. on-disk `CBSSResult` pools).
  - `optimize_adapt_decomp_pooled_memory_pareto` /
    `optimize_adapt_decomp_pooled_disk_pareto` for Pareto multi-objective
    search, with a configurable selection rule over the resulting front (recommended approach with whitening and separation vector losses).
- **`scripts/run.py` CLI rewritten on `typer`**, with three subcommands:
  `run` (a single plain decomposition pass), `run_optuna` (Optuna search
  within one run), `run_wandb` (a wandb-managed sweep of plain runs, no
  nested Optuna). Example shell scripts added under `scripts/`.
- **Test suite** (`tests/`, mirroring the package layout) — previously
  untested; now includes unit tests for `adaptation/ops.py`,
  `data_structures.py`, `config.py`, `optimize.py` (including the Pareto
  path), `cbss/`, `preprocessing/`, `spikes/`, and `utils/loaders.py`, plus
  architecture/import boundary checks. Run with
  `pytest tests/test_backend.py -q`.
- **New configs**: `configs/sweep_configs/` (Optuna and wandb search
  settings), pooled/grid data configs for the FDSI benchmark
  (`configs/data_configs/fdsi_*`), and per dataset `adapt_configs/` defaults
  (fixed, forearm, muniverse, neuromotion, wrist).
- **New notebooks** under `notebooks/fdsi_benchmark/`: dataset overview,
  calibration, decomposition without adaptation, hyperparameter optimisation (Pareto,
  separation vector loss, rate of agreement), application, and a
  cross-method comparison notebook.
- **Documentation** under `docs/`: `architecture.md`, `calibration.md`,
  `adaptation.md`, `optimisation.md` — task-oriented guides linked from the
  README, replacing the old single package structure section.
- New dependencies: `pandas`, `scikit-learn`, `pyyaml`, `pytest`, `optuna`,
  `cmaes`, `loguru`, `plotly`, `tqdm`, `typer`.

### Changed

- **Package layout**: the flat top-level module set (`config.py`,
  `data_structures.py`, `io.py`, `loaders.py`, `plots.py`,
  `preprocessing.py`, `utils.py`) is replaced by `cbss/`, `adaptation/`,
  `preprocessing/`, `spikes/`, and `utils/` subpackages (see
  `docs/architecture.md`). Packaging switched from an explicit
  `packages = ["adapt_decomp"]` list to
  `[tool.setuptools.packages.find]` (auto-discovery).
- **Configs**: `configs/model_configs/` renamed to `configs/adapt_configs/`;
  data configs moved from `.yml` to `.yaml`.
- **Environment file**: `environment.yml` replaced by a pinned
  `environment.lock.yaml`.
- **CLI flag renamed**: `--model_config` is now `--adapt_config` (mirrors
  the `AdaptConfig`/`adapt_config` naming used throughout `adaptation/`).
- **Tutorial** moved from `tutorials/adaptive_emg_decomp_dyn_example.ipynb`
  to `notebooks/original_tutorial/adaptive_emg_decomp_dyn_example.ipynb`.
- Version bumped `0.1.0` → `1.0.0`.

### Removed

- Top-level `config.py`, `data_structures.py`, `io.py`, `loaders.py`,
  `plots.py`, `preprocessing.py`, `utils.py` (superseded by the subpackages
  above).
- `configs/model_configs/sweep_loss.yml` (superseded by
  `configs/sweep_configs/`).

### Migration from 0.1.0

- See `notebooks/original_tutorial/adaptive_emg_decomp_dyn_example.ipynb` for
  a worked example of porting old code to the new pipeline.
- Replace any `from adapt_decomp.config import ...` /
  `from adapt_decomp.loaders import ...` / etc. with the new subpackage
  paths (e.g. `from adapt_decomp.adaptation.config import ...`,
  `from adapt_decomp.utils import load_data`).
- Rename `--model_config` to `--adapt_config` in any CLI invocation, and
  update data configs from `.yml` to `.yaml`.
- Rebuild the conda environment from `environment.lock.yaml` (not
  `environment.yml`).
- A calibrated model is now a `CBSSResult`, built via `CBSS(...).decompose()`
  or loaded from disk, then passed into `AdaptDecomp.from_calibration(...)`
  — see `docs/calibration.md` and `docs/adaptation.md`.

## [0.1.0] - 2025

Initial release: single-module adaptive EMG decomposition (whitening +
source separation adapted online, spike detection) driven by a `wandb`-based
CLI (`scripts/run.py`), with fixed-format `data_configs`/`model_configs`
YAML files and a single walkthrough notebook
(`tutorials/adaptive_emg_decomp_dyn_example.ipynb`), as described in
[Mendez Guerra et al., JNE, 2024](https://dx.doi.org/10.1088/1741-2552/ad5ebf).
