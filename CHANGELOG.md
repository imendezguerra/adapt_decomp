# Changelog

All notable changes to `adapt_decomp` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Pre-commit hooks (whitespace/YAML/TOML checks, ruff lint + format, dependency-spec sync
  check, fast tests on push) and GitHub Actions CI: tests on Python 3.10–3.12 across
  Linux/macOS/Windows, a minimum-dependency-versions job, and the pinned environment on all
  three OSes.
- Cross-platform reproducibility test (`tests/reproducibility/`): the tutorial's adaptation is
  checked against a stored reference on every OS.
- `Makefile` with common tasks.
- `AdaptConfig.source_fifo_from_calib`: seed the source FIFO with the calibration's tail, for
  EMG that starts where calibration ends (e.g. `process_data(emg[b:])` after a calibration
  window `[a, b)`). `AdaptState.seed_source_fifo()` seeds it from given sources.
- Pooled data configs (`load_pooled_calib_memory`, `load_pooled_calib_disk`) take optional `start`
  and `stop` per dataset: the samples every trial adapts and scores, EMG and ground truth alike,
  e.g. from the end of the calibration window. Ground truth is still matched to the calibration
  on the full recording first. `PooledDatasetDisk` gains the same two fields.
- `AdaptConfig.sv_loss_reduction` (`"mean"` | `"sum"`): how `sv_loss_total` reduces across
  units per batch.
- `optimize_adapt_decomp`: one search entry point for in-memory or on-disk pools and one or
  several objectives, returning an `OptimisationResult`. New options:
  - `unit_selection` (`None` by default, every unit; `"unsupervised"`, CoV-ISI ≤ 0.3 via
    `unit_selection_kwargs`, recommended for recordings without ground truth; or
    `"supervised"`): which calibration units a search adapts and scores;
  - `selection` (`"min_sv_loss"`, `"knee"`, `"max_roa_mean"`, or a callable): which Pareto
    front member builds the best config;
  - `n_cores` (default: all physical cores available, SLURM- and PBS-aware): spread runs over worker
    processes first, leftover cores as torch threads per run (`plan_resources`); sets only
    the speed;
  - `n_jobs` now means trials suggested together (a synchronous batch), so the suggested
    parameters depend on `random_seed` and `n_jobs`, not on the machine; the default
    sampler's random start-up trials always run as one batch;
  - a memory check before any worker starts: predicted from each dataset's shape, raising
    over the machine's or job's limit and warning over the memory currently free, with
    guidance on what to change. Results are not bit-identical to one-thread runs;
  - `initial_params`: parameter sets run first, in order (e.g. a preset's or a previous
    search's values), taking the first of the sampler's random start-up trials;
  - `param_space` ranges take an optional step, `("float"|"int", low, high, step)`, to search
    a grid of values.
- `CBSSResult.unsupervised_mask()`: the quality-threshold mask behind `select_unsupervised()`.
- `adapt-decomp`, a command installed with the package (`adapt_decomp.cli`), replacing
  `scripts/run.py`. Each subcommand wraps the function it is named after, with options named
  after its arguments: `decompose`, `process_data`, `calibrate_and_process` and
  `optimize_adapt_decomp` (search settings from `--search_config`: `param_space`,
  `objectives`, a Pareto search with several, `selection`, `unit_selection`, `sampler`,
  `n_jobs`, `n_cores`, `initial_params`), plus `wandb_sweep` and `data`.
- The `wandb` extra (`pip install "adapt-decomp[wandb]"`), for the command's wandb logging
  (`--wandb_project`, `wandb_sweep`).
- `adapt_decomp.utils.system`: `available_cores()`/`available_memory()` (moved from
  `adaptation/optimize/resources.py`, still re-exported from `adaptation.optimize`), now also
  honouring PBS (`NCPUS`, `PBS_NUM_PPN`) and cgroup v1 memory limits.
- `benchmarks/fdsi/`: the FDSI benchmark as four notebooks (`1_calibrate`, `2_search`,
  `3_apply`, `4_results`), each showing a stage on one recording with the library's own calls
  and then running it on every recording through `pipeline.py`, the code the command line
  (`python -m benchmarks.fdsi STAGE`, with `--workers`, `--index`/`--chunk` and `--quick`) and
  the PBS Pro array-job scripts share. One `config.yaml` declares the experiment, with a
  `quick` section for a 20-minute check; a task is skipped when its output exists. Its
  `calibration.method` picks CBSS or SCD (shared fields in `calib_config`, each method's own in
  `method_config`), and calibrations are saved as `<stub>_<method>.h5`; `config_scd.yaml`
  names `config.yaml` as its `base` and runs SCD as its own version (`v2.0.0-scd`), a control
  with CBSS's SIL threshold and search budget (`acceptance_silhouette`, `max_iterations`),
  compared with CBSS in `5_scd_v_cbss_calib.ipynb`; `pbs/submit.sh --config` submits any
  config. Each search
  is seeded with the `neuromotion` preset's values, runs its trials one at a time and uses every
  core available (`n_cores`). Applied results are saved as their spikes, sources and
  ground-truth match (`.npz`), enough to recompute every score. `collect` writes each version's
  results to `benchmarks/fdsi/results/<version>/`, in git: per-unit scores (`units.csv`, with
  `gt_unit`, the simulated motor unit each unit tracks, so versions with different calibrations
  pair unit by unit), the calibrations' units, every search trial, the tuned configs and
  `run.yaml` (version, commit, config). `results/v1.0.0/` holds v1.0.0's per-unit scores and
  applied configs, which `4_results.ipynb` compares with this version's; `dataset.ipynb` is a
  tour of the raw data.
- `fdsi_benchmark-outputs-v1.1.0` data archive: the v1.1.0 benchmark's spikes, sources and
  searches.
- `adapt_decomp.adaptation.optimize.front_mask()`: the Pareto front of a finished search's
  trials table.
- `plot_search_landscape`, `plot_search_front` and `plot_search_parameters`
  (`adapt_decomp.utils.plots`): static plots of a search, drawn from its trials table
  (`study.trials_dataframe()`) rather than a pickled study; `plot_search_front` stars the
  highest-RoA trial and draws without RoA when the trials have none; `plot_metric_heatmap`
  takes `cmap` and `center`.
- A documentation site (MkDocs Material, `mkdocs.yml`), deployed to GitHub Pages on each
  release: installation, a quickstart, the API concepts (calibration, adaptation and
  hyperparameter optimisation with their key parameters), a user guide of recipes
  (`docs/snippets/`), an example on the paper's simulated contraction (the former tutorial),
  the FDSI benchmark and an API reference generated from the docstrings.
  Build it with the new `docs` extra (`make docs`, `make docs-build`).
- `AdaptConfig.from_preset(name)`: the configs shipped with the package (`PRESETS`:
  `"muniverse"`, `"neuromotion"`, `"wrist"`, `"forearm"`, `"fixed"`), so a pip install has them
  too.
- `adapt-decomp data list` and `adapt-decomp data get <archive>` (also installed as
  `adapt-decomp-data`), and `adapt_decomp.utils.download_data()`: download and unpack the
  Zenodo datasets.
- `fdsi_example-data`: one FDSI recording (70 MB) for the quickstart and how-to guides, so they
  no longer need the 10 GB benchmark archive. Not published on Zenodo yet.
- `scripts/pack_data.py`: builds the data archives for upload to Zenodo.
- `load_example()` also returns `gt_spikes`, the spike trains of every simulated motor unit.
- `configs/data_configs/fdsi_example.yaml`: a pool of the example recording, for
  `adapt-decomp optimize_adapt_decomp`.
- The tutorial, now the paper example of the docs' Examples section, calibrates the same
  recording with CBSS too, compares both calibrations with and without adaptation (section 8),
  and tunes the hyperparameters for the CBSS calibration (section 9).
- PyPI releases (`.github/workflows/publish.yml`, Trusted Publishing, with a TestPyPI rehearsal),
  checking the tag against `__version__`, `CITATION.cff` and this changelog. CI builds and
  smoke-tests the wheel on every push.
- `CONTRIBUTING.md` (development setup, tests, docs, dependencies, reproducibility across OSes,
  the automated checks) and `.github/RELEASING.md` (versions, data archives, benchmark results,
  the release checklist).
- Results carry the configs that produced them: `CBSSResult.config` (set by `CBSS.decompose()`
  and `apply()`), and `AdaptationResult.config` and `.cbss_config`. `load_adapt()` loads an
  `AdaptationResult` with both, as `load_calib()` does a calibration with its config.
- `CBSSConfig.from_dict()` and `AdaptConfig.from_dict()`, the counterparts of `to_dict()`.
- `spikes.SpikeAgreement`: per pair of units, the common (`tp`), missed (`fn`) and extra
  (`fp`) spikes and the lag, with `roa`, `f1`, `precision` and `sensitivity`, and
  `score("match")` (common spikes over the larger spike count, MUniverse's duplicate score).
- Spike-train comparison in three functions, all on binary `(samples, units)` arrays with a
  keyword-only `fs`: `spikes.compare_paired_spikes()` (unit `i` against unit `i`),
  `spikes.compare_spikes()` (one-to-one Hungarian pairing; `min_score` drops poor pairs) and
  `spikes.find_duplicates()` (indices of the units kept after greedy duplicate removal).
- `CBSSConfig.duplicate_metric` (`"roa"`, `"f1"` or `"match"`), `duplicate_keep_by`
  (`"cov_isi"` or `"sil"`), `duplicate_tol_spike_ms` (0.5) and `duplicate_tol_train_ms` (40):
  the duplicate criterion and which unit of a group is kept.
- SCD calibration (`SCD`, `SCDConfig`), with the new `scd` extra
  (`pip install "adapt_decomp[scd]"`): the search of the
  [swarm-contrastive-decomposition](https://github.com/AgneGris/swarm-contrastive-decomposition)
  package runs on the shared preprocessing and whitening. Each unit's separation vector is the
  whitened EMG averaged at its SCD spikes, orthonormalised, and its sources are reconstructed
  on the unpeeled whitened EMG, as the adaptation uses them; SCD's own output is kept in the
  new `DecompositionResult` fields `sep_vectors_native`, `sources_native`,
  `spikes_dict_native` and `native_roa` (`select_unsupervised(native_roa_th=...)` filters on
  it). `scd_preset` and `scd_kwargs` set its search options.
- `DecompositionResult.contrast_exp`: each unit's contrast exponent e (G ∝ |u|^e), optimised
  per unit by SCD. CBSS stores its fixed one on the same scale (3 for `"square"`, 4 for
  `"cube"`, `contrast_exp` for `"smooth_abs"`; `cbss.ica.contrast_exponent()`), and None for
  `"logcosh"`.
- `Decomposition`, the calibration base class: shared preprocessing, extension, PCA,
  whitening, duplicate removal, properties, selection and `apply()` around each method's unit
  search. `DecompositionConfig` holds the shared fields; its YAML records the `method`, and
  `DecompositionConfig.from_dict()`/`from_yaml()` and `Decomposition.from_config()` build the
  method it names. `AdaptDecomp.calibrate_and_process` and the command line accept either
  method's config.
- `adaptation.ops.orthonormalize_rows_symmetric` (also `orthonormalize_rows(method="symmetric")`):
  order-independent row orthonormalisation.
- Deterministic seeded calibrations on CUDA: a seeded `decompose()`/`apply()` on a CUDA device
  uses PyTorch's deterministic kernels (restoring the previous settings afterwards), and
  `import adapt_decomp` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` unless it is already set, so the
  run repeats on the same GPU and software. CPU runs are unchanged. Helpers:
  `utils.system.deterministic_algorithms()` and `set_cublas_workspace()`.

### Changed

- CBSS whitening computes the covariance and its eigendecomposition in float64 on the CPU, and
  still returns float32. The extended EMG's covariance has a condition number of about 1e9,
  beyond float32's precision. On the FDSI calibrations, units found and matched are unchanged
  with `regularization="auto"`, but far fewer change with the order of floating-point sums
  (agreement with a channel-permuted run 81% → 98%); `regularization=None` works now (5.9
  instead of 3.6 matched units). CBSS results change on purpose: 82% of units are the same.
  `whiten()` takes `compute_dtype`. See `notebooks/cbss_precision/cbss_precision.ipynb`.
- `CBSSResult.save()` and `AdaptationResult.save()` write HDF5, with the configs embedded as
  YAML, instead of pickling the object; `load()` restores fields by name, so files survive
  changes to the classes. The CLI writes `calibration.h5` and `adapted.h5`, and the search's
  per-trial results `<dataset>.h5`. `AdaptationResult.save()` leaves out `diagnostics`.
- `AdaptDecomp.from_calibration()` takes `cbss_config` from `calibration.config`, so it is
  optional, as are `process_data --calibration_config` and a pool's `path_calib_config`. An
  explicit config is only a fallback for results without one: when both are set, the embedded
  config wins, with a warning if they differ.
- `CBSSConfig.to_dict()`, and so `to_yaml()`, leave out `selection_kwargs["gt_spikes"]`: ground
  truth is data, not config.

- The `muniverse` preset takes the best config of the FDSI benchmark v1.1.0 `sv_mean` search
  (minimum `sv_loss`, mean reduction): `wh_learning_rate` 3.3e-2 (was 4.7e-4),
  `sv_learning_rate` 4.9e-3 (was 1.0e-3), `centroid_momentum` 0.6 (was 0.95).
- `environment.yaml` (exact, cross-platform pins) replaces the Windows-only
  `environment.lock.yaml`.
- `pyproject.toml` dependencies now have lower bounds; `pytest` and `ipykernel` moved to the
  `dev` extra. Minimum Python is 3.10 (the code already required it) and minimum torch is 2.7
  (earlier versions lack `slogdet` on Apple's MPS backend).
- Codebase formatted and linted with ruff.
- `calibrate_and_process` adapts from the end of the calibration window `[a, b)` by default
  (`adapt_from="calib_end"`), with the source FIFO seeded from its tail, and returns CBSS's
  output over `[0, b)`: the calibration's own when the window starts at the first sample, else
  `CBSS.apply()` over `emg[:b]`. Per-batch arrays and loss totals cover the adapted samples only.
  `adapt_from="emg_start"` keeps the 1.0.0 behaviour.
- `sv_loss_total` is the per-unit mean by default (`sv_loss_reduction="mean"`), so pooled
  searches no longer favour recordings with more units. Not comparable with 1.0.0 values;
  set `"sum"` to reproduce them.
- The default Optuna sampler is a multivariate `TPESampler` (with `constant_liar` when
  `n_jobs > 1`), and `DEFAULT_PARAM_SPACE` includes `centroid_momentum` (0.1 to 0.9 in steps
  of 0.1).
- Search results are staged through `<best_result_path>_temp`, and `study.pkl` is
  snapshotted after every trial in single-objective searches too.
- `adaptation/optimize.py` is now the subpackage `adaptation/optimize/`, one file per purpose
  (`search`, `scoring`, `units`, `resources`, `workers`, `pareto`, `persistence`,
  `deprecated`). Public imports from `adapt_decomp.adaptation.optimize` are unchanged.
  Internal helpers moved, and those shared between files dropped their leading underscore
  (e.g. `_score_dataset` is now `optimize.scoring.score_dataset`). The Pareto-front rules are
  public as `SELECTION_RULES`. Log records name the submodule; a loguru filter on
  `adapt_decomp.adaptation.optimize` still matches them.
- `ci/check_deps_sync.py` checks every pyproject extra (`dev`, `docs`) against
  `environment.yaml`, including its `pip:` entries, instead of a fixed list of names.
- The version is read from `adapt_decomp.__version__` (single source); `pyproject.toml` gains
  the PyPI metadata (licence, keywords, classifiers, project URLs). `environment.yaml` installs
  the package with its `dev` and `docs` extras.
- `CBSSConfig`, `AdaptConfig` and `CBSSResult` document every field in their docstring
  (`Attributes:`), shown in the API reference, instead of in inline comments.
- `CITATION.cff` cites the software's Zenodo DOI, with the paper as the preferred citation.
- The README is shorter and links to the documentation, which includes its overview,
  installation and citation sections.

- wandb is no longer a dependency: install the `wandb` extra to log to it.

- **Breaking:** `rate_of_agreement_paired()` and `rate_of_agreement()` are now
  `compare_paired_spikes()` and `compare_spikes()` and return a `SpikeAgreement` instead of
  `(roa, pair_idx, pair_lag)`: use `.roa`, `.pairs` and `.lag`. `fs` is a required keyword
  (it defaulted to 2048) and `tol_train_ms` is `max_lag_ms`. `rate_of_agreement(None, spikes)`
  (agreement within one set) is removed: use `find_duplicates()`.
- **Breaking:** `spikes_dict_to_binary()` moved to `spikes.metrics`; importing it from
  `adapt_decomp.spikes` still works.
- `compare_spikes()` (was `rate_of_agreement()`) pairs the two sets with the Hungarian algorithm on RoA (or `metric`),
  as MUniverse's evaluation does, instead of greedily on the raw cross-correlation, where a
  unit firing more could take another's partner. It returns min(n_ref, n_test) pairs.
  `load_example()` and `CBSSResult.select_supervised()` use it.
- Spike trains are aligned from the differences of nearby spike pairs instead of the
  cross-correlation of the full trains, with a symmetric kernel: about 15x faster, and the
  lag is no longer off by one sample when spikes jitter (the RoA of such units rises).
- Duplicate removal is greedy: the best unit (`duplicate_keep_by`) is kept and every unit
  agreeing with it at or above `roa_th` (was: above) dropped, then the next best, so any number
  of copies of one motor unit reduce to one (as in MUniverse). It used to remove one copy per
  pair. CBSS results change on purpose.
- `CBSSResult` is renamed `DecompositionResult` (`CBSSResult` stays an alias, and files saved
  as `CBSSResult` load); `whiten` and `pca_reduction` moved from `cbss` to `preprocessing`
  (the old modules re-export them). CBSS results are unchanged.
- **Breaking:** the online model `adaptation.Decomposition` is renamed `AdaptState`, and
  `AdaptDecomp.decomp` is `AdaptDecomp.state`; `Decomposition` now names the calibration base
  class. `adapt_decomp.adaptation.Decomposition` and `AdaptDecomp.decomp` still resolve, with a
  `FutureWarning`; importing `Decomposition` from `adaptation.data_structures` fails.
- `cbss_config` is renamed `calib_config`: in `AdaptDecomp.from_calibration`,
  `calibrate_and_process`, `AdaptationResult` (saved under the new name; older files load),
  the command line (`--calib_config`) and, without an alias, the `PooledDatasetMemory` field.
  `SharedCalibFields.from_config` replaces `from_cbss_config`.
- `load_pooled_cbss_memory` and `load_pooled_cbss_disk` are renamed `load_pooled_calib_memory`
  and `load_pooled_calib_disk`, including as a pool YAML's `loader:`. They load CBSS and SCD
  calibrations alike, so a pool can mix both.
- `unsupervised_mask(native_roa_th=...)` keeps every unit of a result without `native_roa`
  (e.g. CBSS) instead of raising, so a mixed pool can filter its SCD units.
- CI's full test run installs the `scd` extra.

### Deprecated

- `spikes.rate_of_agreement_paired()` and `spikes.rate_of_agreement()`: thin wrappers over
  `compare_paired_spikes()` and `compare_spikes()` keeping their 1.0.0 signatures (with the
  new return type); they emit a `FutureWarning`.
- `optimize_adapt_decomp_pooled_memory`, `optimize_adapt_decomp_pooled_disk` and their
  `_pareto` variants: thin wrappers over `optimize_adapt_decomp` (with `unit_selection=None`)
  keeping their 1.0.0 signatures and return shapes; they emit a `FutureWarning`.
- Reading pickled `CBSSResult`s and `AdaptationResult`s: `load()` still reads them, with a
  `DeprecationWarning`. Re-save one with `CBSSResult.load(path).save(new_path)`.
- The `cbss_config` keyword (`from_calibration`, `calibrate_and_process`), the
  `--cbss_config` option, `AdaptationResult.cbss_config`, `AdaptDecomp.decomp`,
  `adaptation.Decomposition` and `SharedCalibFields.from_cbss_config`: aliases of their new
  names; the Python ones emit a `FutureWarning`.
- `load_pooled_cbss_memory` and `load_pooled_cbss_disk` (functions and `loader:` values):
  aliases of `load_pooled_calib_*`, with a `FutureWarning`.

### Removed

- `spikes.pair_ground_truth()`: use `compare_spikes()` and index the ground truth with
  `.pairs[:, 0]`.
- `spikes.remove_duplicates()`: use `find_duplicates()`, which returns the kept units' indices.
- `configs/adapt_configs/default_{muniverse,neuromotion,wrist,forearm,fixed}.yaml`: moved into
  the package (`src/adapt_decomp/adaptation/presets/`); load them with
  `AdaptConfig.from_preset(name)`, or by path from there.
- `scripts/download_data.py`: replaced by the `adapt-decomp data` command, with the same `list`
  and `get` subcommands.
- `scripts/run.py` and its example scripts (`run_example.sh`, `sweep_optuna_example.sh`,
  `sweep_wandb_example.sh`): replaced by the `adapt-decomp` command (`run` by `process_data`,
  `run_optuna` by `optimize_adapt_decomp`, `run_wandb` by `wandb_sweep`).
- `adaptation.config.load_config` and `load_yaml`, used only by `scripts/run.py`: load configs
  with `AdaptConfig.from_yaml` or `AdaptConfig.from_preset`.
- `notebooks/fdsi_benchmark/` (the 1.0.0 benchmark notebooks and `fdsi_common.py`) and their
  configs (`configs/data_configs/fdsi_benchmark_grid.yaml`, `fdsi_pool_{memory,disk}_example.yaml`,
  `configs/adapt_configs/optim_muniverse_fdsi_*.yaml`): replaced by `benchmarks/fdsi/`; they
  stay at the `v1.0.0` tag.
- The `fdsi_benchmark-outputs` archive from `adapt-decomp-data`: v1.0.0's outputs stay at their
  DOI (10.5281/zenodo.22882323), and their per-unit scores in `benchmarks/fdsi/results/v1.0.0/`.

### Fixed

- The separation-vector convergence check compared each update with itself, so
  `sv_epochs > 1` always stopped after the first epoch.
- `load_example`'s legacy MATLAB calibrations stored `cov_isi` in percent; it is now a fraction,
  like CBSS's, so `cov_th` filters apply to them correctly.
- `adapt_decomp.__all__` listed six functions as objects rather than names, so
  `from adapt_decomp import *` raised `TypeError`.
- `CBSSConfig.dtype` other than float32 found no units: peak detection compared the sources
  with a float32-rounded copy of their window maxima. Peaks are now pooled in the sources' own
  precision, and `CBSSConfig` raises for any dtype but float32, which is the only one supported.
- Duplicate removal used `spike_min_dist_ms` (10 ms) as its spike tolerance, which made
  independent units firing above about 25 Hz duplicates; it now uses `duplicate_tol_spike_ms`.
- `rate_of_agreement()` ignored `tol_train_ms` between two sets, so it could align trains
  any distance apart.
- `rate_of_agreement_paired()` raised on a unit without spikes in both sets, on recordings
  shorter than `tol_train_ms`, and on a spike tolerance below half a sample.
- `load_example()` paired ground truth by index when the calibration had no spikes; its
  `gt_full_bin` and `roa_calib` are now `None`.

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
