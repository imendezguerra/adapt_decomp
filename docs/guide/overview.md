# Overview

adapt_decomp decomposes a recording in two stages:

1. **[Calibration](calibration.md)** runs once, offline, on a short window of the recording
   (typically a few seconds of steady contraction). It finds the motor units, and the model that
   separates them: a whitening matrix, one separation vector per unit and the thresholds that
   detect its spikes. Convolutive blind source separation (CBSS) is the default method;
   Swarm-Contrastive Decomposition ([SCD](calibration.md#scd)) is also integrated.
2. **[Adaptation](adaptation.md)** runs that model over the rest of the recording in batches
   (100 ms by default), as it would in real time. In every batch it also updates the model, so
   the units are still tracked when the EMG changes with the contraction: joint angle, force,
   electrode shift.

How fast the model changes is set by a few hyperparameters, the learning rates and a momentum.
**[Hyperparameter optimisation](optimisation.md)** chooses them for a dataset.

```mermaid
%%{init: {"flowchart": {"curve": "stepAfter"}}}%%
flowchart TB
    EMG[("EMG\n(samples, channels)")]
    CR["DecompositionResult\n(units + model)"]
    AD["AdaptDecomp\n(model + its state)"]
    AR["AdaptationResult\n(spikes, sources, losses)"]
    OR["OptimisationResult\n(best AdaptConfig)"]

    EMG -->|"CBSS(cbss_config).decompose(window)\nor SCD(scd_config).decompose(window)"| CR
    CR -->|"AdaptDecomp.from_calibration(...)"| AD
    EMG --> AD
    AD -->|"process_data(emg)"| AR
    CR -->|"a pool of calibrations"| OPT["optimize_adapt_decomp(...)"]
    OPT --> OR
    OR -->|"best_config"| AD
```

## The objects

| Object | Made by | Holds |
|---|---|---|
| `CBSSConfig`, `SCDConfig` | you | The calibration settings; the type picks the method |
| `DecompositionResult` | `CBSS.decompose()`, `SCD.decompose()` | The units (sources, spikes, quality metrics) and the model |
| `AdaptConfig` | you, a preset (`AdaptConfig.from_preset`) or a search | The adaptation settings |
| `AdaptDecomp` | `AdaptDecomp.from_calibration()` | The model, and its state as it adapts |
| `AdaptationResult` | `process_data()`, `AdaptDecomp.calibrate_and_process()` | Spikes and sources over the recording, losses, timings |
| `OptimisationResult` | `optimize_adapt_decomp()` | The best `AdaptConfig` and the Optuna study |

Configs are saved and loaded with `to_yaml()`/`from_yaml()`, results with `save()`/`load()`.
Results also read like dicts: `result["spikes"]` is `result.spikes`.

## What a saved result records

A saved result holds its data, the configs that produced it and a record of the run, in one `.h5`
file:

```python
result = AdaptationResult.load("adapted.h5")
result.config        # the AdaptConfig
result.calib_config  # the DecompositionConfig used for calibration
result.run           # how it was produced
```

| `result.run[...]` | Holds |
|---|---|
| `kind`, `started`, `runtime_s` | What ran (`calibration`, `application` for `apply()`, or `adaptation`), when (UTC) and for how long |
| `command` | The `adapt-decomp` command as typed, paths included; None from Python |
| `input` | Shape of the EMG processed, and its file name from the command line |
| `code` | Package version, git commit (`-dirty` with uncommitted changes) and container image |
| `system` | Operating system, CPU, GPU, RAM and the device used; in a container, what the container sees |
| `packages` | Versions of Python and the installed dependencies of `pyproject.toml`, without the `dev` and `docs` extras |

The record is made when the run ends, not when the result is saved, so it stays the same if you
load and save the result elsewhere. Anything that can't be read is None, and so is `run` in files
saved by earlier versions.

## Building the adaptation

| Use | When |
|---|---|
| `AdaptDecomp.from_calibration(calibration, adapt_config=adapt_config)` | You have a `DecompositionResult`, just computed or loaded. The usual path. |
| `AdaptDecomp.calibrate_and_process(emg, timestamps, calib_indices, calib_config, adapt_config)` | One call that calibrates on a window, then adapts from its end; the output covers the whole recording. Returns `(AdaptationResult, DecompositionResult)`. |
| `AdaptDecomp(whitening=..., sep_vectors=..., ...)` | Your calibration comes from another tool. |

## Processing modes

| Mode | How | Use it to |
|---|---|---|
| Offline (default) | `process_data(emg)` preprocesses the whole recording first, then adapts batch by batch | analyse recordings |
| Online simulation | `process_data(emg, processing_mode="online")` filters, centres and extends each raw batch as it arrives | check the real-time path on a recording |
| Live | `process_batch(chunk)`, in a loop you own | process a live feed |

The online modes centre each batch with a running mean instead of the whole recording's, so
their output is close to, but not the same as, the offline mode's.
