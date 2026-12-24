# Adaptation

`AdaptDecomp` runs a [calibration](calibration.md) over a recording in batches, as it would in
real time. In each batch it:

1. whitens the batch with the current whitening matrix;
2. estimates each unit's source with its separation vector;
3. detects the unit's spikes in its source;
4. updates the model so it keeps matching the calibration.

It never searches for new units, and never drops any: it tracks every unit of the calibration
it was given, reliable or not. Select the units before adapting (see
[Keeping the reliable units](calibration.md#keeping-the-reliable-units)).

```python
from adapt_decomp import AdaptDecomp
from adapt_decomp.adaptation import AdaptConfig

adapt_config = AdaptConfig.from_preset("benchmarks")
adapter = AdaptDecomp.from_calibration(calibration=calibration, adapt_config=adapt_config)
result = adapter.process_data(emg, adapt_start=5 * 2048)  # after a 5 s calibration window
```

The calibration's own config (`calibration.config`) sets the fields the adaptation must share
with it. Pass `calib_config=` only for a calibration saved without one (a legacy pickle); when
both are set, `calibration.config` wins, with a warning if they differ.

## How it adapts

Three parts of the model adapt, each switched on or off by its own flag:

| Part | Flag | Update |
|---|---|---|
| Whitening | `adapt_wh` | After whitening, the covariance of the latest samples should be the identity. A step of size `wh_learning_rate` reduces the difference. |
| Separation vectors | `adapt_sv` | Each unit's source should keep, at its spikes, the contrast it had in calibration. A step of size `sv_learning_rate` reduces the difference. |
| Spike detection | `adapt_sd` | Spikes are told from the baseline by two centroids, the typical amplitude of each. They move towards the batch's values, with momentum `centroid_momentum`. |

The two differences are the adaptation's losses: `wh_loss`, a KL divergence, and `sv_loss`,
per unit. Both are normalised by their spread during calibration, so values are comparable
across units and recordings. They measure how far the model drifted from the calibration, and
are what the [hyperparameter search](optimisation.md) minimises. The adaptation itself doesn't
need them: `compute_loss=False` skips them, for speed.

## Where to start adapting

`adapt_start` and `adapt_end` are the first adapted sample and one past the last, in samples of
the EMG you pass. The start can be before, inside or after the calibration window `[a, b)`:

```text
sample           0            a                 b                                  N
EMG              |------------[  calibration    )----------------------------------|

adapt_start = b  |<----- calibration applied --->|<-------------- adapted -------->|
adapt_start < a  |<- applied ->|<--------------------------- adapted ------------->|
a < start < b    |<------- applied ------>|<-------------------- adapted --------->|
adapt_start > b  |<----------- calibration applied ------------>|<--- adapted ---->|
adapt_start = 0  |<--------------------------------- adapted --------------------->|
```

The result covers `[0, adapt_end)`: the calibration applied, without adapting, up to
`adapt_start`, then the adapted samples. The losses and the per-batch values cover only the
adapted samples.

`process_data` starts at 0 by default, and `calibrate_and_process` at `"calib_end"`, the end of
the calibration window. That is the usual choice: the model starts from the samples it was just
calibrated on, and the adapted samples can be scored apart from them.

### What the first batch starts from

The adaptation compares each batch with the samples just before it, kept in two buffers: the
latest EMG, for the whitening, and the latest sources, for the spike detection.

| `adapt_start` | The buffers start with |
|---|---|
| 0 | The last samples of the calibration window |
| Above 0 | The last samples before `adapt_start`, from the applied calibration |

Filling them takes `fifo_samples + ext_fact` samples, about 1 s by default; an `adapt_start`
above 0 but below that raises an error.

### In one call

`AdaptDecomp.calibrate_and_process` runs the calibration, its unit selection and the
adaptation together. It decomposes `emg[calib_indices]` with `calib_config` (a `CBSSConfig`
or `SCDConfig`), keeps the units `calib_config.selection` selects (see
[Keeping the reliable units](calibration.md#keeping-the-reliable-units)), builds the model and
adapts from the end of the window, or from the sample given as `adapt_start`. It returns the
result over the whole recording and the calibration:

```python
--8<-- "workflow.py:one-call"
```

It is the same as calling `CBSS.decompose`, `from_calibration` and `process_data` one after
the other, as in the [quickstart](../getting-started/quickstart.md); use those when you want to
inspect or save the calibration before adapting. From the shell, it is
`adapt-decomp calibrate_and_process` (see [Use the command line](../how-to/use-the-command-line.md)).

## Presets

`AdaptConfig.from_preset(name)` loads a config shipped with the package:

| Preset | Tuned on | `wh_learning_rate` | `sv_learning_rate` | `centroid_momentum` |
|---|---|---|---|---|
| `benchmarks` | The [FDSI benchmark](../benchmarks/fdsi.md)'s search pool (simulated, 100 channels) | 3.6e-2 | 5.3e-3 | 0.7 |
| `neuromotion` | The NeuroMotion simulation of the [paper example](../notebooks/original_tutorial/adaptive_emg_decomp_dyn_example.ipynb) (320 channels) | 7e-3 | 3e-3 | 0.8 |
| `wrist` | The paper's experimental recordings, electrodes on the wrist | 1e-3 | 5e-4 | 0.8 |
| `forearm` | The paper's experimental recordings, electrodes on the forearm | 2e-3 | 5e-4 | 0.8 |
| `fixed` | No adaptation, the baseline | 0 | 0 | 1 |

For other data, start from the closest preset and [tune](optimisation.md) the learning rates
and the momentum.

## Key parameters

| Field | Default | Controls | Change it |
|---|---|---|---|
| `wh_learning_rate` | 5e-3 | Step size of the whitening update | Tune it |
| `sv_learning_rate` | 1e-3 | Step size of the separation-vector update | Tune it |
| `centroid_momentum` | 0.95 | How slowly the spike detection follows each batch, from 0 to 1 | Tune it |
| `adapt_wh` | True | Whether the whitening adapts | False to freeze it; all three flags False is no adaptation (the `fixed` preset) |
| `adapt_sv` | True | Whether the separation vectors adapt | False to freeze them |
| `adapt_sd` | True | Whether the spike detection centroids adapt | False to freeze them |
| `batch_ms` | 100 | Batch duration, in ms | Shorter for lower latency; the tuned learning rates assume their batch duration |
| `compute_loss` | True | Whether to compute the losses | False in real time |
| `device` | None | Compute device; None picks CUDA, then MPS, then the CPU | |
| `save_params` | False | Whether to write the model of every batch to an HDF5 file (`save_path`) | To study how the model changes |
| `lr_mode` | "fixed" | Update rule: a plain step of the learning rate, or `"rel_error"`, a step scaled by the normalised error | Keep the default: the presets were tuned with it |
| `wh_mode` | "kl_to_identity" | Whitening error: the divergence of the whitened covariance from the identity, or `"kl_to_cal"`, from the calibration's | Keep the default: the presets were tuned with it |
| `contrast_scope` | "spike_based" | Samples the separation-vector update uses: the detected spikes, or `"batch_based"`, the whole batch | Keep the default: the presets were tuned with it |

The alternatives of the last three exist for ablation studies, and need their own tuning. The
[API reference](../reference/adaptation.md#adapt_decomp.adaptation.AdaptConfig) lists every
field.

**Settings shared with calibration.** The preprocessing, channel and extension settings, and
`spike_det_exp`, must be the calibration's. `from_calibration` copies them from `calib_config`
and warns about any it changed in `adapt_config`. It raises an error if `calib_config.ext_fact`
differs from the calibration's own, since the two then come from different calibrations.

## Online processing

`process_data(emg, processing_mode="online")` processes the recording as raw batches,
filtering, centring and extending each one as it arrives, which checks the real-time path. For a
live feed, call `process_batch` yourself, one batch of `adapt_config.batch_size` raw samples at
a time:

```python
adapter = AdaptDecomp.from_calibration(calibration, adapt_config=adapt_config)
for batch_idx, batch in enumerate(live_feed):  # torch.Tensor, (batch_size, channels)
    spikes, sources = adapter.process_batch(batch, batch_idx)
```

[Process online](../how-to/process-online.md) runs this loop on a recording, and checks it
gives the same output as `processing_mode="online"`.

## What you get back

An `AdaptationResult`, with `M` units and one entry per batch for the per-batch fields:

| Field | Shape | Holds |
|---|---|---|
| `spikes` | (samples, M) | Binary spike trains |
| `sources` | (samples, M) | Each unit's source |
| `total_time_ms` | (batches,) | Time per batch, in ms |
| `preprocess_time_ms` | (batches,) | Preprocessing time per batch, in ms; zero offline, where the recording is preprocessed upfront |
| `wh_time_ms` | (batches,) | Whitening step time per batch, in ms |
| `sv_time_ms` | (batches,) | Separation-vector step time per batch, in ms |
| `sd_time_ms` | (batches,) | Spike detection step time per batch, in ms |
| `wh_loss` | (batches,) | Whitening loss per batch, if `compute_loss` |
| `sv_loss` | (batches, M) | Separation-vector loss per batch and unit, if `compute_loss` |
| `wh_loss_total` | scalar | The whitening loss over the whole run, as the search scores it |
| `sv_loss_total` | scalar | The separation-vector loss over the whole run, as the search scores it |
| `total_loss` | scalar | `wh_loss_total + sv_loss_total` |
| `gt_matched_indices` | (M,) | The ground-truth unit each unit tracks, carried over from the calibration |
| `config` | | The `AdaptConfig` that ran, after matching the calibration's |
| `calib_config` | | The calibration's config (`CBSSConfig` or `SCDConfig`) |

Save it with `result.save(path)`, an HDF5 file with both configs embedded, and reload it with
`AdaptationResult.load(path)`, or with `load_adapt(path)` from `adapt_decomp.utils`, which also
returns the two configs.

## Reproducibility

The adaptation has no randomness: with the same calibration, EMG and config it gives the same
output on the CPU. The batch duration is part of that: each update starts from the state the
previous batch left, so a different `batch_ms` is a different sequence of updates. A live loop
reproduces only if it is fed the same chunks. On a GPU, small arithmetic differences can
accumulate over a long recording.

## Recipes

- [Adapt from the calibration end](../how-to/adapt-from-calibration-end.md)
- [Process online](../how-to/process-online.md)
- [Evaluate against ground truth](../how-to/evaluate-against-ground-truth.md)
- [Plot results](../how-to/plot-results.md)
