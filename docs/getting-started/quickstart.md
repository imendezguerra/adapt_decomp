# Quickstart

This page runs the whole pipeline on one recording, in a few minutes on a CPU: calibrate on
the first 5 s, keep the units that match the ground truth, adapt over the rest of the
recording, and compare with no adaptation.

The recording is synthetic, from the [FDSI benchmark](../benchmarks/fdsi.md): 90 s of HD-EMG
(100 channels, 2048 Hz) while the wrist angle ramps up and down, with the spike trains of its
64 simulated motor units. Download it (70 MB), then run the code from the directory that holds
`data/`:

```sh
adapt-decomp data get fdsi_example-data
```

The code on this page is
[`docs/snippets/workflow.py`](https://github.com/imendezguerra/adapt_decomp/blob/main/docs/snippets/workflow.py);
the outputs below come from running it.

## 1. Load the recording

The EMG is an array of shape (samples, channels), and the ground truth one binary spike train
per simulated motor unit.

```python
--8<-- "workflow.py:load"
```

```text
(184320, 100) (184320, 64)
```

## 2. Calibrate

[CBSS](../guide/calibration.md) decomposes the first 5 s into motor units. `random_seed` makes
the result reproducible.

```python
--8<-- "workflow.py:calibrate"
```

```text
18 units found
```

## 3. Keep the reliable units

On a simulation, keep the units that match a simulated motor unit, with a rate of agreement
(RoA) of at least 90 % over the calibration window. On a real recording, filter on quality
metrics instead, with `select_unsupervised` (see
[Calibrate a recording](../how-to/calibrate-a-recording.md)).

```python
--8<-- "workflow.py:select-supervised"
```

```text
[32 36 37 34 30 24 35 38 22 29 28 31 33]
[1.  1.  1.  0.982  1.  1.  1.  1.  0.947  0.968  1.  1.  1.]
```

## 4. Save the calibration

The HDF5 file embeds the config, so it is all the adaptation needs. The YAML copy is optional, to
share the settings or reuse them, as step 6 does from the shell.

```python
--8<-- "workflow.py:save"
```

## 5. Adapt

`from_calibration` builds the [adaptation](../guide/adaptation.md) from the calibration, with
the `muniverse` preset, tuned on this dataset. `process_data` adapts over the samples after the
calibration window, 100 ms at a time; `source_fifo_from_calib` hands it the calibration's last
sources, which come right before them.

```python
--8<-- "workflow.py:adapt"
```

```text
torch.Size([174080, 13])
16.39 ± 4.25 (15.97) ms per 100 ms batch
```

## 6. Or in one call

`AdaptDecomp.calibrate_and_process` runs steps 2 to 5 at once: it calibrates on the window,
keeps the units `CBSSConfig.selection` selects, and adapts from the end of the window. Its
output covers the whole recording: CBSS's own output over the calibration window, then the
adapted samples.

```python
--8<-- "workflow.py:one-call"
```

```text
torch.Size([184320, 13])
```

From the shell, the [command line](../how-to/use-the-command-line.md) does the same:

```sh
adapt-decomp calibrate_and_process data/fdsi_example/data/sub-01/noisy/sub-01_FDSI_triangular-ramp40s_snr30dB_emg.npz \
  --calib_stop 10240 --gt data/fdsi_example/data/sub-01/clean/sub-01_FDSI_triangular-ramp40s_spikes.npz \
  --calib_config data/fdsi_example/outputs/docs-example/calibration_config.yaml \
  --preset muniverse --out_dir data/fdsi_example/outputs/cli
```

## 7. Compare with no adaptation

The `fixed` preset switches every adaptation off: the calibration is applied as it is.

```python
--8<-- "workflow.py:baseline"
```

## 8. Score

Each unit's spikes are compared with those of the simulated motor unit it tracks, over the
adapted samples after the calibration window, shown as mean ± standard deviation (median) over units.

```python
--8<-- "workflow.py:evaluate"
```

```text
no adaptation: RoA 35.38 ± 13.73 (29.94) %
adapted: RoA 98.92 ± 0.78 (99.22) %
```

As the wrist moves, the motor unit action potentials of the fixed calibration drift away from those observed during the calibration. Adaptation aims to correct this batch by batch. The [benchmark results](../benchmarks/fdsi/4_results.ipynb) show the same comparison over 100
recordings, and with tuned hyperparameters. This recording is one of the three the `muniverse`
preset was tuned on, so its score is not a held-out result; the benchmark reports those separately.

## Next

- The [API concepts](../guide/overview.md) explain each stage and its parameters.
- The [user guide](../how-to/index.md) covers tuning the hyperparameters, evaluating, plotting,
  processing online and the command line.
- The [paper example](../notebooks/original_tutorial/adaptive_emg_decomp_dyn_example.ipynb) goes
  through the adaptation in depth: losses, timings and how the model changes.
