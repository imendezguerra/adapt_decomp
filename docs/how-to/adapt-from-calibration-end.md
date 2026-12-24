# Adapt from the calibration end

Build the online model from a calibration and track its units over the rest of the recording.
`adapt_start` is the first sample to adapt, here the end of the calibration window. The
calibration is applied as it is up to there, so the result covers the whole recording:

```python
--8<-- "workflow.py:adapt"
```

The `benchmarks` preset holds hyperparameters tuned on this dataset (see the
[presets](../guide/adaptation.md#presets)); see
[Tune hyperparameters](tune-hyperparameters.md) to choose your own.

`adapt_start` can be any other sample, before, inside or after the calibration window, and
`adapt_end` stops earlier (see
[Where to start adapting](../guide/adaptation.md#where-to-start-adapting)).

`AdaptDecomp.calibrate_and_process(emg, timestamps, calib_indices, ...)` does the same in one
call when it runs the calibration too.

## Compare with no adaptation

The baseline is the same calibration with every adaptation switched off
(the `fixed` preset):

```python
--8<-- "workflow.py:baseline"
```

[Evaluate against ground truth](evaluate-against-ground-truth.md) compares the two.
