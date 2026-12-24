# FDSI benchmark

How well does `adapt_decomp` keep track of motor units while the wrist moves? This benchmark
tests it on 100 simulated HD-EMG recordings whose true spike trains are known.

The decomposed spikes are compared with the true ones by their rate of agreement (RoA): 100 % is a
perfect match. Scores are the mean ± standard deviation over units, with the median in brackets.

**Without adaptation, the RoA is {{ fdsi.roa.fixed }} %. With adaptation, it reaches
{{ fdsi.roa.pareto_mean }} %.**

## Where to go

| I want to | Go to | Download | Time |
|---|---|---|---|
| **See** the results | [See the results](fdsi/4_results.ipynb) | Nothing | Seconds |
| **Use** the recordings or their decompositions | [Download the data](fdsi/data.md) | 4.1 to 14.5 GB | The download |
| **Reproduce** the results | [Reproduce the results](fdsi/reproduce.md) | 10.3 GB | 2 to 6.5 hours |

## What was tested

**The recordings:** 5 subjects × 5 wrist movements × 4 noise levels, simulated with NeuroMotion via
MUniverse.

**The steps,** the same for every recording:

1. [Calibrate](fdsi/1_calibrate.ipynb) on the first 5 s, while the wrist is still, and keep the
   units that match a simulated motor unit.
2. [Apply](fdsi/3_apply.ipynb) that calibration to the rest of the recording, with and without
   adaptation.
3. Score each unit by its RoA with the motor unit it tracks.

**The configurations:** no adaptation, and five ways of
[tuning the adaptation](fdsi/2_search.ipynb) on three of the recordings.

| Name | In the results | Tuned to | Needs ground truth | RoA (%) |
|---|---|---|---|---|
| `fixed` | No adaptation | Nothing: the baseline | No | {{ fdsi.roa.fixed }} |
| `sv_mean` | sv_loss, mean | Minimise the separation vector loss, averaged over units | No | {{ fdsi.roa.sv_mean }} |
| `sv_sum` | sv_loss, sum | Minimise the same loss, summed over units | No | {{ fdsi.roa.sv_sum }} |
| `pareto_mean` | Pareto min-sv, mean | Minimise the whitening and separation vector losses together, the latter averaged | No | {{ fdsi.roa.pareto_mean }} |
| `pareto_sum` | Pareto min-sv, sum | Minimise the same two losses, the latter summed | No | {{ fdsi.roa.pareto_sum }} |
| `roa` | RoA (oracle) | Maximise the RoA itself | Yes | {{ fdsi.roa.roa }} |

RoA over the whole recording, as mean ± standard deviation (median) of the {{ fdsi.n_units }} calibrated
units ({{ fdsi.version }}).
