# Download the data

The benchmark has two downloads, each usable on its own: the **inputs** (the recordings) and the
**outputs** (what the latest version {{ fdsi.version }} computed from them).

| You want | Download | Size |
|---|---|---|
| To compare the decompositions with the EMG or the ground truth | [1. Inputs and outputs](#1-inputs-and-outputs) | 14.5 GB |
| The EMG and its ground truth, e.g. to test your own method | [2. Inputs only](#2-inputs-only) | 10.3 GB |
| The published spikes, sources, calibrations or tuned settings | [3. Outputs only](#3-outputs-only) | 4.1 GB |
| Only the scores and figures | Nothing: see [the results](4_results.ipynb), and the tables in [`benchmarks/fdsi/results/`](https://github.com/imendezguerra/adapt_decomp/tree/main/benchmarks/fdsi/results) | |

You only need the package [installed](../../getting-started/installation.md), not a clone of the
repository. Run the commands and the code from the same directory: the files unpack into its
`data/` folder.

## 1. Inputs and outputs

```sh
adapt-decomp data get fdsi_benchmark
```

Keep about 21 GB free while it unpacks. You get:

```text
data/fdsi_benchmark/
├── data/               the inputs
└── outputs/{{ fdsi.version }}/     the outputs
```

Load a recording, its ground truth and its decomposition, and line up each decomposed unit with the
simulated motor unit it tracks:

```python
from adapt_decomp.adaptation import AdaptationResult
from adapt_decomp.utils import load_emg, load_gt

data = "data/fdsi_benchmark/data/sub-01"
outputs = "data/fdsi_benchmark/outputs/{{ fdsi.version }}"

emg = load_emg(f"{data}/noisy/sub-01_FDSI_staircase_snr30dB_emg.npz")
gt = load_gt(f"{data}/clean/sub-01_FDSI_staircase_spikes.npz", n_samples=len(emg))
result = AdaptationResult.load(
    f"{outputs}/results/sv_mean/sub-01/sub-01_FDSI_staircase_snr30dB.h5"
)

spikes = result.spikes.numpy()               # decomposed, (samples, units)
gt_spikes = gt[:, result.gt_matched_indices]  # ground truth of the same units, (samples, units)
```

## 2. Inputs only

```sh
adapt-decomp data get fdsi_benchmark-data
```

```text
data/fdsi_benchmark/data/<sub>/
├── noisy/<sub>_FDSI_<cond>_snr<N>dB_emg.npz    the EMG the benchmark decomposes
└── clean/<sub>_FDSI_<cond>_spikes.npz          its ground truth, the same at every noise level
```

| Part | Values |
|---|---|
| `<sub>` | `sub-01` to `sub-05` |
| `<cond>` | `staircase`, `triangular-ramp40s`, `triangular-ramp20s`, `triangular-ramp10s`, `triangular-ramp5s` |
| `<N>` | `30`, `25`, `20`, `15` |

```python
from adapt_decomp.utils import load_emg, load_gt

data = "data/fdsi_benchmark/data/sub-01"

emg = load_emg(f"{data}/noisy/sub-01_FDSI_staircase_snr30dB_emg.npz")  # (samples, channels)
gt = load_gt(                                                          # (samples, motor units)
    f"{data}/clean/sub-01_FDSI_staircase_spikes.npz", n_samples=len(emg)
)
```

`clean/` also holds the noiseless EMG, the wrist angle and the contraction level. The
[dataset notebook](0_dataset.ipynb) loads and plots them.

## 3. Outputs only

```sh
adapt-decomp data get fdsi_benchmark-outputs-{{ fdsi.version }}
```

```text
data/fdsi_benchmark/outputs/{{ fdsi.version }}/
├── calibration/<sub>/    units found in the first 5 s of each recording
├── searches/<search>/    hyperparameter searches: every trial, and the chosen settings
└── results/<config>/     spikes, sources and scores over each whole recording
```

`<search>` is named after what the search optimised, on three of the recordings:

| `<search>` | Objective |
|---|---|
| `sv_mean`, `sv_sum` | `sv_loss`, averaged or summed over units |
| `pareto_mean`, `pareto_sum` | `wh_loss` and `sv_loss` together, with `sv_loss` averaged or summed |
| `roa` | The rate of agreement (RoA) with the ground truth |

`<config>` is one of these five, whose chosen settings were applied to all 100 recordings, or
`fixed`, with no adaptation.

```python
import pandas as pd

from adapt_decomp import DecompositionResult
from adapt_decomp.adaptation import AdaptationResult, AdaptConfig

outputs = "data/fdsi_benchmark/outputs/{{ fdsi.version }}"
recording = "sub-01/sub-01_FDSI_staircase_snr30dB"

# The calibration: the units kept, and the model that separates them
calibration = DecompositionResult.load(f"{outputs}/calibration/{recording}_cbss.h5")

# A search: its trials and the settings it chose
trials = pd.read_csv(f"{outputs}/searches/sv_mean/trials.csv")
config = AdaptConfig.from_yaml(f"{outputs}/searches/sv_mean/best_config.yaml")

# The decomposition with those settings, and its scores, one row per unit
result = AdaptationResult.load(f"{outputs}/results/sv_mean/{recording}.h5")
scores = pd.read_csv(f"{outputs}/results/sv_mean/{recording}_units.csv")

result.spikes                            # (samples, units)
result.sources                           # (samples, units)
scores[["unit", "roa_after_cal", "sil"]]  # RoA after the calibration window, silhouette
```

Calibrations keep only the units that match a simulated motor unit. To load every recording's
scores at once, use `units.csv` in
[`benchmarks/fdsi/results/{{ fdsi.version }}/`](https://github.com/imendezguerra/adapt_decomp/tree/main/benchmarks/fdsi/results/{{ fdsi.version }});
[Outputs and results](reproduce.md#outputs-and-results) describes its columns.

## If a download is skipped

A download whose folder already holds files is skipped, even if it is incomplete. Add `--force` to
download it again, which replaces files of the same name.
