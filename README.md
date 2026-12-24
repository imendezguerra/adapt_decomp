# adapt_decomp: adaptive EMG decomposition

[![PyPI](https://img.shields.io/pypi/v/adapt-decomp)](https://pypi.org/project/adapt-decomp/)
[![Python versions](https://img.shields.io/pypi/pyversions/adapt-decomp)](https://pypi.org/project/adapt-decomp/)
[![CI](https://github.com/imendezguerra/adapt_decomp/actions/workflows/ci.yml/badge.svg)](https://github.com/imendezguerra/adapt_decomp/actions/workflows/ci.yml)
[![Docs](https://github.com/imendezguerra/adapt_decomp/actions/workflows/docs.yml/badge.svg)](https://imendezguerra.github.io/adapt_decomp/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22902494.svg)](https://doi.org/10.5281/zenodo.22902494)

## Overview
<!-- --8<-- [start:overview] -->
adapt_decomp decomposes high-density electromyography (HD-EMG) into motor unit firings during
dynamic contractions, in real time: on the paper's simulated contraction (320 channels, 18 motor
units), adapting a 100 ms batch takes 15.74 ± 3.31 ms on a CPU, excluding preprocessing
([timings](https://imendezguerra.github.io/adapt_decomp/notebooks/original_tutorial/adaptive_emg_decomp_dyn_example/#23-evaluate-execution-time-per-batch-and-method)).
It calibrates a decomposition on a short window, then adapts it batch by batch as the contraction
changes, as described in [Mendez Guerra et al., J. Neural Eng., 2024](https://dx.doi.org/10.1088/1741-2552/ad5ebf).
It is written in Python with PyTorch.

The package covers the three steps of the pipeline:

- **Calibration** (`adapt_decomp.cbss`, `adapt_decomp.scd`): finds the motor units in a
  calibration window with convolutive blind source separation (CBSS), the default.
  [Swarm-Contrastive Decomposition](https://github.com/AgneGris/swarm-contrastive-decomposition)
  (SCD) is also integrated, as an optional extra.
- **Adaptation** (`adapt_decomp.adaptation`): `AdaptDecomp` tracks those units over the rest of
  the recording, updating the whitening, the separation vectors and the spike detection in every
  batch.
- **Hyperparameter optimisation** (`adapt_decomp.adaptation.optimize`): an Optuna search
  chooses the adaptation's learning rates and momentum for your data, with or without ground
  truth.
<!-- --8<-- [end:overview] -->

## Installation
<!-- --8<-- [start:install] -->
Install the latest release from PyPI (Python 3.10 to 3.12, Linux, macOS or Windows):

```sh
pip install adapt-decomp
```

The package is imported as `adapt_decomp`. On Linux, pip installs PyTorch's CUDA build (about
2 GB); for the CPU-only build, install PyTorch first:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install adapt-decomp
```

To get the same versions on every machine, or to use the command line without installing Python,
run the container image (CPU and CBSS only):

```sh
docker run --rm ghcr.io/imendezguerra/adapt-decomp:2.0.0 --help
```

See [Run in a container](https://imendezguerra.github.io/adapt_decomp/how-to/run-in-a-container/)
for how to use it on your data.

To run the notebooks or the benchmark, clone the repository and use its conda environment, which
pins the versions the results were produced with:

```sh
git clone https://github.com/imendezguerra/adapt_decomp.git
cd adapt_decomp
conda env create -f environment.yaml
conda activate adapt_decomp
```
<!-- --8<-- [end:install] -->

## Quick start

Download the example recording (70 MB), then calibrate on its first 5 s and adapt the rest:

```sh
adapt-decomp data get fdsi_example-data
```

```python
from adapt_decomp import CBSS, AdaptDecomp, CBSSConfig
from adapt_decomp.adaptation import AdaptConfig
from adapt_decomp.utils import load_emg

emg = load_emg(  # (samples, channels)
    "data/fdsi_example/data/sub-01/noisy/sub-01_FDSI_triangular-ramp40s_snr30dB_emg.npz"
)
calib_end = 5 * 2048  # calibrate on the first 5 s, at 2048 Hz

calibration = CBSS(CBSSConfig(fs=2048)).decompose(emg[:calib_end])
adapter = AdaptDecomp.from_calibration(calibration, adapt_config=AdaptConfig.from_preset("benchmarks"))
result = adapter.process_data(emg, adapt_start=calib_end)

print(result.spikes.shape)  # (samples, motor units), as result.sources
```

The [quickstart](https://imendezguerra.github.io/adapt_decomp/getting-started/quickstart/)
also keeps the reliable units, compares with no adaptation and scores the result. The same steps
run [from the command line](https://imendezguerra.github.io/adapt_decomp/how-to/use-the-command-line/).

## Documentation

**<https://imendezguerra.github.io/adapt_decomp/>**

| To | See |
|---|---|
| Run the whole pipeline on one recording | [Quickstart](https://imendezguerra.github.io/adapt_decomp/getting-started/quickstart/) |
| Do one task, in Python or from the shell | [User guide](https://imendezguerra.github.io/adapt_decomp/how-to/) |
| Understand the method and its parameters | [API concepts](https://imendezguerra.github.io/adapt_decomp/guide/overview/) |
| Follow the paper's simulated contraction | [Paper example](https://imendezguerra.github.io/adapt_decomp/notebooks/original_tutorial/adaptive_emg_decomp_dyn_example/) |
| See how well it works on 100 simulated recordings, or rerun it | [FDSI benchmark](https://imendezguerra.github.io/adapt_decomp/benchmarks/fdsi/) |
| Download the datasets | [Get the data](https://imendezguerra.github.io/adapt_decomp/getting-started/installation/#get-the-data) |
| Look up a class or function | [API reference](https://imendezguerra.github.io/adapt_decomp/reference/) |

## Upgrading from 1.0.0

Some names and results changed in 2.0.0: see the [changelog](https://imendezguerra.github.io/adapt_decomp/changelog/).

## Citation
<!-- --8<-- [start:citation] -->
If you use adapt_decomp in your research, please cite both the paper and the software.

The paper:

```bibtex
@article{MendezGuerra2024,
  author    = {Mendez Guerra, Irene and Barsakcioglu, Deren Y. and Farina, Dario},
  title     = {Adaptive EMG decomposition in dynamic conditions based on online learning
               metrics with tunable hyperparameters},
  journal   = {Journal of Neural Engineering},
  publisher = {IOP Publishing},
  volume    = {21},
  number    = {4},
  year      = {2024},
  issn      = {1741-2552},
  doi       = {10.1088/1741-2552/ad5ebf},
  url       = {https://dx.doi.org/10.1088/1741-2552/ad5ebf}
}
```

The software, with the version you used:

```bibtex
@software{adapt_decomp,
  author    = {Mendez Guerra, Irene and Barsakcioglu, Deren Y. and Farina, Dario},
  title     = {adapt_decomp: adaptive EMG decomposition in dynamic conditions based on online
               learning metrics with tunable hyperparameters},
  publisher = {Zenodo},
  version   = {2.0.0},
  year      = {2026},
  doi       = {10.5281/zenodo.22902494},
  url       = {https://doi.org/10.5281/zenodo.22902494}
}
```

This DOI covers every version; [Zenodo](https://doi.org/10.5281/zenodo.22902494) also lists one
for each.
<!-- --8<-- [end:citation] -->

## Contributing

Contributions are welcome: see
[CONTRIBUTING.md](https://github.com/imendezguerra/adapt_decomp/blob/main/CONTRIBUTING.md).
Report bugs and ask questions in the [issues](https://github.com/imendezguerra/adapt_decomp/issues), or
write to Irene Mendez Guerra (irene.mendez17@imperial.ac.uk).

## License

[MIT](https://github.com/imendezguerra/adapt_decomp/blob/main/LICENSE)
