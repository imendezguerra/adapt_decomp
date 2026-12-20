# FDSI benchmark

`adapt_decomp` on 100 simulated HD-EMG recordings with known spike trains. Start with the
documentation:

- [Overview](https://imendezguerra.github.io/adapt_decomp/benchmarks/fdsi/): what was tested, and the
  main results.
- [See the results](https://imendezguerra.github.io/adapt_decomp/benchmarks/fdsi/4_results/): no
  download needed.
- [Download the data](https://imendezguerra.github.io/adapt_decomp/benchmarks/fdsi/data/): the
  recordings, their decompositions or both.
- [Reproduce the results](https://imendezguerra.github.io/adapt_decomp/benchmarks/fdsi/reproduce/):
  the commands, their options and PBS clusters.

## Files

| File | Holds |
|---|---|
| `config.yaml` | The experiment, and its `quick` version |
| `0_dataset.ipynb` | Description and plots of the dataset |
| `1_calibrate.ipynb`, `2_search.ipynb`, `3_apply.ipynb` | Each step, shown on an example |
| `4_results.ipynb` | The results |
| `pipeline.py` | The stages, one function per task, and `run` |
| `fdsi.py` | FDSI paths, loaders and metrics |
| `report.py` | The tables and comparisons of the notebooks |
| `__main__.py`, `pbs/` | `python -m benchmarks.fdsi STAGE`, and PBS Pro array jobs |
| `results/<version>/` | Each version's scores, search trials, configs and `run.yaml` (code, machine and settings) |
