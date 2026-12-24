# Run in a container

The container image runs the `adapt-decomp` command with the same Linux, Python, maths library and
package versions on every machine. Use it to get the same results on different computers, or to
avoid installing Python: you only need [Docker](https://docs.docker.com/get-started/get-docker/).

Results repeat exactly on the same machine. Between processors, such as Intel and Apple Silicon,
they can differ in the last digits.

It runs on the CPU and calibrates with CBSS. For a GPU, SCD or wandb, or for the best speed on a
Mac, [install the package](../getting-started/installation.md) instead.

## Run the example

Create a `data` folder and download the example recording into it (70 MB), then calibrate on its
first 5 s and adapt the rest. The first `docker run` also downloads the image (about 740 MB):

```sh
mkdir data

docker run --rm -v "${PWD}/data:/work/data" ghcr.io/imendezguerra/adapt-decomp:2.0.0 \
  data get fdsi_example-data

docker run --rm -v "${PWD}/data:/work/data" ghcr.io/imendezguerra/adapt-decomp:2.0.0 \
  calibrate_and_process \
  data/fdsi_example/data/sub-01/noisy/sub-01_FDSI_triangular-ramp40s_snr30dB_emg.npz \
  --gt data/fdsi_example/data/sub-01/clean/sub-01_FDSI_triangular-ramp40s_spikes.npz \
  --calib_end 10240 --preset benchmarks --out_dir data/fdsi_example/outputs/container
```

- **Linux:** add `--user "$(id -u):$(id -g)"` after `--rm`, so that you own the files it writes.
- **Windows (PowerShell):** replace the `\` at the end of each line with a backtick.

Everything after the image name is an `adapt-decomp` command, so the examples in
[Use the command line](use-the-command-line.md) work the same way.

## Use your own data

`-v "${PWD}/data:/work/data"` shares your `data` folder with the container. The files stay on your
computer, and results saved in `data` appear there. The container sees nothing else, so:

- put your recordings and settings files in `data`;
- save every output in `data`: anything saved elsewhere is lost when the container stops;
- write paths as `data/...`, from the folder that contains `data`.

## Speed

On a Mac, the container is slower than the native install, which uses Apple's own maths library.
Both find the same units and spikes. Time per 100 ms batch of the example recording, on an Apple
M5 Pro (mean ± standard deviation):

| | 4 threads | 8 threads |
|---|---|---|
| Native install | 13.2 ± 0.6 ms | 13.5 ± 0.6 ms |
| Container | 39.7 ± 1.3 ms | 23.7 ± 1.5 ms |

The image uses 8 threads. With fewer than 8 cores, lower them to the number of cores, or it gets
several times slower. The thread count doesn't change the adaptation's results:

```sh
docker run --rm -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 ...
```

## On a cluster

Clusters usually have Apptainer instead of Docker:

```sh
apptainer pull adapt-decomp.sif docker://ghcr.io/imendezguerra/adapt-decomp:2.0.0
apptainer exec --bind "$PWD/data:/work/data" --pwd /work \
  --env OMP_NUM_THREADS=8,OPENBLAS_NUM_THREADS=8 \
  adapt-decomp.sif adapt-decomp calibrate_and_process ...
```

Set the threads to the cores of your job.
