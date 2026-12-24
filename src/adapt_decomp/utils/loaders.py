"""Data loaders"""

import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Tuple, Union

import h5py
import numpy as np
import torch
from scipy.io import loadmat

from adapt_decomp.decomposition.result import DecompositionResult
from adapt_decomp.preprocessing.extension import extend_data
from adapt_decomp.spikes import compare_spikes, firings_to_spikes
from adapt_decomp.utils.utils import resolve_config

if TYPE_CHECKING:
    from adapt_decomp.adaptation.config import AdaptConfig
    from adapt_decomp.adaptation.data_structures import AdaptationResult
    from adapt_decomp.decomposition.config import DecompositionConfig

# ------------------------------------------------------------------
# Loaders for dataset 1 (neuromotion)
# ------------------------------------------------------------------


def _load_neuromotion(path_file: str) -> Dict:
    """Load neuromotion HDF5 data from the specified file.

    Args:
        path_file (str): Path to the neuromotion-format HDF5 file.

    Returns:
        Dict: Parsed fields -- emg, rms, ch_map, ch_cols, bad_ch, fs,
        timestamps, angle_profile, force_profile, staircase_phases, spikes,
        muaps, muap_muscle_labels, muap_angle_labels, paired_units,
        roa_0deg, lags_0deg.
    """
    data = dict.fromkeys(
        [
            "emg",
            "rms",
            "ch_map",
            "ch_cols",
            "bad_ch",
            "fs",
            "timestamps",
            "angle_profile",
            "force_profile",
            "staircase_phases",
            "spikes",
            "muaps",
            "muap_muscle_labels",
            "muap_angle_labels",
            "paired_units",
            "roa_0deg",
            "lags_0deg",
        ]
    )

    with h5py.File(path_file, "r") as h5:
        for key in data.keys():
            if key in ["staircase_phases", "paired_units"]:
                data[key] = dict.fromkeys(h5[key].keys())
                for subkey in h5[key].keys():
                    data[key][subkey] = h5[key][subkey][()]
            else:
                data[key] = h5[key][()]

    return data


def _cbss_result_from_mat_decomp(path_decomp: str, ext_mode: str = "block") -> DecompositionResult:
    """Build a DecompositionResult from example MATLAB decomposition.

    Args:
        path_decomp (str): Path to the legacy .mat decomposition file.
        ext_mode (str, optional): Extension layout used to rebuild
            extension_mean -- the .mat file doesn't record which convention
            produced BRT/WH, so this is an assumption, not a verified fact.
            Defaults to "block".

    Returns:
        DecompositionResult: Calibration result with sources, spikes, spikes_dict,
        sep_vectors, whitening, extension_mean, spikes_centr, base_centr,
        sil, cov_isi, ext_fact, dr, pnr, emg, and timestamps populated.
        pca_components/pca_mean, muaps (ragged MATLAB cell array, doesn't
        match DecompositionResult's dense convention), and gt_matched_indices/roa are
        left None.
    """
    decomp = loadmat(path_decomp, simplify_cells=True)

    ext_fact = int(decomp["EXT_FACT"])
    emg_calib = np.asarray(decomp["EMG"].T, dtype=np.float32)  # [T, C]

    spikes = firings_to_spikes(decomp["firings"], decomp["IPTs"], matlab_index=True)  # [n_mu, T]
    spikes_dict = {
        i: (np.asarray(firing) - 1).astype(np.int64) for i, firing in enumerate(decomp["firings"])
    }

    extension_mean = (
        extend_data(torch.from_numpy(emg_calib), ext_fact, ext_mode=ext_mode)
        .mean(dim=0, keepdim=True)
        .numpy()
        .astype(np.float32)
    )

    return DecompositionResult(
        sources=np.asarray(decomp["IPTs"].T, dtype=np.float32),
        spikes=np.asarray(spikes.T, dtype=np.int32),
        spikes_dict=spikes_dict,
        sep_vectors=np.asarray(decomp["BRT"], dtype=np.float32),
        whitening=np.asarray(decomp["WH"], dtype=np.float32),
        extension_mean=extension_mean,
        spikes_centr=np.asarray(decomp["SIG_CENT"], dtype=np.float32),
        base_centr=np.asarray(decomp["N_CENT"], dtype=np.float32),
        sil=np.asarray(decomp["SIL"], dtype=np.float32),
        cov_isi=np.asarray(decomp["CoV"], dtype=np.float32)
        / 100,  # stored in %, CBSS uses a fraction
        ext_fact=ext_fact,
        dr=np.asarray(decomp["DR"], dtype=np.float32),
        pnr=np.asarray(decomp["PNR"], dtype=np.float32),
        emg=emg_calib,
        timestamps=np.asarray(decomp["timestamps"], dtype=np.float64),
    )


def load_example(
    path_emg: str,
    path_decomp: str,
    preprocess: bool,
    path_gt: Optional[str] = None,
) -> Dict:
    """Load the legacy v1 (JNE 2024) simulated dataset via the DecompositionResult contract.

    Args:
        path_emg (str): Path to the neuromotion-format HDF5 recording (also
            the source of ground truth, unless path_gt points elsewhere).
        path_decomp (str): Path to the legacy .mat decomposition file.
        preprocess (bool): Whether the online path should preprocess emg
            before extension (forwarded unchanged).
        path_gt (Optional[str], optional): Path to an alternative
            neuromotion-format HDF5 file to source ground truth from.
            Defaults to None, which reuses path_emg's own 'spikes' key (no
            second file read).

    Returns:
        Dict: "cbss_result" (DecompositionResult), "cbss_config" (CBSSConfig, a
        best-effort reconstruction), "emg" (torch.Tensor, shape
        (samples, channels)), "gt_spikes" (np.ndarray, shape (samples,
        simulated units), binary spike trains of every simulated motor unit),
        "gt_full_bin" (Optional[np.ndarray], paired to
        cbss_result's units), "roa_calib" (Optional[np.ndarray], per-unit
        rate of agreement at the calibration window), "preprocess" (bool),
        "fs" (int), "timestamps" (np.ndarray, shape (samples,), seconds),
        "angle_profile" (np.ndarray, shape (samples,), wrist angle in
        degrees), "force_profile" (np.ndarray, shape (samples,), force
        profile), "ch_map" (np.ndarray, shape (rows, cols), raw-channel
        electrode grid layout) -- these are context/plotting fields, read
        straight from path_emg's own neuromotion fields.
    """
    from adapt_decomp.cbss.config import CBSSConfig

    sim_data = _load_neuromotion(path_emg)
    cbss_result = _cbss_result_from_mat_decomp(path_decomp)
    cbss_config = CBSSConfig(
        preprocess_emg=preprocess,
        ext_fact=cbss_result.ext_fact,
        fs=int(sim_data["fs"]),
        ext_mode="block",
        save_emg=False,
    )
    cbss_result.config = cbss_config

    gt_source = sim_data if (path_gt is None or path_gt == path_emg) else _load_neuromotion(path_gt)
    spikes_gt = np.asarray(gt_source["spikes"])
    # Match ground truth to the calibration's units over the calibration window
    agreement = compare_spikes(
        spikes_gt[: cbss_result.spikes.shape[0]],
        cbss_result.spikes,
        fs=int(sim_data["fs"]),
        tol_spike_ms=2.0,
    )
    gt_full_bin, roa_calib = (
        (spikes_gt[:, agreement.pairs[:, 0]], agreement.roa) if agreement.tp.any() else (None, None)
    )

    return {
        "cbss_result": cbss_result,
        "cbss_config": cbss_config,
        "emg": torch.from_numpy(np.asarray(sim_data["emg"], dtype=np.float32)),
        "gt_spikes": spikes_gt,
        "gt_full_bin": gt_full_bin,
        "roa_calib": roa_calib,
        "preprocess": preprocess,
        "fs": int(sim_data["fs"]),
        "timestamps": np.asarray(sim_data["timestamps"]),
        "angle_profile": np.asarray(sim_data["angle_profile"]),
        "force_profile": np.asarray(sim_data["force_profile"]),
        "ch_map": np.asarray(sim_data["ch_map"]),
    }


# ------------------------------------------------------------------
# Loaders for dataset 2 (muniverse)
# ------------------------------------------------------------------


def _load_bin_spikes_muniverse(path: Union[str, Path], n_samples: int) -> np.ndarray:
    """Load ground-truth firings as binary array of spikes.

    Args:
        path (Union[str, Path]): Path to the .npz file (key "spikes").
        n_samples (int): Number of samples in the recording this ground
            truth must align to -- the densified array's row count.

    Returns:
        np.ndarray: Dense binary spike matrix with shape (n_samples, n_gt).
    """
    spikes_obj = np.load(path, allow_pickle=True)["spikes"]
    if spikes_obj.dtype != object:
        return np.asarray(spikes_obj)

    n_gt = len(spikes_obj)
    dense = np.zeros((n_samples, n_gt), dtype=np.float32)
    for gt_idx in range(n_gt):
        idx = np.asarray(spikes_obj[gt_idx]).astype(int)
        idx = idx[(idx >= 0) & (idx < n_samples)]
        dense[idx, gt_idx] = 1.0
    return dense


# ------------------------------------------------------------------
# DecompositionResult-based loader dispatch (calib_loader/emg_loader/gt_loader)
# ------------------------------------------------------------------

CalibLoaderName = Literal["class"]
EmgLoaderName = Literal["npz", "neuromotion"]
GtLoaderName = Literal["npz", "neuromotion"]


def load_calib(
    path_calib: Union[str, Path],
    path_calib_config: Optional[Union[str, Path]] = None,
    calib_loader: CalibLoaderName = "class",
) -> Tuple[DecompositionResult, Optional["DecompositionConfig"]]:
    """Load a calibration result and its config by calib_loader's mechanism.

    The config embedded in the result wins; path_calib_config is only a
    fallback for results without one (e.g. legacy files), and warns if it
    differs from the embedded one.

    Args:
        path_calib (Union[str, Path]): Path to the calibration result.
        path_calib_config (Optional[Union[str, Path]], optional): Path to
            a calibration config YAML from the same calibration run.
            Defaults to None, which uses the embedded config only.
        calib_loader (CalibLoaderName, optional): Which mechanism loads
            path_calib/path_calib_config -- "class" delegates to
            DecompositionResult.load()/DecompositionConfig.from_yaml(). Defaults to "class".

    Returns:
        Tuple[DecompositionResult, Optional[DecompositionConfig]]: The loaded calibration
        result, with config set, and that config (None if the result has
        none embedded and path_calib_config was None).

    Raises:
        ValueError: If calib_loader is not "class".
    """
    from adapt_decomp.decomposition.config import DecompositionConfig

    if calib_loader == "class":
        calib_result = DecompositionResult.load(path_calib)
        calib_result.config = resolve_config(
            calib_result.config,
            DecompositionConfig.from_yaml(path_calib_config)
            if path_calib_config is not None
            else None,
        )
        return calib_result, calib_result.config
    raise ValueError(f"Unknown calib_loader: {calib_loader!r}. Expected 'class'.")


def load_adapt(
    path_adapt: Union[str, Path],
    path_adapt_config: Optional[Union[str, Path]] = None,
    path_calib_config: Optional[Union[str, Path]] = None,
) -> Tuple["AdaptationResult", Optional["AdaptConfig"], Optional["DecompositionConfig"]]:
    """Load an adaptation result and the configs embedded in it.

    As in load_calib(), the embedded configs win; the YAML paths are only a
    fallback for results without them (e.g. legacy files), and warn if they
    differ from the embedded ones.

    Args:
        path_adapt (Union[str, Path]): Path to an AdaptationResult written by
            AdaptationResult.save().
        path_adapt_config (Optional[Union[str, Path]], optional): Path to an
            AdaptConfig YAML from the same run. Defaults to None.
        path_calib_config (Optional[Union[str, Path]], optional): Path to the
            DecompositionConfig YAML of the calibration it adapted. Defaults to None.

    Returns:
        Tuple[AdaptationResult, Optional[AdaptConfig], Optional[DecompositionConfig]]:
        The loaded result, with config/calib_config set, and those two configs
        (each None if neither embedded nor given).
    """
    from adapt_decomp.adaptation.config import AdaptConfig
    from adapt_decomp.adaptation.data_structures import AdaptationResult
    from adapt_decomp.decomposition.config import DecompositionConfig

    adapt_result = AdaptationResult.load(path_adapt)
    adapt_result.config = resolve_config(
        adapt_result.config,
        AdaptConfig.from_yaml(path_adapt_config) if path_adapt_config is not None else None,
    )
    adapt_result.calib_config = resolve_config(
        adapt_result.calib_config,
        DecompositionConfig.from_yaml(path_calib_config) if path_calib_config is not None else None,
    )
    return adapt_result, adapt_result.config, adapt_result.calib_config


def load_emg(path_emg: Union[str, Path], emg_loader: EmgLoaderName = "npz") -> np.ndarray:
    """Load a full EMG recording by emg_loader's format.

    Args:
        path_emg (Union[str, Path]): Path to the EMG recording.
        emg_loader (EmgLoaderName, optional): On-disk format of path_emg.
            Defaults to "npz".

    Returns:
        np.ndarray: EMG data with shape (samples, channels), dtype float32.

    Raises:
        ValueError: If emg_loader is not "npz" or "neuromotion".
    """
    if emg_loader == "npz":
        return np.asarray(np.load(path_emg)["emg"], dtype=np.float32)
    if emg_loader == "neuromotion":
        return np.asarray(_load_neuromotion(path_emg)["emg"], dtype=np.float32)
    raise ValueError(f"Unknown emg_loader: {emg_loader!r}. Expected 'npz' or 'neuromotion'.")


def emg_shape(path_emg: Union[str, Path], emg_loader: EmgLoaderName = "npz") -> Tuple[int, int]:
    """Read a recording's EMG shape from its file header, without loading the data.

    Args:
        path_emg (Union[str, Path]): Path to the EMG recording.
        emg_loader (EmgLoaderName, optional): On-disk format of path_emg.
            Defaults to "npz".

    Returns:
        Tuple[int, int]: (samples, channels).

    Raises:
        ValueError: If emg_loader is not "npz" or "neuromotion".
    """
    if emg_loader == "npz":
        with zipfile.ZipFile(path_emg) as archive, archive.open("emg.npy") as f:
            version = np.lib.format.read_magic(f)
            read_header = (
                np.lib.format.read_array_header_1_0
                if version == (1, 0)
                else np.lib.format.read_array_header_2_0
            )
            shape, _, _ = read_header(f)
        return int(shape[0]), int(shape[1])
    if emg_loader == "neuromotion":
        with h5py.File(path_emg, "r") as h5:
            shape = h5["emg"].shape
        return int(shape[0]), int(shape[1])
    raise ValueError(f"Unknown emg_loader: {emg_loader!r}. Expected 'npz' or 'neuromotion'.")


def load_gt(
    path_gt: Union[str, Path],
    n_samples: int,
    gt_loader: GtLoaderName = "npz",
) -> np.ndarray:
    """Load a full ground-truth spike train by gt_loader's format.

    Args:
        path_gt (Union[str, Path]): Path to the ground-truth spikes.
        n_samples (int): Number of samples in the recording this ground
            truth must align to.
        gt_loader (GtLoaderName, optional): On-disk format of path_gt.
            Defaults to "npz".

    Returns:
        np.ndarray: Dense binary spike matrix with shape (n_samples, n_gt).

    Raises:
        ValueError: If gt_loader is not "npz" or "neuromotion".
    """
    if gt_loader == "npz":
        return _load_bin_spikes_muniverse(path_gt, n_samples)
    if gt_loader == "neuromotion":
        # n_samples unused -- neuromotion's spikes are already dense.
        return np.asarray(_load_neuromotion(path_gt)["spikes"], dtype=np.float32)
    raise ValueError(f"Unknown gt_loader: {gt_loader!r}. Expected 'npz' or 'neuromotion'.")


def _resolve_pool_loaders(
    dataset: Dict,
    defaults: Dict[str, str],
) -> Tuple[CalibLoaderName, EmgLoaderName, GtLoaderName]:
    """Resolve one dataset's calib_loader/emg_loader/gt_loader against pool defaults.

    Args:
        dataset (Dict): One dataset's data_config entry.
        defaults (Dict[str, str]): Pool-level "calib_loader"/"emg_loader"/
            "gt_loader" defaults.

    Returns:
        Tuple[CalibLoaderName, EmgLoaderName, GtLoaderName]: This
        dataset's resolved (calib_loader, emg_loader, gt_loader).
    """
    return (
        dataset.get("calib_loader", defaults["calib_loader"]),
        dataset.get("emg_loader", defaults["emg_loader"]),
        dataset.get("gt_loader", defaults["gt_loader"]),
    )


def _resolve_pool_window(dataset: Dict) -> Tuple[int, Optional[int], int]:
    """Read one dataset's optional adapt_start, adapt_end and calib_start from its entry.

    Args:
        dataset (Dict): One dataset's data_config entry.

    Returns:
        Tuple[int, Optional[int], int]: adapt_start, 0 if unset; adapt_end, None (the end)
        if unset; calib_start, 0 if unset.
    """
    adapt_end = dataset.get("adapt_end")
    return (
        int(dataset.get("adapt_start", 0)),
        int(adapt_end) if adapt_end is not None else None,
        int(dataset.get("calib_start", 0)),
    )


def _match_gt(
    calibration: DecompositionResult, spikes_gt: np.ndarray, calib_start: int, fs: float
) -> Tuple[DecompositionResult, np.ndarray]:
    """Keep the calibration's units that match ground truth over its window.

    Args:
        calibration (DecompositionResult): The calibration, with sources over its window.
        spikes_gt (np.ndarray): Ground-truth spikes of the whole recording, with shape
            (samples, units).
        calib_start (int): First sample of the calibration window in the recording.
        fs (float): Sampling frequency, in Hz.

    Returns:
        Tuple[DecompositionResult, np.ndarray]: the calibration narrowed to its matched
        units (DecompositionResult.select_supervised); spikes_gt's matched units, in the
        calibration's order, with shape (samples, M).
    """
    window = slice(calib_start, calib_start + calibration.sources.shape[0])
    calibration = calibration.select_supervised(spikes_gt[window], fs=fs)
    return calibration, spikes_gt[:, calibration.gt_matched_indices]


def _sample_window(label: str, start: int, end: Optional[int], n_samples: int) -> slice:
    """Check that [start, end) selects samples of a recording.

    Args:
        label (str): The dataset, named in the error message.
        start (int): First adapted sample.
        end (Optional[int]): One past the last adapted sample, None for the end.
        n_samples (int): Samples in the recording.

    Raises:
        ValueError: If [start, end) selects no samples of the recording.

    Returns:
        slice: slice(0, end), the samples a pool entry keeps.
    """
    if len(range(n_samples)[start:end]) == 0:
        raise ValueError(
            f"{label}: adapt_start={start}, adapt_end={end} selects no samples of a "
            f"{n_samples}-sample recording."
        )
    return slice(0, end)


# ------------------------------------------------------------------
# Pooled dataset dataclasses
# ------------------------------------------------------------------


@dataclass
class PooledDatasetMemory:
    """One dataset's calibration and optional ground truth for a hyperparameter search --
    whether the pool has one dataset or many (optimize_adapt_decomp).

    Attributes:
        emg (torch.Tensor): The recording from its first sample, up to the last
            adapted one, with shape (samples, channels).
        calibration (DecompositionResult): This dataset's calibration result, with
            calibration.emg set (see AdaptDecomp.from_calibration). Already
            narrowed to GT-matched units when gt_paired_bin is set.
        calib_config (DecompositionConfig): The config that produced calibration.
        preprocess (bool, optional): Whether to preprocess emg before
            extension, for every dataset's AdaptDecomp. Defaults to True.
        gt_paired_bin (Optional[np.ndarray]): Ground-truth binary spike
            train over the same samples as emg, matched and reordered to
            calibration's units (see DecompositionResult.select_supervised), with
            shape (samples, M). Required when
            optimize_adapt_decomp(compute_roa=True) is used;
            ignored otherwise. Defaults to None.
        adapt_start (int, optional): First adapted and scored sample of emg; the
            calibration applied before it seeds the adaptation (see
            AdaptDecomp.process_data). Defaults to 0.
    """

    emg: torch.Tensor
    calibration: DecompositionResult
    calib_config: "DecompositionConfig"
    preprocess: bool = True
    gt_paired_bin: Optional[np.ndarray] = None
    adapt_start: int = 0

    def resolve(
        self,
    ) -> Tuple[
        torch.Tensor, DecompositionResult, "DecompositionConfig", bool, Optional[np.ndarray]
    ]:
        """Return this dataset's already-loaded inputs, unchanged.

        Trivial passthrough -- matches PooledDatasetDisk.resolve()'s return
        shape so both can be called identically from a pooled optimizer's
        trial loop.

        Returns:
            Tuple[Tensor, DecompositionResult, DecompositionConfig, bool, Optional[ndarray]]:
            (emg, calibration, calib_config, preprocess, gt_paired_bin).
        """
        return self.emg, self.calibration, self.calib_config, self.preprocess, self.gt_paired_bin


@dataclass
class PooledDatasetDisk:
    """One dataset's on-disk calibration paths -- the lazy counterpart to
    PooledDatasetMemory, for optimize_adapt_decomp().

    Attributes:
        path_calib (Path): Calibration result (e.g. a DecompositionResult HDF5
            written by DecompositionResult.save()), with .emg set.
        path_emg (Path): .npz file, key "emg", with shape
            (samples, channels) -- the full online recording for this
            dataset.
        path_calib_config (Optional[Path]): Calibration config YAML written
            by DecompositionConfig.to_yaml(), only needed when path_calib has no
            embedded config (e.g. a legacy file). Defaults to None.
        calib_loader (CalibLoaderName, optional): Mechanism loading
            path_calib/path_calib_config, resolved via load_calib() each
            trial. Defaults to "class".
        emg_loader (EmgLoaderName, optional): On-disk format of path_emg,
            resolved via load_emg() each trial. Defaults to "npz".
        gt_loader (GtLoaderName, optional): On-disk format of path_gt,
            resolved via load_gt() each trial. Defaults to "npz".
        preprocess (bool, optional): Whether to preprocess emg before
            extension. Defaults to True.
        path_gt (Optional[Path]): Ground-truth spikes for the full
            recording, matched to calibration's units fresh every trial --
            see optimize_adapt_decomp. Required when
            optimize_adapt_decomp(compute_roa=True) is used;
            ignored otherwise. Defaults to None.
        fs (Optional[int]): Sampling frequency override for matching
            path_gt. Defaults to None, which uses the loaded calibration's
            own fs each trial.
        adapt_start (int, optional): First sample of the recording adapted and
            scored, e.g. the calibration's end; the calibration applied before
            it seeds the adaptation (see AdaptDecomp.process_data). Defaults to 0.
        adapt_end (Optional[int]): One past the last sample adapted and scored.
            Defaults to None, the end of the recording.
        calib_start (int, optional): First sample of the calibration window in
            the recording, where path_gt is matched to its units. Defaults to 0.
    """

    path_calib: Path
    path_emg: Path
    path_calib_config: Optional[Path] = None
    calib_loader: CalibLoaderName = "class"
    emg_loader: EmgLoaderName = "npz"
    gt_loader: GtLoaderName = "npz"
    preprocess: bool = True
    path_gt: Optional[Path] = None
    fs: Optional[int] = None
    adapt_start: int = 0
    adapt_end: Optional[int] = None
    calib_start: int = 0

    def resolve(
        self,
    ) -> Tuple[np.ndarray, DecompositionResult, "DecompositionConfig", bool, Optional[np.ndarray]]:
        """Load this dataset's calibration/EMG/ground truth fresh from disk.

        Matches ground truth to calibration units over the calibration window
        (calib_start) via DecompositionResult.select_supervised() when path_gt
        is set, narrowing calibration to GT-matched units in the process; then
        cuts emg and gt_paired_bin at adapt_end. Nothing is cached -- call this
        once per trial.

        Raises:
            ValueError: If [adapt_start, adapt_end) selects no samples of the recording.

        Returns:
            Tuple[np.ndarray, DecompositionResult, DecompositionConfig, bool, Optional[np.ndarray]]:
            (emg, calibration, calib_config, preprocess, gt_paired_bin), matching
            PooledDatasetMemory.resolve()'s shape.
        """
        calibration, calib_config = load_calib(
            self.path_calib, self.path_calib_config, self.calib_loader
        )
        emg = load_emg(self.path_emg, self.emg_loader)
        window = _sample_window(str(self.path_emg), self.adapt_start, self.adapt_end, emg.shape[0])

        # Match ground truth on the calibration window
        gt_paired_bin = None
        if self.path_gt is not None:
            spikes_gt = load_gt(self.path_gt, emg.shape[0], self.gt_loader)
            fs = self.fs if self.fs is not None else int(calibration.fs)
            calibration, gt_paired = _match_gt(calibration, spikes_gt, self.calib_start, fs)
            gt_paired_bin = gt_paired[window]

        return emg[window], calibration, calib_config, self.preprocess, gt_paired_bin


# One entry of an optimize_adapt_decomp pool, in memory or on disk
PooledDataset = Union[PooledDatasetMemory, PooledDatasetDisk]


def load_pooled_calib_memory(data_config: Dict) -> Dict[str, Any]:
    """Load a pooled data_config into optimize_adapt_decomp()'s pool= input.

    data_config format::

        name: <label>
        root: <base dir; every path below is relative to it>
        loader: load_pooled_calib_memory
        preprocess: true            # default for every dataset, overridable per-dataset
        calib_loader: class         # default for every dataset, overridable per-dataset
        emg_loader: npz             # default for every dataset, overridable per-dataset
        gt_loader: npz              # default for every dataset, overridable per-dataset
        datasets:
          - name: <pool key, e.g. a dataset/recording label>
            path_emg: <emg_loader format, e.g. .npz key "emg", shape (samples, channels)>
            path_calib: <calib_loader format, e.g. HDF5 written by DecompositionResult.save()>
            path_calib_config: <optional -- YAML written by DecompositionConfig.to_yaml(),
                                 only for results without an embedded config>
            path_gt: <optional -- gt_loader format, e.g. .npz key "spikes">
            preprocess: <optional per-dataset override>
            calib_loader: <optional per-dataset override>
            emg_loader: <optional per-dataset override>
            gt_loader: <optional per-dataset override>
            fs: <optional -- defaults to DecompositionResult.fs (needs timestamps set)>
            calib_start: <optional -- first sample of the calibration window, where
                          path_gt is matched to its units; defaults to 0>
            adapt_start: <optional -- first sample adapted and scored, e.g. the calibration's
                          end; the calibration applied before it seeds the adaptation;
                          defaults to 0>
            adapt_end: <optional -- one past the last sample adapted and scored; defaults
                        to the end>

    Ground truth (if given) is matched to each dataset's calibration over its
    window via DecompositionResult.select_supervised() -- the calibration itself
    (and therefore the resulting PooledDatasetMemory) is narrowed to only
    GT-matched units. emg and gt_paired_bin are then kept from the first
    sample up to adapt_end.

    Args:
        data_config (Dict): Parsed pooled data_config YAML, as above.

    Raises:
        ValueError: If a dataset's [adapt_start, adapt_end) selects no samples of
            its recording.

    Returns:
        Dict[str, Any]: Dataset name -> PooledDatasetMemory, ready to
        pass directly as optimize_adapt_decomp(pool=...).
    """
    root = Path(data_config.get("root", "."))
    default_preprocess = data_config.get("preprocess", True)
    defaults = {
        "calib_loader": data_config.get("calib_loader", "class"),
        "emg_loader": data_config.get("emg_loader", "npz"),
        "gt_loader": data_config.get("gt_loader", "npz"),
    }

    pool: Dict[str, PooledDatasetMemory] = {}
    for dataset in data_config["datasets"]:
        calib_loader, emg_loader, gt_loader = _resolve_pool_loaders(dataset, defaults)
        path_calib_config = dataset.get("path_calib_config")
        calib_result, calib_config = load_calib(
            root / dataset["path_calib"],
            root / path_calib_config if path_calib_config is not None else None,
            calib_loader,
        )
        emg_full = load_emg(root / dataset["path_emg"], emg_loader)
        adapt_start, adapt_end, calib_start = _resolve_pool_window(dataset)
        window = _sample_window(dataset["name"], adapt_start, adapt_end, emg_full.shape[0])

        # Match ground truth on the calibration window
        gt_paired_bin = None
        if dataset.get("path_gt") is not None:
            spikes_gt = load_gt(root / dataset["path_gt"], emg_full.shape[0], gt_loader)
            fs = int(dataset["fs"]) if "fs" in dataset else int(calib_result.fs)
            calib_result, gt_paired = _match_gt(calib_result, spikes_gt, calib_start, fs)
            gt_paired_bin = gt_paired[window]

        pool[dataset["name"]] = PooledDatasetMemory(
            emg=torch.from_numpy(emg_full[window].copy()),  # a copy: the rest is freed
            calibration=calib_result,
            calib_config=calib_config,
            preprocess=dataset.get("preprocess", default_preprocess),
            gt_paired_bin=gt_paired_bin,
            adapt_start=adapt_start,
        )
    return pool


def load_pooled_calib_disk(data_config: Dict) -> Dict[str, Any]:
    """Load a pooled data_config into optimize_adapt_decomp()'s pool= input.

    The lazy counterpart to load_pooled_calib_memory: builds a
    Dict[str, PooledDatasetDisk] of on-disk paths and loader names,
    touching no files at all -- every path is resolved and loaded fresh per
    trial by optimize_adapt_decomp().

    data_config format:: (same shape as load_pooled_calib_memory's)

        name: <label>
        root: <base dir; every path below is relative to it>
        loader: load_pooled_calib_disk
        preprocess: true            # default for every dataset, overridable per-dataset
        calib_loader: class         # default for every dataset, overridable per-dataset
        emg_loader: npz             # default for every dataset, overridable per-dataset
        gt_loader: npz              # default for every dataset, overridable per-dataset
        datasets:
          - name: <pool key, e.g. a dataset/recording label>
            path_emg: <emg_loader format, e.g. .npz key "emg", shape (samples, channels)>
            path_calib: <calib_loader format, e.g. HDF5 written by DecompositionResult.save()>
            path_calib_config: <optional -- YAML written by DecompositionConfig.to_yaml(),
                                 only for results without an embedded config>
            path_gt: <optional -- gt_loader format, e.g. .npz key "spikes">
            preprocess: <optional per-dataset override>
            calib_loader: <optional per-dataset override>
            emg_loader: <optional per-dataset override>
            gt_loader: <optional per-dataset override>
            fs: <optional -- defaults to the loaded calibration's own fs each trial>
            calib_start, adapt_start, adapt_end: <optional -- as load_pooled_calib_memory's>

    Each trial matches ground truth over the calibration window, then keeps
    emg and gt_paired_bin up to adapt_end (see PooledDatasetDisk.resolve).

    Args:
        data_config (Dict): Parsed pooled data_config YAML, as above.

    Returns:
        Dict[str, Any]: Dataset name -> PooledDatasetDisk, ready to
        pass directly as optimize_adapt_decomp(pool=...).
    """
    root = Path(data_config.get("root", "."))
    default_preprocess = data_config.get("preprocess", True)
    defaults = {
        "calib_loader": data_config.get("calib_loader", "class"),
        "emg_loader": data_config.get("emg_loader", "npz"),
        "gt_loader": data_config.get("gt_loader", "npz"),
    }

    pool: Dict[str, PooledDatasetDisk] = {}
    for dataset in data_config["datasets"]:
        calib_loader, emg_loader, gt_loader = _resolve_pool_loaders(dataset, defaults)
        path_gt = dataset.get("path_gt")
        path_calib_config = dataset.get("path_calib_config")
        adapt_start, adapt_end, calib_start = _resolve_pool_window(dataset)
        pool[dataset["name"]] = PooledDatasetDisk(
            path_calib=root / dataset["path_calib"],
            path_emg=root / dataset["path_emg"],
            path_calib_config=root / path_calib_config if path_calib_config is not None else None,
            calib_loader=calib_loader,
            emg_loader=emg_loader,
            gt_loader=gt_loader,
            preprocess=dataset.get("preprocess", default_preprocess),
            path_gt=root / path_gt if path_gt is not None else None,
            fs=int(dataset["fs"]) if "fs" in dataset else None,
            adapt_start=adapt_start,
            adapt_end=adapt_end,
            calib_start=calib_start,
        )
    return pool


# Names before the CBSS/SCD generalisation; load_data() also accepts them as loader: values
_LEGACY_LOADERS = {
    "load_pooled_cbss_memory": "load_pooled_calib_memory",
    "load_pooled_cbss_disk": "load_pooled_calib_disk",
}


def _warn_legacy_loader(old: str) -> None:
    """Warn that a pool loader name is deprecated.

    Args:
        old (str): The deprecated name, a key of _LEGACY_LOADERS.
    """
    warnings.warn(f"{old} is deprecated; use {_LEGACY_LOADERS[old]}.", FutureWarning, stacklevel=3)


def load_pooled_cbss_memory(data_config: Dict) -> Dict[str, Any]:
    """Deprecated alias of load_pooled_calib_memory().

    Args:
        data_config (Dict): See load_pooled_calib_memory().

    Returns:
        Dict[str, Any]: See load_pooled_calib_memory().
    """
    _warn_legacy_loader("load_pooled_cbss_memory")
    return load_pooled_calib_memory(data_config)


def load_pooled_cbss_disk(data_config: Dict) -> Dict[str, Any]:
    """Deprecated alias of load_pooled_calib_disk().

    Args:
        data_config (Dict): See load_pooled_calib_disk().

    Returns:
        Dict[str, Any]: See load_pooled_calib_disk().
    """
    _warn_legacy_loader("load_pooled_cbss_disk")
    return load_pooled_calib_disk(data_config)


# ------------------------------------------------------------------
# Main loader
# ------------------------------------------------------------------


def load_data(data_config: Dict) -> Dict:
    """Dispatch a data_config to its loader, by data_config["loader"].

    Args:
        data_config (Dict): Parsed data_config YAML. Must contain a
            "loader" key naming one of the loaders below. "root" (optional,
            default ".") is prepended to every path field.

    Returns:
        Dict: load_example()'s return shape for loader == "load_example";
        load_pooled_calib_memory()'s return shape (Dict[str,
        PooledDatasetMemory]) for loader == "load_pooled_calib_memory" --
        one dataset or many alike; load_pooled_calib_disk()'s return shape
        (Dict[str, PooledDatasetDisk]) for loader == "load_pooled_calib_disk".
        The deprecated load_pooled_cbss_* names still dispatch, with a FutureWarning.

    Raises:
        ValueError: If data_config["loader"] is not a known loader name.
    """
    loader = data_config["loader"]
    if loader in _LEGACY_LOADERS:
        _warn_legacy_loader(loader)
        loader = _LEGACY_LOADERS[loader]
    if loader == "load_example":
        root = Path(data_config.get("root", "."))
        path_gt = data_config.get("path_gt")
        data = load_example(
            str(root / data_config["path_emg"]),
            str(root / data_config["path_decomp"]),
            data_config["preprocess"],
            path_gt=str(root / path_gt) if path_gt is not None else None,
        )
    elif loader == "load_pooled_calib_memory":
        data = load_pooled_calib_memory(data_config)
    elif loader == "load_pooled_calib_disk":
        data = load_pooled_calib_disk(data_config)
    else:
        raise ValueError(f"Unknown data loader: {loader}")
    return data
