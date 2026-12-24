"""Tests for decomposition/result.py: DecompositionResult (alias CBSSResult) save/load,
subset and to_adapt_tensors()."""

import pickle

import h5py
import numpy as np
import pytest
import torch
import yaml

from adapt_decomp import __version__
from adapt_decomp.cbss.config import CBSSConfig
from adapt_decomp.cbss.data_structure import CBSSResult
from adapt_decomp.decomposition import DecompositionResult
from adapt_decomp.utils import read_h5, write_h5


def _make_result(
    n_mu: int = 3, T: int = 20, D: int = 6, C: int = 2, ext_fact: int = 2
) -> CBSSResult:
    """Small, valid CBSSResult for to_adapt_tensors() tests -- emg set (required),
    timestamps set (enables .fs, unused here but cheap to include)."""
    spikes = np.zeros((T, n_mu), dtype=np.int32)
    spikes[::5] = 1
    return CBSSResult(
        sources=np.random.randn(T, n_mu).astype(np.float32),
        spikes=spikes,
        spikes_dict={i: np.where(spikes[:, i])[0] for i in range(n_mu)},
        sep_vectors=np.random.randn(D, n_mu).astype(np.float32),
        whitening=np.eye(D, dtype=np.float32),
        extension_mean=np.zeros((1, D), dtype=np.float32),
        spikes_centr=np.ones(n_mu, dtype=np.float32),
        base_centr=np.zeros(n_mu, dtype=np.float32),
        sil=np.full(n_mu, 0.9, dtype=np.float32),
        cov_isi=np.full(n_mu, 0.1, dtype=np.float32),
        ext_fact=ext_fact,
        emg=np.random.randn(T, C).astype(np.float32),
        timestamps=np.arange(T, dtype=np.float64) / 2048.0,
    )


def test_to_adapt_tensors_transposes_sep_vectors_and_matches_shapes():
    """to_adapt_tensors() should reshape sep_vectors from [dim, n_mu] (this
    class's own storage convention) to [n_mu, dim] (AdaptDecomp/optimize's),
    and leave every other field's shape unchanged, as float32 tensors."""
    n_mu, T, D, C = 3, 20, 6, 2
    result = _make_result(n_mu=n_mu, T=T, D=D, C=C)

    tensors = result.to_adapt_tensors()

    assert tensors["sep_vectors"].shape == (n_mu, D)
    np.testing.assert_allclose(tensors["sep_vectors"].numpy(), result.sep_vectors.T)
    assert tensors["whitening"].shape == (D, D)
    assert tensors["emg_calib"].shape == (T, C)
    assert tensors["sources_calib"].shape == (T, n_mu)
    assert tensors["spikes_calib"].shape == (T, n_mu)
    assert tensors["pca_components"] is None
    assert tensors["pca_mean"] is None
    for t in tensors.values():
        if t is not None:
            assert t.dtype == torch.float32


def test_to_adapt_tensors_raises_if_emg_not_set():
    """to_adapt_tensors() needs calibration EMG to build emg_calib -- same
    requirement AdaptDecomp.from_calibration() enforces for the same reason."""
    result = _make_result()
    result.emg = None
    with pytest.raises(ValueError, match="emg"):
        result.to_adapt_tensors()


def test_to_dict_omits_none_fields():
    """to_dict() should include every required field plus only the optional
    fields that are actually set -- pnr/dr/muaps/gt_matched_indices/roa stay
    unset on a plain CBSS.decompose() result, so they should be absent."""
    result = _make_result()

    d = result.to_dict()

    for key in (
        "sources",
        "spikes",
        "spikes_dict",
        "sil",
        "cov_isi",
        "sep_vectors",
        "whitening",
        "extension_mean",
        "spikes_centr",
        "base_centr",
        "ext_fact",
        "emg",
        "timestamps",
    ):
        assert key in d
    for key in ("pca_components", "pca_mean", "pnr", "dr", "muaps", "gt_matched_indices", "roa"):
        assert key not in d


def test_dict_style_access_mirrors_to_dict():
    """__getitem__/__contains__/get() should delegate to to_dict(), so a field
    is only "in" the result once it has actually been set."""
    result = _make_result()

    assert result["sources"] is result.sources
    assert "roa" not in result
    assert result.get("roa") is None
    assert result.get("roa", "default") == "default"
    with pytest.raises(KeyError):
        result["roa"]

    result.roa = np.full(3, 0.95, dtype=np.float32)

    assert "roa" in result
    assert result["roa"] is result.roa
    assert result.get("roa") is result.roa


def test_cbss_result_save_load_roundtrip(tmp_path):
    """CBSSResult.save()/.load() should round-trip fields and the embedded config via HDF5."""
    n_mu, T, D = 2, 20, 4
    spikes = np.zeros((T, n_mu), dtype=np.int32)
    spikes[::5] = 1
    result = CBSSResult(
        sources=np.random.randn(T, n_mu).astype(np.float32),
        spikes=spikes,
        spikes_dict={0: np.array([0, 5]), 1: np.array([1, 6])},
        sep_vectors=np.random.randn(D, n_mu).astype(np.float32),
        whitening=np.eye(D, dtype=np.float32),
        extension_mean=np.zeros((1, D), dtype=np.float32),
        spikes_centr=np.ones(n_mu, dtype=np.float32),
        base_centr=np.zeros(n_mu, dtype=np.float32),
        sil=np.full(n_mu, 0.9, dtype=np.float32),
        cov_isi=np.full(n_mu, 0.1, dtype=np.float32),
        ext_fact=2,
        config=CBSSConfig(
            ext_fact=2,
            ch_map=np.arange(4).reshape(2, 2),
            selection="supervised",
            selection_kwargs={"gt_spikes": np.ones((T, 2)), "roa_th": 0.9},
        ),
    )

    path = tmp_path / "cbss_result.h5"
    result.save(path)
    loaded = CBSSResult.load(path)

    assert isinstance(loaded, CBSSResult)
    np.testing.assert_array_equal(loaded.sources, result.sources)
    np.testing.assert_array_equal(loaded.spikes, result.spikes)
    assert loaded.ext_fact == result.ext_fact
    assert loaded.spikes_dict.keys() == result.spikes_dict.keys()
    np.testing.assert_array_equal(loaded.spikes_dict[1], result.spikes_dict[1])
    assert loaded.pnr is None
    assert loaded.config.to_dict() == result.config.to_dict()
    with h5py.File(path) as f:
        assert f.attrs["package_version"] == __version__


def test_cbss_result_load_rejects_wrong_type(tmp_path):
    """CBSSResult.load() must raise ValueError if the file holds a different result."""
    path = tmp_path / "not_a_result.h5"
    write_h5(path, {"sources": np.zeros(2)}, {"format": "AdaptationResult"})

    with pytest.raises(ValueError, match="DecompositionResult"):
        CBSSResult.load(path)


def test_cbss_result_load_reads_legacy_pickle_with_deprecation_warning(tmp_path):
    """A pickled CBSSResult still loads, warning, with no embedded config."""
    result = _make_result()
    del result.__dict__["config"]  # simulate an instance pickled before config existed
    path = tmp_path / "legacy_result.pkl"
    with open(path, "wb") as f:
        pickle.dump(result, f)

    with pytest.warns(DeprecationWarning, match="legacy pickle"):
        loaded = CBSSResult.load(path)

    np.testing.assert_array_equal(loaded.sources, result.sources)
    assert loaded.config is None


def test_load_reads_files_saved_under_the_cbss_result_format(tmp_path):
    """Files saved before the rename carry format="CBSSResult" and no config method;
    they still load, with a CBSSConfig."""
    result = _make_result()
    result.config = CBSSConfig(ext_fact=2)
    data = result.to_dict()
    config = {k: v for k, v in result.config.to_dict().items() if k != "method"}
    path = tmp_path / "legacy.h5"
    write_h5(path, data, {"format": "CBSSResult", "config": yaml.safe_dump(config)})

    loaded = DecompositionResult.load(path)

    np.testing.assert_array_equal(loaded.sources, result.sources)
    assert type(loaded.config) is CBSSConfig


def test_native_fields_roundtrip_and_follow_subset(tmp_path):
    """The native fields and contrast_exp are saved, loaded and sliced per unit."""
    result = _make_result(n_mu=3)
    result.sep_vectors_native = np.random.randn(*result.sep_vectors.shape).astype(np.float32)
    result.sources_native = np.random.randn(*result.sources.shape).astype(np.float32)
    result.spikes_dict_native = {i: np.array([i, i + 5]) for i in range(3)}
    result.native_roa = np.array([1.0, 0.5, 0.9], dtype=np.float32)
    result.contrast_exp = np.array([2.5, 3.0, 4.0], dtype=np.float32)

    path = tmp_path / "native.h5"
    result.save(path)
    loaded = DecompositionResult.load(path)
    np.testing.assert_array_equal(loaded.sep_vectors_native, result.sep_vectors_native)
    np.testing.assert_array_equal(loaded.sources_native, result.sources_native)
    assert set(loaded.spikes_dict_native) == {0, 1, 2}

    kept = loaded.select_unsupervised(native_roa_th=0.8)
    np.testing.assert_allclose(kept.native_roa, [1.0, 0.9])
    np.testing.assert_array_equal(kept.sources_native, result.sources_native[:, [0, 2]])
    np.testing.assert_array_equal(kept.sep_vectors_native, result.sep_vectors_native[:, [0, 2]])
    np.testing.assert_array_equal(kept.spikes_dict_native[1], [2, 7])
    np.testing.assert_allclose(kept.contrast_exp, [2.5, 4.0])


def test_method_specific_fields_default_to_none():
    """A result built without them keeps the native fields and contrast_exp None."""
    result = _make_result()
    assert result.contrast_exp is None
    assert result.native_roa is None
    assert result.sep_vectors_native is None
    assert result.subset(np.array([True, False, True])).contrast_exp is None


def test_run_record_follows_subset_and_every_save(tmp_path):
    """A re-saved result keeps the record of the run that made it, not of the save."""
    result = _make_result()
    result.run = {"kind": "calibration", "system": {"os": "another machine"}}
    result.subset(np.array([0, 2])).save(tmp_path / "first.h5")
    DecompositionResult.load(tmp_path / "first.h5").save(tmp_path / "second.h5")
    assert DecompositionResult.load(tmp_path / "second.h5").run == result.run
    assert "run" not in result.to_dict()


def test_files_without_a_run_record_still_load(tmp_path):
    _make_result().save(tmp_path / "older.h5")
    assert DecompositionResult.load(tmp_path / "older.h5").run is None


def test_write_h5_compresses_without_changing_values(tmp_path):
    data = {
        "spikes": np.zeros((5000, 4), dtype=np.int32),
        "sources": np.random.randn(50, 4).astype(np.float32),
        "empty": np.zeros((0, 4), dtype=np.float32),
        "scalar": np.float32(1.5),
    }
    write_h5(tmp_path / "data.h5", data, {})
    loaded, _ = read_h5(tmp_path / "data.h5")
    for key, value in data.items():
        np.testing.assert_array_equal(loaded[key], value)
        assert loaded[key].dtype == value.dtype
    assert (tmp_path / "data.h5").stat().st_size < data["spikes"].nbytes / 2
