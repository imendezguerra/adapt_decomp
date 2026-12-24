"""The FDSI benchmark's published results (benchmarks/fdsi/results/<version>/) and config:
every version the notebooks read is complete and labelled."""

import pandas as pd
import pytest

from adapt_decomp.utils.provenance import get_commit
from benchmarks.fdsi import pipeline, report

VERSIONS = sorted(p.name for p in report.RESULTS_ROOT.iterdir() if p.is_dir())
UNIT_COLUMNS = {
    "branch",
    "recording",
    "sub",
    "condition",
    "snr",
    "unit",
    "gt_unit",
    "roa_full",
    "sil",
}


@pytest.mark.parametrize("version", VERSIONS)
def test_every_version_has_labelled_per_unit_results(version):
    results = report.load_results(version)

    units = results["units"]
    assert UNIT_COLUMNS <= set(units.columns)
    assert set(units["branch"]) <= set(results["labels"])  # every config has a label
    assert units["config"].notna().all()
    assert units["roa_full"].between(0, 1).all()
    assert len(units.drop_duplicates(["branch", "recording", "unit"])) == len(units)
    configs = report.RESULTS_ROOT / version / "configs"
    assert {p.stem for p in configs.glob("*.yaml")} >= set(units["branch"]) - {"fixed"}


def test_the_config_labels_its_branches_and_names_existing_results():
    cfg = pipeline.load_config()
    assert cfg["previous"] in VERSIONS
    if cfg["version"] not in VERSIONS:  # between a version bump and its collect
        pytest.skip(f"{cfg['version']} results not collected yet")
    labels = report.load_results(cfg["version"])["labels"]
    assert labels == {
        branch: pipeline.config_label(cfg, branch) for branch in pipeline.branches(cfg)
    }
    trials = pd.read_csv(report.RESULTS_ROOT / cfg["version"] / "trials.csv")
    assert (trials.groupby("search")["chosen"].sum() == 1).all()  # one chosen trial per search
    assert set(trials["search"]) == set(cfg["searches"])


@pytest.mark.parametrize("method", ["cbss", "scd"])
def test_calib_config_builds_the_chosen_method_with_the_shared_fields(method):
    if method == "scd":
        pytest.importorskip("scd")  # the scd extra
    cfg = pipeline.load_config()
    cfg["calibration"]["method"] = method
    config = pipeline.calib_config(cfg)
    assert config.method == method
    assert config.ext_fact == cfg["calibration"]["calib_config"]["ext_fact"]
    assert pipeline.calibration_path(cfg, pipeline.recordings(cfg)[0]).name.endswith(
        f"_{method}.h5"
    )


def test_the_benchmark_reads_the_commit_as_the_run_records_do():
    """benchmarks/fdsi/pipeline.py's run.yaml and every saved result share get_commit."""
    assert pipeline.get_commit is get_commit
