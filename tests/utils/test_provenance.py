"""Tests for utils/provenance.py: the run record saved with every result."""

import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from adapt_decomp import __version__
from adapt_decomp.utils import provenance


@pytest.fixture(autouse=True)
def uncached(monkeypatch):
    """No build variables, and nothing cached by or left for other tests."""
    cached = (provenance.get_commit, provenance.get_system, provenance.get_packages)
    for variable in (provenance.COMMIT_VARIABLE, provenance.IMAGE_VARIABLE):
        monkeypatch.delenv(variable, raising=False)
    for function in cached:
        function.cache_clear()
    yield
    for function in cached:
        function.cache_clear()


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A package folder in a new git repository, not committed yet; returns a git runner."""
    if shutil.which("git") is None:
        pytest.skip("needs git")

    def git(*args):
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        command = ["git", *identity, "-c", "commit.gpgsign=false", *args]
        subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)

    module = tmp_path / "pkg" / "utils" / "provenance.py"
    module.parent.mkdir(parents=True)
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "other.txt").write_text("")
    git("init")
    git("add", "other.txt")
    git("commit", "-m", "another project's commit")
    monkeypatch.setattr(provenance, "__file__", str(module))
    return git


def test_run_record_describes_the_run_and_survives_yaml():
    started = datetime.now(timezone.utc) - timedelta(seconds=5)
    run = provenance.get_run_record("adaptation", started, "cpu", (100, 8))

    assert run["kind"] == "adaptation" and run["runtime_s"] >= 5
    assert run["input"] == {"file": None, "shape": [100, 8]}
    assert run["code"]["version"] == __version__ and run["code"]["container"] is None
    assert set(run["system"]) == {"os", "cpu", "gpu", "ram_gb", "device"}
    assert run["system"]["device"] == "cpu" and run["system"]["ram_gb"] > 0
    assert {"python", "torch", "numpy"} <= set(run["packages"])
    assert yaml.safe_load(yaml.safe_dump(run)) == run


def test_build_variables_give_the_commit_and_image(monkeypatch):
    monkeypatch.setenv(provenance.COMMIT_VARIABLE, "abc123")
    monkeypatch.setenv(provenance.IMAGE_VARIABLE, "adapt-decomp:dev")
    code = provenance.get_run_record("calibration", datetime.now(timezone.utc))["code"]
    assert code["commit"] == "abc123" and code["container"] == "adapt-decomp:dev"


def test_commit_is_none_when_git_does_not_track_the_package(package):
    assert provenance.get_commit() is None


def test_commit_is_dirty_only_for_changes_to_tracked_files(package, tmp_path):
    package("add", "pkg")
    package("commit", "-m", "package")
    (tmp_path / "untracked.txt").write_text("")
    commit = provenance.get_commit()
    assert len(commit) == 40

    (tmp_path / "other.txt").write_text("changed")
    provenance.get_commit.cache_clear()
    assert provenance.get_commit() == f"{commit}-dirty"


def test_packages_are_the_declared_dependencies_without_tooling(monkeypatch):
    declared = ["numpy<2.0.0,>=1.26", 'h5py>=3; extra == "scd"', 'pytest>=8.0; extra == "dev"']
    declared.append("not-installed>=1")
    monkeypatch.setattr(provenance.metadata, "requires", lambda name: declared)
    assert list(provenance.get_packages()) == ["python", "numpy", "h5py"]


def test_packages_without_installed_metadata_give_python_only(monkeypatch):
    def not_installed(name):
        raise provenance.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(provenance.metadata, "requires", not_installed)
    assert list(provenance.get_packages()) == ["python"]


def test_missing_system_commands_give_none(monkeypatch):
    monkeypatch.setattr(provenance, "_read_command", lambda *args: None)
    monkeypatch.setattr(provenance.torch.backends.mps, "is_available", lambda: False)
    assert provenance.get_commit() is None
    assert provenance.get_system()["gpu"] is None


@pytest.mark.parametrize(
    "argv, expected",
    [
        (
            ["/env/bin/adapt-decomp", "decompose", "my emg.npz"],
            "adapt-decomp decompose 'my emg.npz'",
        ),
        (["script.py", "x"], None),
    ],
)
def test_command_is_recorded_for_the_cli_only(monkeypatch, argv, expected):
    monkeypatch.setattr(sys, "argv", argv)
    assert provenance.get_command() == expected
