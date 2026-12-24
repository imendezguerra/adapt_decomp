"""Run records: the code, machine and package versions behind a saved result."""

import os
import platform
import re
import shlex
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

import psutil
import torch

from adapt_decomp import __version__

RunKind = Literal["calibration", "application", "adaptation", "search"]

# Set when the container image is built (see the Dockerfile)
COMMIT_VARIABLE = "ADAPT_DECOMP_COMMIT"
IMAGE_VARIABLE = "ADAPT_DECOMP_IMAGE"

# Extras of pyproject.toml that can't affect a result
TOOLING_EXTRAS = ("dev", "docs")


def _read_command(command: List[str], cwd: Optional[Path] = None) -> Optional[str]:
    """A command's output, or None if it fails, is missing or takes over 10 s."""
    try:
        return subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


@lru_cache(maxsize=1)
def get_commit() -> Optional[str]:
    """Get the commit this package runs from, read once per process.

    Returns:
        Optional[str]: ADAPT_DECOMP_COMMIT when set, else the git commit of the package's
        repository, with "-dirty" when tracked files have uncommitted changes. None when
        git doesn't track the package (e.g. a pip install).
    """
    if os.environ.get(COMMIT_VARIABLE):
        return os.environ[COMMIT_VARIABLE]

    # Skip a repository that merely contains the environment the package is installed in
    folder = Path(__file__).resolve().parents[1]
    if not _read_command(["git", "ls-files", "__init__.py"], folder):
        return None
    commit = _read_command(["git", "rev-parse", "HEAD"], folder)
    changes = _read_command(["git", "status", "--porcelain", "--untracked-files=no"], folder)
    return f"{commit}-dirty" if commit and changes else commit


def get_command() -> Optional[str]:
    """Get the adapt-decomp command line this process runs.

    Returns:
        Optional[str]: The command as typed, or None for a script, notebook or worker process.
    """
    if Path(sys.argv[0]).stem != "adapt-decomp":
        return None
    return shlex.join(["adapt-decomp", *sys.argv[1:]])


def _get_cpu_model() -> Optional[str]:
    """The CPU's name, or None where the system doesn't give it (e.g. ARM containers)."""
    if platform.system() == "Darwin":
        return _read_command(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        lines = []
    names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
    return names[0] if names else platform.processor() or None


def _get_gpu() -> Optional[Union[str, List[str]]]:
    """Each NVIDIA GPU's name and memory, or the Apple chip when MPS is available."""
    if torch.backends.mps.is_available():
        return _get_cpu_model()
    # nvidia-smi rather than torch.cuda, which would initialise CUDA in a CPU run
    gpus = _read_command(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    return gpus.splitlines() if gpus else None


@lru_cache(maxsize=1)
def get_system() -> Dict[str, Any]:
    """Describe the machine, read once per process. In a container, what the container sees.

    Returns:
        Dict[str, Any]: "os", "cpu" ("model", physical "cores" and logical "threads"), "gpu"
        and "ram_gb"; None for anything that can't be read.
    """
    return {
        "os": platform.platform(),
        "cpu": {
            "model": _get_cpu_model(),
            "cores": psutil.cpu_count(logical=False),
            "threads": psutil.cpu_count(),
        },
        "gpu": _get_gpu(),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
    }


@lru_cache(maxsize=1)
def get_packages() -> Dict[str, str]:
    """Get the installed versions of Python and this package's dependencies, read once per process.

    The dependencies are pyproject.toml's, as stored when the package was installed, with
    every extra but TOOLING_EXTRAS.

    Returns:
        Dict[str, str]: Name -> version, without the packages that aren't installed.
    """
    versions = {"python": platform.python_version()}
    try:
        requirements = metadata.requires("adapt-decomp") or []
    except metadata.PackageNotFoundError:  # run from a source folder, not installed
        requirements = []
    for requirement in requirements:
        extra = re.search(r"extra == ['\"](.+?)['\"]", requirement)
        if extra and extra[1] in TOOLING_EXTRAS:
            continue
        name = re.match(r"[\w.-]+", requirement)[0]
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def get_run_record(
    kind: RunKind,
    started: datetime,
    device: Optional[str] = None,
    shape: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Describe a run that ends now, as plain values that can be written to YAML.

    Args:
        kind (RunKind): What ran.
        started (datetime): When it started, with a time zone.
        device (Optional[str], optional): The torch device it used. Defaults to None.
        shape (Optional[Sequence[int]], optional): Shape of the input EMG,
            (samples, channels). Defaults to None.

    Returns:
        Dict[str, Any]: "kind", "started" (UTC), "runtime_s", "command", "input" ("file", for
        the caller to fill in, and "shape"), "code" ("version", "commit" and "container"),
        "system" (get_system(), and "device") and "packages".
    """
    return {
        "kind": kind,
        "started": started.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "runtime_s": round((datetime.now(timezone.utc) - started).total_seconds(), 3),
        "command": get_command(),
        "input": {"file": None, "shape": None if shape is None else [int(n) for n in shape]},
        "code": {
            "version": __version__,
            "commit": get_commit(),
            "container": os.environ.get(IMAGE_VARIABLE) or None,
        },
        "system": {**deepcopy(get_system()), "device": None if device is None else str(device)},
        "packages": dict(get_packages()),
    }
