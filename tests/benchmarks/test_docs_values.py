"""The values quoted where the docs build cannot fill them in (README.md and CHANGELOG.md, also
read on GitHub and PyPI) match the benchmark's results and the notebooks' stored outputs."""

import json
import re
from pathlib import Path

from benchmarks.fdsi import report

REPO_ROOT = Path(__file__).resolve().parents[2]
TUTORIAL = "notebooks/original_tutorial/adaptive_emg_decomp_dyn_example.ipynb"


def _stored_text(notebook: str) -> str:
    """The text outputs stored in a notebook, given by its repository path."""
    cells = json.loads((REPO_ROOT / notebook).read_text(encoding="utf-8"))["cells"]
    outputs = [output for cell in cells for output in cell.get("outputs", [])]
    return "\n".join(
        "".join(out.get("text") or out.get("data", {}).get("text/plain", "")) for out in outputs
    )


def _words(path: str) -> str:
    """A text file's content on one line."""
    return " ".join((REPO_ROOT / path).read_text(encoding="utf-8").split())


def test_docs_values_match_the_results_notebook():
    version = report.latest_version()
    values = report.docs_values(version)
    stored = _stored_text("benchmarks/fdsi/4_results.ipynb")
    assert f"{version}: " in stored
    for branch, label in report.load_results(version)["labels"].items():
        row = re.search(rf"^{re.escape(label)} +(\d+) +(\S+) +(\S+) +(\S+)", stored, re.M)
        n_units, mean, median, std = row.groups()
        assert values["fdsi.n_units"] == n_units
        assert values[f"fdsi.roa.{branch}"] == f"{mean} ± {std} ({median})"


def test_readme_batch_time_matches_the_tutorial():
    # The tutorial's first timings: without adaptation, then with it
    times = re.findall(r"total_time_ms: ([\d.]+) ± ([\d.]+) ms", _stored_text(TUTORIAL))
    mean, std = (float(value) for value in times[1])
    assert f"takes {mean:.2f} ± {std:.2f} ms on a CPU" in _words("README.md")


def test_changelog_scores_match_the_results():
    before, after = (report.load_results(version)["units"] for version in ("v1.0.0", "v2.0.0"))
    before = before[before["config"] == "Pareto min-sv"]
    keys = ["recording", "gt_unit"]
    paired = before.merge(after[after["branch"] == "sv_mean"], on=keys, suffixes=("_1", "_2"))
    scores = [report.format_summary(paired[f"{report.ROA_PCT}_{i}"]) for i in (1, 2)]
    changelog = _words("CHANGELOG.md")
    assert f"{scores[1]} %, against {scores[0]} %" in changelog
    assert f"over the {len(paired)} units" in changelog
