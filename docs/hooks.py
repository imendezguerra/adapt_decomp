"""MkDocs hooks: add the notebooks that live outside docs/ to the site, and fill in the
benchmark's values.

The notebooks stay where they are run (benchmarks/fdsi/, notebooks/), and are rendered from their
stored outputs by mkdocs-jupyter, which converts every notebook in the files collection;
on_files runs first so that collection already holds them.

A page quotes a benchmark value as {{ fdsi.<name> }}, which on_page_markdown replaces with the
value in benchmarks/fdsi/results/ (names in docs_values, benchmarks/fdsi/report.py).
"""

import re
import sys
from functools import cache
from pathlib import Path
from typing import Any, Dict

from mkdocs.plugins import event_priority
from mkdocs.structure.files import File, Files

REPO_ROOT = Path(__file__).resolve().parents[1]

# Notebooks in the repository, each published at its own repository path
EXTERNAL_NOTEBOOKS = (
    "benchmarks/fdsi/0_dataset.ipynb",
    "benchmarks/fdsi/1_calibrate.ipynb",
    "benchmarks/fdsi/2_search.ipynb",
    "benchmarks/fdsi/3_apply.ipynb",
    "benchmarks/fdsi/4_results.ipynb",
    "notebooks/original_tutorial/adaptive_emg_decomp_dyn_example.ipynb",
)


@event_priority(100)
def on_files(files: Files, config: Any) -> Files:
    """Add EXTERNAL_NOTEBOOKS to the site's files before the plugins see them.

    Args:
        files (Files): The files MkDocs found in docs/.
        config (Any): The MkDocs config.

    Returns:
        Files: files, plus one File per external notebook, read from the repository root.
    """
    for path in EXTERNAL_NOTEBOOKS:
        files.append(
            File(
                path,
                src_dir=str(REPO_ROOT),
                dest_dir=config["site_dir"],
                use_directory_urls=config["use_directory_urls"],
            )
        )
    return files


@cache
def _docs_values() -> Dict[str, str]:
    """The latest benchmark version's values, by placeholder name."""
    sys.path.insert(0, str(REPO_ROOT))  # benchmarks/ is not part of the installed package
    from benchmarks.fdsi import report

    return report.docs_values(report.latest_version())


def on_page_markdown(markdown: str, page: Any, **kwargs: Any) -> str:
    """Replace every {{ fdsi.<name> }} of a page with its value.

    Args:
        markdown (str): The page's Markdown.
        page (Any): The MkDocs page.
        **kwargs (Any): The other arguments of the MkDocs event, unused.

    Returns:
        str: The Markdown with the values filled in.

    Raises:
        ValueError: If a placeholder names no value.
    """

    def fill(match: re.Match) -> str:
        if match[1] not in _docs_values():
            raise ValueError(
                f"{page.file.src_uri}: unknown value {match[0]}, expected one of "
                f"{sorted(_docs_values())}"
            )
        return _docs_values()[match[1]]

    return re.sub(r"\{\{\s*(fdsi\.[\w.]+)\s*\}\}", fill, markdown)
