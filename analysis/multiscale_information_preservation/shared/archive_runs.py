"""Resolve archived run directories by descriptive name.

The job-numbered directories of the archived analysis are listed once, in config/archive_runs.json. Scripts that replay
or verify archived evidence look runs up here instead of embedding job numbers in their own paths. New runs never use
these paths for output; they write to local/results/<experiment>/.
"""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ANALYSIS = "analysis/multiscale_information_preservation"
RUNS = json.loads((PROJECT / "config/archive_runs.json").read_text())["runs"]


def job(name):
    """Recorded job number of an archived run (provenance only)."""
    return RUNS[name]["job"]


def relpath(name, within=None):
    """Path of an archived run relative to its base; with within=ANALYSIS, relative to the analysis folder."""
    p = RUNS[name]["path"]
    if within:
        prefix = within.rstrip("/") + "/"
        if not p.startswith(prefix):
            raise ValueError(f"{name} is not inside {within}")
        p = p[len(prefix):]
    return p


def path(name, root):
    """Absolute path of an archived run under the given archive (or historical-results) root."""
    return Path(root) / RUNS[name]["path"]
