"""Shared helper for the Trackio importers (dashboard/import_*.py).

Each importer reads committed files of one paper folder and returns a list of RunSpec objects:
a run name, a config (for filtering in the dashboard) and its points (step -> {metric: value}).
`log_project` writes them to Trackio's local storage with explicit steps, through the public
API (`trackio.init`, `trackio.log(..., step=...)`, `trackio.finish`).

Rules kept here:
- Only files tracked by git and unchanged since their last commit are read (`source`);
  every run config names its source files and that commit (`source`, `source_commit`).
- Nothing personal goes into the storage: provenance recording is off (no _Code,
  _Environment, _Job), the Hub is offline while logging (no _Username from `whoami`),
  system metrics and console capture are off. check_dashboard.py scans the configs for
  absolute paths, the local user name and host name.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
from dataclasses import dataclass, field

DASHBOARD = pathlib.Path(__file__).resolve().parent
REPO = DASHBOARD.parent
DEFAULT_TRACKIO_DIR = DASHBOARD / "local" / "trackio"  # gitignored (`local/`)


def setup_env(trackio_dir: str | os.PathLike | None = None) -> pathlib.Path:
    """Set Trackio's environment. Must run before `import trackio` (TRACKIO_DIR is read at import)."""
    if "trackio" in sys.modules:
        raise RuntimeError("setup_env() must be called before trackio is imported")
    path = pathlib.Path(trackio_dir or os.environ.get("TRACKIO_DIR") or DEFAULT_TRACKIO_DIR).resolve()
    path.mkdir(parents=True, exist_ok=True)
    os.environ["TRACKIO_DIR"] = str(path)
    os.environ["TRACKIO_RECORD_PROVENANCE"] = "0"
    os.environ["TRACKIO_CAPTURE_CONSOLE"] = "0"
    os.environ["TRACKIO_STORAGE_MODE"] = "sqlite"
    os.environ["HF_HUB_OFFLINE"] = "1"
    for var in ("TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL", "TRACKIO_BUCKET_ID", "TRACKIO_DATASET_ID"):
        os.environ.pop(var, None)
    return path


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


class Sources:
    """Collects the committed files one run reads; refuses untracked or modified files."""

    def __init__(self) -> None:
        self.paths: list[str] = []

    def use(self, rel: str) -> pathlib.Path:
        if rel not in self.paths:
            if not git("ls-files", "--", rel):
                raise SystemExit(f"not tracked by git: {rel}")
            if git("status", "--porcelain", "--", rel):
                raise SystemExit(f"modified since its last commit: {rel}")
            self.paths.append(rel)
        return REPO / rel

    def config(self, extra: list[str] | None = None) -> dict:
        """`source`: '; '-joined repo paths (plus `extra`, e.g. pinned Hub files); `source_commit`:
        the latest commit that touched any of the git files (each is unchanged since)."""
        commits = [git("log", "-1", "--format=%H", "--", p) for p in self.paths]
        latest = max(commits, key=lambda c: int(git("log", "-1", "--format=%ct", c))) if commits else ""
        return {"source": "; ".join(self.paths + list(extra or [])), "source_commit": latest[:12]}


@dataclass
class RunSpec:
    name: str
    config: dict
    group: str | None = None
    points: dict[int, dict[str, float]] = field(default_factory=dict)

    def add(self, step: int, metric: str, value: float) -> None:
        step = int(step)
        slot = self.points.setdefault(step, {})
        if metric in slot:
            raise ValueError(f"{self.name}: {metric} logged twice at step {step}")
        slot[metric] = float(value)

    def n_values(self) -> int:
        return sum(len(m) for m in self.points.values())


def log_project(project: str, runs: list[RunSpec], command: str, fresh: bool = True) -> dict:
    """Write `runs` to Trackio's local storage as project `project`. With `fresh`, the project is
    deleted first, so a rerun replaces it instead of adding duplicate runs. `command` replaces the
    launch command Trackio records in `_Command` (the real one may hold local paths)."""
    import trackio  # after setup_env()

    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"{project}: duplicate run names")
    if fresh and trackio.SQLiteStorage.get_project_db_path(project).exists():
        trackio.delete_project(project, force=True)
    for r in reversed(runs):  # the dashboard lists the newest run first: runs[0] ends up on top
        run = trackio.init(project=project, name=r.name, group=r.group, config=r.config,
                           auto_log_gpu=False, auto_log_cpu=False, capture_console=False, embed=False)
        run.config["_Command"] = command  # before the first log, which writes the config
        for step in sorted(r.points):
            trackio.log(dict(r.points[step]), step=step)
        trackio.finish()
    return {"project": project, "runs": len(runs), "values": sum(r.n_values() for r in runs),
            "steps": sum(len(r.points) for r in runs)}
