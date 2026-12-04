"""Path handling shared by the whole project.

Rules:
- Relative paths used inside the library (defaults such as
  ``data/metadata/dataset_metadata.csv`` and paths stored in metadata CSVs) are relative to
  the project root, not to the current working directory, so commands work from anywhere.
- Paths may be written with ``/`` or ``\\``; both work on Windows and Linux.
- Paths stored in files are written as project-relative POSIX paths (``data/processed/...``).
- Nothing may be written under the frozen thesis results folder
  ``outputs/experiments/fr_sarl_v1/``; every writer calls :func:`prepare_output_file` or
  :func:`prepare_output_dir`, which raise :class:`FrozenResultsError` for such paths.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

FROZEN_RESULTS_DIR: Path = PROJECT_ROOT / "outputs" / "experiments" / "fr_sarl_v1"


class FrozenResultsError(PermissionError):
    """Raised when code tries to write inside the frozen thesis results folder."""


def resolve_path(path: str | os.PathLike[str]) -> Path:
    """Return an absolute path; relative paths are taken from the project root.

    Backslashes are treated as separators, so Windows-style paths stored in older
    metadata files also work on Linux.
    """
    text = os.fspath(path).replace("\\", "/")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def to_project_relative_posix(path: str | os.PathLike[str]) -> str:
    """Return ``path`` as a POSIX string relative to the project root when it lies inside it,
    otherwise as an absolute POSIX string. Used for paths stored in files."""
    absolute = resolve_path(path)
    try:
        return absolute.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return absolute.as_posix()


def is_frozen_path(path: str | os.PathLike[str]) -> bool:
    """True if ``path`` is the frozen results folder or anything inside it."""
    absolute = os.path.normcase(str(resolve_path(path)))
    frozen = os.path.normcase(str(FROZEN_RESULTS_DIR.resolve()))
    return absolute == frozen or absolute.startswith(frozen + os.sep)


def ensure_writable(path: str | os.PathLike[str]) -> Path:
    """Resolve ``path`` and refuse it if it points into the frozen thesis results."""
    absolute = resolve_path(path)
    if is_frozen_path(absolute):
        raise FrozenResultsError(
            f"Refusing to write {absolute}: outputs/experiments/fr_sarl_v1/ holds the frozen "
            "thesis results and must not change. Write new results to a separate folder "
            "labelled post-thesis, for example outputs/post-thesis/."
        )
    return absolute


def prepare_output_file(path: str | os.PathLike[str]) -> Path:
    """Check that ``path`` may be written, create its parent folder, return the absolute path."""
    absolute = ensure_writable(path)
    absolute.parent.mkdir(parents=True, exist_ok=True)
    return absolute


def prepare_output_dir(path: str | os.PathLike[str]) -> Path:
    """Check that folder ``path`` may be written, create it, return the absolute path."""
    absolute = ensure_writable(path)
    absolute.mkdir(parents=True, exist_ok=True)
    return absolute
