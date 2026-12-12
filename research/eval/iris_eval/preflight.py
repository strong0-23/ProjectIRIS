"""Start-up check for the ``eval/*.py`` wrappers: does *this* Python have the harness's packages?

On Windows the ``py`` launcher, ``python`` and ``python3`` can be different interpreters, so a
``pip install`` can land in one Python while a script runs in another (WO-006, DECISIONS E19).
Each wrapper that needs third-party packages calls :func:`require` before it imports the harness.
When a package is missing it prints which Python is running, its version and the install command
for that same Python, and exits with :data:`EXIT_MISSING`; no traceback.

Standard library only: it runs before anything is installed. Presence is checked with
``importlib.util.find_spec`` (nothing is imported here).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

EXIT_MISSING = 4
REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"
# Import name -> the name pip installs, where they differ.
DISTRIBUTIONS = {"PIL": "Pillow"}


def missing(modules: tuple[str, ...] | list[str]) -> list[str]:
    """The import names in ``modules`` that this interpreter cannot find, in the order given."""
    out = []
    for name in modules:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):  # a broken or half-removed install counts as missing
            found = False
        if not found:
            out.append(name)
    return out


def _quoted(path: str) -> str:
    return f'"{path}"' if any(c.isspace() for c in path) else path


def install_command(requirements: Path = REQUIREMENTS, cwd: Path | None = None,
                    executable: str | None = None) -> str:
    """The pip command that installs ``requirements`` into the running interpreter.

    The requirements path is relative when it lies under ``cwd`` (the current folder), as when
    the command runs from the repository root, else absolute.
    """
    exe = executable if executable is not None else (sys.executable or "python")
    here = (cwd if cwd is not None else Path.cwd()).resolve()
    try:
        req = str(requirements.resolve().relative_to(here))
    except ValueError:
        req = str(requirements.resolve())
    return f'"{exe}" -m pip install -r {_quoted(req)}'


def message(script: str, absent: list[str], *, command: str | None = None, windows: bool | None = None) -> str:
    """The text printed when ``absent`` packages are missing; ``script`` is the wrapper's file name."""
    names = ", ".join(f"{DISTRIBUTIONS[m]} (imported as {m})" if m in DISTRIBUTIONS else m for m in absent)
    version = ".".join(str(v) for v in sys.version_info[:3])
    lines = [
        f"{script}: this Python does not have the package{'s' if len(absent) > 1 else ''} it needs: {names}.",
        f"  Python in use: {sys.executable or 'unknown'} (Python {version})",
        "  Install the harness requirements for this Python, then run the command again:",
        f"    {command if command is not None else install_command()}",
    ]
    if windows if windows is not None else os.name == "nt":
        lines.append("  (In PowerShell, type & and a space in front of that line.)")
    return "\n".join(lines)


def require(script_file: str, *modules: str) -> None:
    """Exit with a short message and :data:`EXIT_MISSING` if any of ``modules`` is not installed."""
    absent = missing(list(modules))
    if absent:
        print(message(Path(script_file).name, absent), file=sys.stderr)
        raise SystemExit(EXIT_MISSING)
