"""Score a reader's predictions (results.json and summary.md, IDs and numbers only).

    py eval/score.py --predictions <run>/predictions --dataset pubtabnet-final-eval --split dev --out <run>
    py eval/score.py --predictions <run>/predictions --private-dir D:/IRIS-private --split dev --out <run>

``<run>`` is the folder ``run_reader.py`` wrote to, e.g. ``eval/.data/runs/tesseract-dev``.

A wrapper around ``iris_eval.score`` (research/eval) that sets its own module path, so it runs
from the repository root (or any folder) in Command Prompt, PowerShell or a Unix shell without
``PYTHONPATH``. Needs the harness requirements. ``--help`` lists every option.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research" / "eval"))

from iris_eval.preflight import require  # noqa: E402 - standard library only

require(__file__, "rapidfuzz", "apted", "PIL")  # before the harness: names the Python in use and the install line

from iris_eval.score import main  # noqa: E402

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # Windows consoles: never crash on a file name
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    raise SystemExit(main())
