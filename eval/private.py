"""Your own photos (OCR_PRIVATE_DATA, O7): split status, seen list, SplitLah conversion.

    py eval/private.py status --private-dir D:/IRIS-private
    py eval/private.py mark-seen --private-dir D:/IRIS-private
    py eval/private.py convert-splitlah ref.json --out IMG_0412.jpg.gt.json

A wrapper around ``iris_eval.private`` (research/eval) that sets its own module path, so it runs
from the repository root (or any folder) in Command Prompt, PowerShell or a Unix shell without
``PYTHONPATH``. The private folder is ``--private-dir <folder>``, else the ``OCR_PRIVATE_DATA``
variable when it is set. Prints counts only. ``--help`` lists every option.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research" / "eval"))

from iris_eval.preflight import require  # noqa: E402 - standard library only

require(__file__, "rapidfuzz", "apted", "PIL")  # before the harness: names the Python in use and the install line

from iris_eval.private import main  # noqa: E402

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # Windows consoles: never crash on a file name
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    raise SystemExit(main())
