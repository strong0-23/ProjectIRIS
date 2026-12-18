"""DocLayNet test pages (PNG from the core archive, PDF text cells from the extra archive).

Text ground truth = the PDF text cells (``cells[].text``) in the PDF's own order, which keeps the lines
of a column together; sorted by height, the lines of neighbouring columns alternate, and a reader
that returns whole paragraphs cannot match that. The PDF's order is not always the reading order, so
none is claimed. The text layer is not always what the page shows (docs/DECISIONS.md E29):

- no cells: the PDF has no text layer, so there is no text ground truth (``text: null``);
- a letter-spaced text layer ("re c e n t l y"), recognised by ``LETTER_SPACED_SHARE`` of its words
  standing in runs of three or more single characters: where words begin and end cannot be known,
  so ``text: null`` too;
- cells inside a ``Formula`` box of the layout annotation are loose symbols in no order: they are
  left out and the page is marked incomplete (``complete: false``).

The other layout boxes are not used (``iris-gt/1`` has no layout field yet).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ._pack import PackConverter, page

LETTER_SPACED_SHARE = 0.05
_SINGLES = re.compile(r"(?<!\S)(?:[^\W_]\s+){2,}[^\W_](?!\S)")
Box = tuple[float, float, float, float]  # x, y, width, height on the 1025 x 1025 page image


def letter_spaced(lines: Sequence[str]) -> bool:
    total = sum(len(ln.split()) for ln in lines)
    single = sum(len(m[0].split()) for ln in lines for m in _SINGLES.finditer(ln))
    return total > 0 and single / total >= LETTER_SPACED_SHARE


def _inside(cell: dict[str, Any], boxes: Sequence[Box]) -> bool:
    x, y, w, h = (float(v) for v in cell.get("bbox") or (0, 0, 0, 0))
    cx, cy = x + w / 2, y + h / 2
    return any(bx <= cx <= bx + bw and by <= cy <= by + bh for bx, by, bw, bh in boxes)


def doclaynet_lines(cells_json: dict[str, Any], formulas: Sequence[Box] = ()) -> list[str] | None:
    cells = [c for c in cells_json.get("cells") or [] if str(c.get("text") or "").strip()]
    if not cells:
        return None
    cells = [c for c in cells if not _inside(c, formulas)]
    lines = [" ".join(str(c["text"]).split()) for c in cells]
    return None if letter_spaced(lines) else lines


class DocLayNet(PackConverter):
    def __init__(self) -> None:
        super().__init__()
        self._formulas: dict[str, list[Box]] | None = None

    def formulas(self, raw: Path, native_id: str) -> list[Box]:
        """The page's ``Formula`` boxes, from the layout annotation kept with the page images."""
        if self._formulas is None:
            found = list((raw / "core").glob("**/test.json"))
            if len(found) != 1:
                raise FileNotFoundError(f"{raw / 'core'}: expected one test.json (layout boxes), found {len(found)}")
            with found[0].open(encoding="utf-8") as f:
                coco = json.load(f)
            kind = {c["id"] for c in coco["categories"] if c["name"] == "Formula"}
            names = {im["id"]: Path(im["file_name"]).stem for im in coco["images"]}
            self._formulas = {}
            for a in coco["annotations"]:
                if a["category_id"] in kind:
                    x, y, w, h = a["bbox"]
                    self._formulas.setdefault(names[a["image_id"]], []).append((x, y, w, h))
        return self._formulas.get(native_id, [])

    def convert(self, raw: Path, native_id: str) -> dict[str, Any]:
        cells = self.read_json(raw, native_id, "cells")
        boxes = self.formulas(raw, native_id)
        return page(self.file(raw, native_id, "image"), lines=doclaynet_lines(cells, boxes), complete=not boxes,
                    conditions=["born-digital"], attrs=self.attrs(raw, native_id))
