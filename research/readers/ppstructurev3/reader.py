"""PP-StructureV3's layout and table models with PP-OCRv6 (tiny / small / medium), from Paddle's
official ONNX files run with ONNX Runtime directly (decision D1: no paddleocr, paddlex or LGPL package).

Models (all Apache-2.0, ``PaddlePaddle/<name>_onnx``, pinned by commit and SHA-256 in
``_common/paddle_onnx.py``), the ones PaddleX 3.8.0's PP-StructureV3 runs with its default settings:

- text: ``PP-OCRv6_<variant>_det`` + ``PP-OCRv6_<variant>_rec``, ``PP-LCNet_x1_0_textline_ori``;
- layout: ``PP-DocLayout_plus-L``; regions (columns, articles): ``PP-DocBlockLayout``;
- tables: ``PP-LCNet_x1_0_table_cls`` (ruled or not), ``PP-LCNet_x1_0_doc_ori`` (table turned by a
  quarter), ruled tables ``SLANeXt_wired`` + ``RT-DETR-L_wired_table_cell_det``, unruled tables
  ``SLANet_plus`` end to end (``RT-DETR-L_wireless_table_cell_det`` is not run by default, so not here).

Thresholds, box merging, table cell matching and text settings are PaddleX's (``PP-StructureV3.yaml``).
**It is not the PaddleX pipeline**, so it is evidence about the models, not about that package.
Differences:

- reading order is our own recursive XY-cut inside and across the detected regions, not PaddleX's
  ``xycut_enhanced``; page headers come first, footers, page numbers and side notes last;
- a text line belongs to the layout block that holds its centre; PaddleX reads a line again for each
  block it crosses, and reads a block without lines as one line;
- a text line no block or table cell claims becomes a paragraph of its own, so no text is lost (E3);
- a line that crosses several cells is cut at the cell edges and read again in the table's own
  coordinates (PaddleX compares page coordinates with table coordinates there);
- a turned table is turned and read on its own crop, not on the whole turned page;
- surplus cell boxes are merged with OpenCV's k-means instead of scikit-learn's.

Off (separate stages of our pipeline, or not scored): document orientation and unwarping (the
``prepare`` stage), seal, formula and chart recognition.

Confidence: a word has the mean probability of its characters, a cell the lowest score of the text
pieces in it, an empty cell none. The declared threshold is 0.5 (PaddleOCR's long-standing
``drop_score``), not tuned here.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402
import paddle_onnx as px  # noqa: E402

THRESHOLD = 0.5
VARIANTS = ("tiny", "small", "medium")
DET: dict[str, Any] = {"limit_side": 736, "limit_type": "min", "thresh": 0.3, "box_thresh": 0.6, "unclip_ratio": 1.5}
LAYOUT_THRESHOLDS = {"paragraph_title": 0.3, "text": 0.4, "formula": 0.3, "seal": 0.45}  # the rest 0.5
LAYOUT_KEEP_LARGEST = ("paragraph_title", "image", "formula", "chart")
SHARED = {"ori": "PP-LCNet_x1_0_textline_ori", "layout": "PP-DocLayout_plus-L", "regions": "PP-DocBlockLayout",
          "table_cls": "PP-LCNet_x1_0_table_cls", "table_ori": "PP-LCNet_x1_0_doc_ori", "wired": "SLANeXt_wired",
          "wireless": "SLANet_plus", "cells": "RT-DETR-L_wired_table_cell_det"}
KIND = {"doc_title": "heading", "paragraph_title": "heading", "table": "table", "image": "figure",
        "chart": "figure", "seal": "figure", "text": "paragraph", "abstract": "paragraph", "content": "paragraph",
        "reference": "paragraph", "reference_content": "paragraph", "figure_title": "paragraph"}  # the rest "other"
FIRST = ("header",)
LAST = ("footer", "footnote", "aside_text", "seal", "number", "formula_number")
QUARTERS = {"0": 0, "90": 1, "180": 2, "270": 3}

BoxT = Sequence[float]


@dataclass
class Table:
    cells: list[dict[str, Any]]                     # IRIS cells
    used: set[int] = field(default_factory=set)     # indices of the page lines whose text is in the cells


# --------------------------------------------------------------------------- layout


def clean_layout(boxes: list[px.Box], width: int, height: int) -> list[px.Box]:
    """PaddleX's layout post-processing: NMS, no page-sized image, merge, and of two blocks that
    overlap by more than half of the smaller one, keep the larger (text before an image)."""
    boxes = px.nms(boxes)
    if len(boxes) > 1:
        limit = (0.82 if width > height else 0.93) * width * height
        boxes = [b for b in boxes if b.label != "image" or px.area(b.box) <= limit] or boxes
    boxes = px.drop_contained(boxes, "large", LAYOUT_KEEP_LARGEST)
    dropped: set[int] = set()
    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            if i in dropped or j in dropped or px.overlap_small(a.box, b.box) <= 0.5:
                continue
            if (a.label == "image") != (b.label == "image"):
                dropped.add(i if a.label == "image" else j)
            else:
                dropped.add(i if px.area(a.box) <= px.area(b.box) else j)
    return [b for i, b in enumerate(boxes) if i not in dropped]


def _groups(boxes: Sequence[BoxT], idx: list[int], axis: int) -> list[list[int]]:
    """Split ``idx`` where no box covers the axis (0 = x, 1 = y); boxes are shrunk by 5% on each
    side first, so neighbours that overlap slightly still separate."""
    def span(i: int) -> tuple[float, float]:
        a, b = boxes[i][axis], boxes[i][axis + 2]
        return a + 0.05 * (b - a), b - 0.05 * (b - a)

    out: list[list[int]] = []
    end = float("-inf")
    for i in sorted(idx, key=span):
        a, b = span(i)
        if not out or a > end:
            out.append([])
        out[-1].append(i)
        end = max(end, b)
    return out


def xy_order(boxes: Sequence[BoxT], rows_first: bool = False) -> list[int]:
    """Recursive XY-cut: columns left to right when they separate, else rows top to bottom."""
    def cut(idx: list[int], axis: int) -> list[int]:
        for ax in (axis, 1 - axis):
            groups = _groups(boxes, idx, ax)
            if len(groups) > 1:
                return [i for g in groups for i in cut(g, 1 - ax)]
        return sorted(idx, key=lambda i: (boxes[i][1], boxes[i][0]))

    return cut(list(range(len(boxes))), 1 if rows_first else 0)


def _union(boxes: Sequence[BoxT]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def reading_order(boxes: Sequence[BoxT], labels: Sequence[str], line_counts: Sequence[int],
                  regions: Sequence[BoxT]) -> list[int]:
    """Order of the blocks: headers, then region by region, then footers and side notes."""
    def ordered(idx: list[int]) -> list[int]:
        rows_first = max((line_counts[i] for i in idx), default=0) <= 1  # labels and values side by side
        return [idx[k] for k in xy_order([boxes[i] for i in idx], rows_first)]

    body = [i for i, lb in enumerate(labels) if lb not in FIRST + LAST]
    groups: list[list[int]] = []
    left = list(body)
    for r in sorted(regions, key=px.area):
        mine = [i for i in left if px.overlap_small(r, boxes[i]) > 0.6]
        if mine:
            groups.append(mine)
            left = [i for i in left if i not in mine]
    groups += [[i] for i in left]
    middle = [i for g in xy_order([_union([boxes[i] for i in g]) for g in groups],
                                  rows_first=all(len(g) == 1 and line_counts[g[0]] <= 1 for g in groups))
              for i in ordered(groups[g])]
    return (ordered([i for i, lb in enumerate(labels) if lb in FIRST]) + middle
            + ordered([i for i, lb in enumerate(labels) if lb in LAST]))


# --------------------------------------------------------------------------- tables


def token_rows(tokens: Sequence[str]) -> list[list[tuple[int, int]]]:
    """Structure tokens -> rows of cells as (rowspan, colspan)."""
    rows: list[list[tuple[int, int]]] = [[]]
    attrs: list[str] | None = None
    for t in tokens:
        if t == "<tr>":
            rows.append([])
        elif t == "<td></td>":
            rows[-1].append((1, 1))
        elif t == "<td":
            attrs = []
        elif t == "</td>" and attrs is not None:
            s = "".join(attrs)
            rs, cs = re.search(r'rowspan="(\d+)"', s), re.search(r'colspan="(\d+)"', s)
            rows[-1].append((int(rs.group(1)) if rs else 1, int(cs.group(1)) if cs else 1))
            attrs = None
        elif attrs is not None:
            attrs.append(t)
    return [r for r in rows if r]


def build_cells(rows: list[list[tuple[int, int]]], content: dict[int, list[px.Line]]) -> list[dict[str, Any]]:
    """IRIS cells from the structure; ``content`` maps the running cell number to its text pieces."""
    cells: list[dict[str, Any]] = irisdoc.grid_to_cells([[("", rs, cs) for rs, cs in row] for row in rows])
    for n, c in enumerate(cells):
        pieces = [p for p in content.get(n, []) if p.text.strip()]
        c["text"] = " ".join(" ".join(p.text for p in pieces).split())
        c["confidence"] = min((p.score for p in pieces), default=None)
    return cells


def merge_to(rects: list[list[float]], n: int) -> list[list[float]]:
    """Merge rectangles into ``n`` by clustering their centres (PaddleX ``combine_rectangles``)."""
    import cv2
    import numpy as np

    if n >= len(rects):
        return rects
    if n <= 0:
        return []
    centres = np.array([[(r[0] + r[2]) / 2, (r[1] + r[3]) / 2] for r in rects], np.float32)
    cv2.setRNGSeed(0)
    labels: Any = np.empty((len(rects), 1), np.int32)  # only written to: some cv2 type stubs refuse None
    _, labels, _ = cv2.kmeans(centres, n, labels, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4), 10,
                              cv2.KMEANS_PP_CENTERS)
    return [_union([r for r, lb in zip(rects, labels.ravel(), strict=True) if lb == k])
            for k in range(n) if (labels.ravel() == k).any()]


def fit_cells(cells: list[px.Box], lines: list[list[float]], n: int) -> list[list[float]]:
    """Make the detected cell boxes match the ``n`` cells of the structure (PaddleX
    ``cells_det_results_reprocessing``): drop the weakest surplus, add boxes for unclaimed lines."""
    boxes = [c.box for c in sorted(cells, key=lambda c: -c.score)]
    if len(boxes) == n:
        return boxes
    surplus = len(boxes) > n
    boxes = boxes[:n]
    missed = []
    for ln in lines:
        a = px.area(ln)
        if a > 0 and sum(px.inter(ln, b) for b in boxes) / a < 0.6:
            missed.append(ln)
    if missed:
        boxes = merge_to(boxes + missed, n) if surplus else boxes + merge_to(missed, n - len(boxes))
    return merge_to(lines, n) if len(boxes) <= 0.6 * n else boxes


def split_line(box: BoxT, cells: Sequence[BoxT]) -> list[list[float]]:
    """Cut a text line at the edges of the cells it covers by more than half (two or more)."""
    hit = sorted((c for c in cells if px.area(c) > 0 and px.inter(box, c) / px.area(c) > 0.5), key=lambda c: c[0])
    if len(hit) < 2:
        return [list(box)]
    xs = sorted({box[0], box[2], *(min(max(x, box[0]), box[2]) for c in hit for x in (c[0], c[2]))})
    return [[a, box[1], b, box[3]] for a, b in zip(xs, xs[1:], strict=False) if b - a > 1]


def match_rows(rows: list[list[tuple[int, int]]], cells: Sequence[BoxT],
               lines: Sequence[px.Line]) -> dict[int, list[int]]:
    """Ruled tables: cell number -> line numbers. Detected cells are sorted into rows (10 pixels) and
    each structure row takes the detected cells that start at or before it; a line goes to a cell that
    holds over 70% of it."""
    ordered: list[BoxT] = []
    starts = [0]
    row: list[BoxT] = []
    for c in sorted(cells, key=lambda b: b[1]):
        if row and abs(c[1] - row[0][1]) > 10:
            ordered += sorted(row, key=lambda b: b[0])
            starts.append(len(ordered))
            row = []
        row.append(c)
    ordered += sorted(row, key=lambda b: b[0])
    out: dict[int, list[int]] = {}
    first = 0
    for r in rows:
        begin = max(s for s in starts if s <= first)
        for k in range(len(r)):
            if begin + k < len(ordered):
                c = ordered[begin + k]
                found = [i for i, ln in enumerate(lines)
                         if px.area(ln.box) > 0 and px.inter(c, ln.box) / px.area(ln.box) > 0.7]
                if found:
                    out[first + k] = found
        first += len(r)
    return out


def match_nearest(cells: Sequence[BoxT], lines: Sequence[px.Line]) -> dict[int, list[int]]:
    """Unruled tables: every line goes to the cell with the best IoU, then the nearest corners."""
    def distance(a: BoxT, b: BoxT) -> float:
        d1, d2 = abs(b[0] - a[0]) + abs(b[1] - a[1]), abs(b[2] - a[2]) + abs(b[3] - a[3])
        return d1 + d2 + min(d1, d2)

    out: dict[int, list[int]] = {}
    if cells:
        for i, ln in enumerate(lines):
            best = min(range(len(cells)), key=lambda k: (1 - px.iou(cells[k], ln.box), distance(cells[k], ln.box)))
            out.setdefault(best, []).append(i)
    return out


# --------------------------------------------------------------------------- page


def assemble(layout: list[px.Box], regions: Sequence[BoxT], lines: list[px.Line], tables: dict[int, Table],
             width: int, height: int) -> list[dict[str, Any]]:
    """Layout blocks, lines and tables -> IRIS blocks in reading order. Pure; unit-tested."""
    claimed = {i for t in tables.values() for i in t.used}
    members: list[list[int]] = [[] for _ in layout]
    boxes, labels = [list(b.box) for b in layout], [b.label for b in layout]
    for i, ln in enumerate(lines):
        if i in claimed:
            continue
        cx, cy = (ln.box[0] + ln.box[2]) / 2, (ln.box[1] + ln.box[3]) / 2
        holders = [k for k, b in enumerate(layout)
                   if k not in tables and b.box[0] <= cx <= b.box[2] and b.box[1] <= cy <= b.box[3]]
        if holders:
            members[min(holders, key=lambda k: px.area(layout[k].box))].append(i)
        else:  # no block claims it: a paragraph of its own, in its place on the page
            boxes.append(list(ln.box))
            labels.append("text")
            members.append([i])
    blocks = []
    for k in reading_order(boxes, labels, [len(m) for m in members], regions):
        box = irisdoc.clamp_box(boxes[k], width, height)
        if k in tables:
            cells = tables[k].cells
            confs = [c["confidence"] for c in cells if c["confidence"] is not None]
            blocks.append(irisdoc.make_block("table", None, box, min(confs) if confs else None,
                                             irisdoc.make_table(cells)))
        elif members[k]:
            # A table whose structure was not found keeps its text as a paragraph.
            kind = "paragraph" if labels[k] == "table" else KIND.get(labels[k], "other")
            blocks.append(irisdoc.make_block(kind, [px.iris_line(lines[i], width, height) for i in members[k]], box,
                                             min(lines[i].score for i in members[k])))
    return blocks


class Reader:
    def __init__(self, variant: str, models_dir: Path) -> None:
        if variant not in VARIANTS:
            raise SystemExit(f"unknown variant {variant!r}; known: {VARIANTS}")
        self.variant = variant
        self.models_dir = models_dir
        self.model_files: list[dict[str, Any]] = []
        self.m: dict[str, Any] = {}

    def load(self) -> None:
        names = {"det": f"PP-OCRv6_{self.variant}_det", "rec": f"PP-OCRv6_{self.variant}_rec", **SHARED}
        paths, self.model_files = px.fetch(list(names.values()), self.models_dir)
        make: dict[str, Callable[[Path], Any]] = {
            "det": lambda p: px.TextDetector(p, **DET), "rec": px.TextRecognizer, "ori": px.Classifier,
            "layout": px.BoxDetector, "regions": px.BoxDetector, "table_cls": px.Classifier,
            "table_ori": px.Classifier, "wired": px.TableStructure, "wireless": px.TableStructure,
            "cells": px.BoxDetector}
        self.m = {k: make[k](paths[n]) for k, n in names.items()}

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo(
            name=f"ppstructurev3-ppocrv6-{self.variant}", version="official ONNX models, own pipeline",
            models=self.model_files, confidence_threshold=THRESHOLD,
            settings={"runtime": "onnxruntime (CPU)", "reference": px.PADDLEX_REFERENCE, "det": DET,
                      "layout_thresholds": LAYOUT_THRESHOLDS, "reading_order": "recursive XY-cut (ours)",
                      "doc_orientation": False, "unwarping": False, "formula": False, "seal": False, "chart": False})

    def lines(self, img: Any) -> list[px.Line]:
        found: list[px.Line] = px.read_lines(img, self.m["det"], self.m["ori"], self.m["rec"])
        return found

    def table(self, img: Any, box: BoxT, page_lines: list[px.Line]) -> Table | None:
        import numpy as np

        x0, y0, x1, y1 = (int(v) for v in box)
        crop = img[y0:y1, x0:x1]
        if min(crop.shape[:2]) < 2:
            return None
        index = [i for i, ln in enumerate(page_lines)
                 if min(ln.box[2], x1) - max(ln.box[0], x0) > 3 and min(ln.box[3], y1) - max(ln.box[1], y0) > 3]
        turns = QUARTERS[self.m["table_ori"]([crop])[0][0]]
        if turns:  # read the turned crop; the page lines in it were read sideways
            crop = np.ascontiguousarray(np.rot90(crop, k=turns))
            lines, source = self.lines(crop), None
        else:
            lines = [px.Line(page_lines[i].text, page_lines[i].score, page_lines[i].char_conf,
                             [page_lines[i].box[0] - x0, page_lines[i].box[1] - y0,
                              page_lines[i].box[2] - x0, page_lines[i].box[3] - y0]) for i in index]
            source = list(index)
        if self.m["table_cls"]([crop])[0][0] == "wired_table":
            st = self.m["wired"](crop)
            rows = token_rows(st.tokens)
            n = sum(len(r) for r in rows)
            h, w = crop.shape[:2]
            inside = [ln.box for ln in lines if ln.box[0] >= 0 and ln.box[1] >= 0 and ln.box[2] <= w and ln.box[3] <= h]
            cells = fit_cells(px.nms(self.m["cells"](crop, 0.3), 0.3), inside, n)
            lines, source = self._split(crop, lines, source, cells)
            found = match_rows(rows, cells, lines)
        else:
            st = self.m["wireless"](crop)
            rows = token_rows(st.tokens)
            found = match_nearest(st.boxes, lines)
        if not rows:
            return None
        content = {k: [lines[i] for i in v] for k, v in found.items()}
        used = set(index) if source is None else {source[i] for v in found.values() for i in v}
        return Table(build_cells(rows, content), used)

    def _split(self, crop: Any, lines: list[px.Line], source: list[int] | None,
               cells: Sequence[BoxT]) -> tuple[list[px.Line], list[int] | None]:
        out: list[px.Line] = []
        src: list[int] = []
        for i, ln in enumerate(lines):
            parts = split_line(ln.box, cells)
            if len(parts) == 1:
                pieces = [ln]
            else:
                pieces = []
                for p in parts:
                    sub = crop[max(0, int(p[1])): int(p[3]), max(0, int(p[0])): int(p[2])]
                    if min(sub.shape[:2]) > 1:
                        text, score, conf = self.m["rec"]([sub])[0]
                        if text.strip():
                            pieces.append(px.Line(text, score, conf, p))
            out += pieces
            if source is not None:
                src += [source[i]] * len(pieces)
        return out, (src if source is not None else None)

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        img = px.read_image(image)
        height, width = img.shape[:2]
        layout = clean_layout(self.m["layout"](img, LAYOUT_THRESHOLDS), width, height)
        regions = [b.box for b in px.drop_contained(px.nms(self.m["regions"](img, 0.5)), "small")]
        lines = self.lines(img)
        tables: dict[int, Table] = {}
        for k, b in enumerate(layout):
            if b.label == "table":
                t = self.table(img, b.box, lines)
                if t is not None:
                    tables[k] = t
        return width, height, assemble(layout, regions, lines, tables, width, height)


def main(argv: list[str] | None = None) -> int:
    ap = irisdoc.common_args(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    r = Reader(a.variant or "medium", a.models_dir or Path("models"))
    if a.fetch_only or a.describe:
        r.load()
        print(r.info().name, [(m["name"], m["version"][:12]) for m in r.model_files])
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")
    code: int = irisdoc.run_pages(r.info, r.load, r.read, a)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
