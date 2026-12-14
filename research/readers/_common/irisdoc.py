"""Shared helpers for the WO-002 candidate readers (research only; standard library only).

Every reader in ``research/readers/<name>/reader.py`` is a stand-alone script run with the Python
of its own virtual environment. It reads a page list (JSON lines ``{"dataset", "key", "image"}``)
and writes one IRIS document per page to ``<out>/<dataset>/<key>.json`` in the model the
evaluation harness scores (docs/MODULES.md, "Fields the evaluation harness reads"). This module
holds what every reader needs and nothing model-specific:

- building the document (blocks, lines, words, tables) and its ``source`` (cost, models,
  declared confidence threshold);
- the page loop: resume (a page with a prediction file is skipped), per-page timing (model
  loading excluded and reported apart), process peak memory, failures recorded by page ID and
  exception type only (never a message, which could carry a path or text);
- parsers for what the generative models print: HTML and Markdown tables, Markdown text,
  DocTags (Granite-Docling), Florence-2 ``<OCR_WITH_REGION>``;
- per-character confidence from per-token probabilities, so a generative reader can flag the
  words it was unsure of (E3) instead of reporting none.

Nothing here sends data anywhere (O2): no network access at all.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

Box = list[float]

# --------------------------------------------------------------------------- document building


def clamp_box(box: Sequence[float] | None, width: int, height: int) -> Box | None:
    if box is None:
        return None
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = sorted((max(0.0, min(width, x0)), max(0.0, min(width, x1))))
    y0, y1 = sorted((max(0.0, min(height, y0)), max(0.0, min(height, y1))))
    return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]


def points_to_box(points: Iterable[Sequence[float]]) -> Box:
    pts = [(float(p[0]), float(p[1])) for p in points]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def make_word(text: str, box: Box | None = None, confidence: float | None = None) -> dict[str, Any]:
    w: dict[str, Any] = {"text": text, "confidence": confidence}
    if box is not None:
        w["box"] = box
    return w


def make_line(text: str, box: Box | None = None, confidence: float | None = None,
              words: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    ln: dict[str, Any] = {"text": text, "confidence": confidence, "flags": []}
    if box is not None:
        ln["box"] = box
    if words:
        ln["words"] = words
    return ln


def make_block(kind: str, lines: list[dict[str, Any]] | None = None, box: Box | None = None,
               confidence: float | None = None, table: dict[str, Any] | None = None) -> dict[str, Any]:
    b: dict[str, Any] = {"type": kind, "confidence": confidence, "flags": []}
    if box is not None:
        b["box"] = box
    if lines:
        b["lines"] = lines
    if table is not None:
        b["table"] = table
    return b


def make_table(cells: list[dict[str, Any]]) -> dict[str, Any]:
    rows = max((c["row"] + c.get("rowSpan", 1) for c in cells), default=0)
    cols = max((c["col"] + c.get("colSpan", 1) for c in cells), default=0)
    return {"rows": rows, "cols": cols, "cells": cells}


def words_with_confidence(text: str, char_conf: Sequence[float] | None, offset: int = 0) -> list[dict[str, Any]]:
    """Split ``text`` on whitespace; each word's confidence is the lowest of its characters'
    (``char_conf`` indexed from ``offset``), or None when no confidences are given."""
    out = []
    for m in re.finditer(r"\S+", text):
        conf = None
        if char_conf is not None:
            seg = char_conf[offset + m.start(): offset + m.end()]
            conf = min(seg) if seg else None
        out.append(make_word(m.group(0), None, conf))
    return out


def text_block(kind: str, text: str, box: Box | None, char_conf: Sequence[float] | None = None,
               offset: int = 0) -> dict[str, Any] | None:
    """A block holding ``text`` split into lines at line breaks, words carrying confidences."""
    lines = []
    pos = 0
    for raw in text.split("\n"):
        start = pos
        pos += len(raw) + 1
        if not raw.strip():
            continue
        words = words_with_confidence(raw, char_conf, offset + start)
        confs = [w["confidence"] for w in words if w["confidence"] is not None]
        lines.append(make_line(raw.strip(), None, min(confs) if confs else None, words))
    if not lines:
        return None
    confs = [ln["confidence"] for ln in lines if ln["confidence"] is not None]
    return make_block(kind, lines, box, min(confs) if confs else None)


def document(width: int, height: int, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    for i, b in enumerate(blocks):
        b["order"] = i
    return {"pages": [{"width": width, "height": height, "quality": None, "blocks": blocks}], "issues": []}


# --------------------------------------------------------------------------- cost


def peak_rss_bytes() -> int | None:
    """Peak resident memory of this process so far (bytes), or None where unknown."""
    if sys.platform == "win32":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        try:
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            # Without these types ctypes cuts the 64-bit process handle to 32 bits and the call fails.
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
        except (AttributeError, OSError):
            return None
        return None
    try:
        import resource
    except ImportError:
        return None
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru if sys.platform == "darwin" else ru * 1024)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_files(root: Path) -> list[dict[str, Any]]:
    """Size and sha256 of every file under ``root`` (relative names), for model locks."""
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out.append({"path": p.relative_to(root).as_posix(), "size": p.stat().st_size, "sha256": sha256_file(p)})
    return out


# --------------------------------------------------------------------------- HTML and Markdown tables


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[tuple[str, int, int]]]] = []
        self._depth = 0
        self._row: list[tuple[str, int, int]] | None = None
        self._cell: list[str] | None = None
        self._span = (1, 1)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "table":
            self._depth += 1
            if self._depth == 1:
                self.tables.append([])
        elif self._depth != 1:
            return
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []
            self._span = (_int(a.get("rowspan")), _int(a.get("colspan")))
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self._depth = max(0, self._depth - 1)
        elif self._depth != 1:
            return
        elif tag in ("td", "th") and self._cell is not None:
            if self._row is None:
                self._row = []
            self._row.append((" ".join("".join(self._cell).split()), *self._span))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.tables[-1].append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None and self._depth == 1:
            self._cell.append(data)


def _int(v: str | None) -> int:
    try:
        return max(1, int(v or 1))
    except ValueError:
        return 1


def grid_to_cells(rows: list[list[tuple[str, int, int]]]) -> list[dict[str, Any]]:
    """Place HTML-style rows (text, rowspan, colspan) on a grid; returns IRIS cells."""
    taken: set[tuple[int, int]] = set()
    cells = []
    for r, row in enumerate(rows):
        c = 0
        for text, rs, cs in row:
            while (r, c) in taken:
                c += 1
            cells.append({"row": r, "col": c, "rowSpan": rs, "colSpan": cs, "text": text})
            for dr in range(rs):
                for dc in range(cs):
                    taken.add((r + dr, c + dc))
            c += cs
    return cells


def html_tables(html: str) -> list[list[dict[str, Any]]]:
    p = _TableParser()
    p.feed(html)
    p.close()
    return [grid_to_cells(t) for t in p.tables if t]


_MD_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def markdown_table(lines: list[str]) -> list[dict[str, Any]]:
    rows = []
    for ln in lines:
        if _MD_SEP.match(ln):
            continue
        s = ln.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        rows.append([(" ".join(c.split()), 1, 1) for c in s.split("|")])
    return grid_to_cells(rows)


@dataclass
class Segment:
    """A piece of generated markup: ``kind`` is ``text`` or ``table``; ``start``/``end`` index the
    original string (for confidences)."""

    kind: str
    text: str
    start: int
    end: int
    cells: list[dict[str, Any]] = field(default_factory=list)


_HTML_TABLE = re.compile(r"<table\b.*?</table>", re.S | re.I)


def split_markup(s: str) -> list[Segment]:
    """Split Markdown / HTML output into text runs and tables (HTML ``<table>`` or pipe tables)."""
    out: list[Segment] = []
    pos = 0
    for m in _HTML_TABLE.finditer(s):
        out += _split_md(s, pos, m.start())
        tables = html_tables(m.group(0))
        out.append(Segment("table", m.group(0), m.start(), m.end(), tables[0] if tables else []))
        pos = m.end()
    out += _split_md(s, pos, len(s))
    return out


def _split_md(s: str, start: int, end: int) -> list[Segment]:
    out: list[Segment] = []
    lines = s[start:end].split("\n")
    pos = start
    buf_start = pos
    buf: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("|") and i + 1 < len(lines) and _MD_SEP.match(lines[i + 1]):
            if buf:
                out.append(Segment("text", "\n".join(buf), buf_start, pos - 1))
                buf = []
            t_start = pos
            tl = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tl.append(lines[i])
                pos += len(lines[i]) + 1
                i += 1
            out.append(Segment("table", "\n".join(tl), t_start, pos - 1, markdown_table(tl)))
            buf_start = pos
            continue
        if not buf:
            buf_start = pos
        buf.append(ln)
        pos += len(ln) + 1
        i += 1
    if buf and "\n".join(buf).strip():
        out.append(Segment("text", "\n".join(buf), buf_start, buf_start + len("\n".join(buf))))
    return out


# Only marks that Markdown adds. Printed text stays: list numbers ("1. Scope"), a minus before a
# number, and currency signs; "$" goes only as the delimiter of a formula (pandoc's rule: no space
# inside, no digit after the closing sign) that contains LaTeX.
_MD_MARK = re.compile(r"^(\s*(#{1,6}\s+|[-*+]\s+(?!\d)|>\s*))")
_MD_INLINE = re.compile(r"\*\*|__|`")
_MD_MATH = re.compile(r"\$\$(.+?)\$\$|(?<!\\)\$(?=\S)([^$\n]*[\\^_{][^$\n]*)(?<=\S)\$(?!\d)")


def strip_markdown_line(line: str) -> tuple[str, int]:
    """Drop leading Markdown markers (heading, bullet, quote), inline emphasis markers and formula
    delimiters; returns the text and the number of leading characters removed."""
    m = _MD_MARK.match(line)
    lead = len(m.group(1)) if m else 0
    body = _MD_MATH.sub(lambda f: f.group(1) or f.group(2), line[lead:])
    return _MD_INLINE.sub("", body).replace("\\$", "$"), lead


def markup_blocks(s: str, char_conf: Sequence[float] | None = None) -> list[dict[str, Any]]:
    """IRIS blocks (paragraph and table) from Markdown/HTML text, confidences per word/cell when
    ``char_conf`` (one value per character of ``s``) is given."""
    blocks: list[dict[str, Any]] = []
    for seg in split_markup(s):
        if seg.kind == "table":
            cells = []
            for c in seg.cells:
                conf = None
                if char_conf is not None and c["text"]:
                    idx = s.find(c["text"], seg.start, seg.end)
                    if idx >= 0:
                        conf = min(char_conf[idx: idx + len(c["text"])])
                    else:
                        conf = min(char_conf[seg.start: seg.end]) if seg.end > seg.start else None
                cells.append({**c, "confidence": conf})
            if cells:
                blocks.append(make_block("table", None, None, _min_conf(cells), make_table(cells)))
            continue
        lines = []
        pos = seg.start
        for raw in seg.text.split("\n"):
            line_start = pos
            pos += len(raw) + 1
            if not raw.strip():
                continue
            body, lead = strip_markdown_line(raw)
            if not body.strip():
                continue
            words = []
            for m in re.finditer(r"\S+", body):
                conf = None
                if char_conf is not None:
                    # Inline markers were removed, so locate the word in the original line.
                    k = s.find(m.group(0), line_start + lead, pos)
                    seg_conf = char_conf[k: k + len(m.group(0))] if k >= 0 else char_conf[line_start: pos - 1]
                    conf = min(seg_conf) if seg_conf else None
                words.append(make_word(m.group(0), None, conf))
            confs = [w["confidence"] for w in words if w["confidence"] is not None]
            lines.append(make_line(" ".join(body.split()), None, min(confs) if confs else None, words))
        if lines:
            blocks.append(make_block("paragraph", lines, None, _min_conf(lines)))
    return blocks


def _min_conf(items: Sequence[dict[str, Any]]) -> float | None:
    confs = [i["confidence"] for i in items if i.get("confidence") is not None]
    return min(confs) if confs else None


# --------------------------------------------------------------------------- DocTags (Granite-Docling)

DOCTAG_TEXT = {"title": "heading", "text": "paragraph", "paragraph": "paragraph", "list_item": "list",
               "caption": "paragraph", "footnote": "paragraph", "page_header": "other", "page_footer": "other",
               "formula": "other", "code": "other", "checkbox_selected": "paragraph",
               "checkbox_unselected": "paragraph", "reference": "paragraph"}
OTSL_CELL = {"fcel", "ecel", "ched", "rhed", "srow"}
OTSL_ALL = OTSL_CELL | {"lcel", "ucel", "xcel", "nl"}
_TAG = re.compile(r"<(/?)([A-Za-z_][A-Za-z0-9_]*)>")


@dataclass
class DocTagsElement:
    kind: str                  # IRIS block type, or "table"
    tag: str                   # the DocTags tag
    box: list[int] | None      # [x0, y0, x1, y1] on the 0..500 grid
    text: str                  # leaf text, stripped
    idx: list[int]             # source offset of every character of ``text`` (for confidences)
    cells: list[dict[str, Any]] = field(default_factory=list)


def _is_leaf(tag: str) -> bool:
    return tag in DOCTAG_TEXT or tag.startswith("section_header_level_")


def _gather(parts: list[tuple[int, str]]) -> tuple[str, list[int]]:
    """Join text parts and strip them, keeping each character's source offset."""
    text = "".join(t for _, t in parts)
    idx = [st + i for st, t in parts for i in range(len(t))]
    lead = len(text) - len(text.lstrip())
    trail = len(text.rstrip())
    return text[lead:trail], idx[lead:trail]


def parse_doctags(s: str) -> list[DocTagsElement]:
    """Parse DocTags into text leaves and OTSL tables. Unknown tags (``doctag``, lists, pictures,
    inline styling) are ignored but their text still belongs to the open leaf; text outside any
    leaf is ignored; a leaf that is never closed ends at the next leaf, table or the end."""
    out: list[DocTagsElement] = []
    cur: dict[str, Any] | None = None
    table: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal cur
        if cur is not None:
            text, idx = _gather(cur["parts"])
            locs = cur["locs"]
            kind = "heading" if cur["tag"].startswith("section_header_level_") else DOCTAG_TEXT.get(cur["tag"], "other")
            if text:
                out.append(DocTagsElement(kind, cur["tag"], locs[:4] if len(locs) >= 4 else None, text, idx))
            cur = None

    pos = 0
    for m in _TAG.finditer(s):
        between, b_start = s[pos: m.start()], pos
        pos = m.end()
        closing, tag = m.group(1) == "/", m.group(2).lower()
        if table is not None:
            cells = table["cells"]
            if between and cells and cells[-1]["open"]:
                cells[-1]["parts"].append((b_start, between))
            if tag.startswith("loc_"):
                if not cells:
                    table["locs"].append(int(tag[4:]))
            elif tag == "nl":
                if cells:
                    cells[-1]["open"] = False
                table["grid"].append([])
            elif tag in OTSL_ALL:
                if cells:
                    cells[-1]["open"] = False
                table["grid"][-1].append(tag)
                cells.append({"tag": tag, "parts": [], "open": tag in OTSL_CELL,
                              "r": len(table["grid"]) - 1, "c": len(table["grid"][-1]) - 1})
            elif tag == "otsl" and closing:
                out.append(_otsl_element(table))
                table = None
            continue
        if cur is not None and between:
            cur["parts"].append((b_start, between))
        if tag == "otsl" and not closing:
            flush()
            table = {"locs": [], "grid": [[]], "cells": []}
        elif tag.startswith("loc_"):
            if cur is not None and not "".join(t for _, t in cur["parts"]).strip():
                cur["locs"].append(int(tag[4:]))
        elif _is_leaf(tag):
            flush()
            if not closing:
                cur = {"tag": tag, "locs": [], "parts": []}
    if cur is not None and pos < len(s):
        cur["parts"].append((pos, s[pos:]))
    flush()
    if table is not None:
        out.append(_otsl_element(table))
    return out


def _otsl_element(t: dict[str, Any]) -> DocTagsElement:
    grid = [row for row in t["grid"] if row]
    cells = []
    for c in t["cells"]:
        if c["tag"] not in OTSL_CELL:
            continue
        r, col = c["r"], c["c"]
        if r >= len(grid):
            continue
        cs = 1
        while col + cs < len(grid[r]) and grid[r][col + cs] in ("lcel", "xcel"):
            cs += 1
        rs = 1
        while r + rs < len(grid) and col < len(grid[r + rs]) and grid[r + rs][col] in ("ucel", "xcel"):
            rs += 1
        text, idx = _gather(c["parts"])
        cells.append({"row": r, "col": col, "rowSpan": rs, "colSpan": cs, "text": " ".join(text.split()),
                      "_idx": idx})
    locs = t["locs"]
    return DocTagsElement("table", "otsl", locs[:4] if len(locs) >= 4 else None, "", [], cells)


def doctags_blocks(s: str, width: int, height: int, char_conf: Sequence[float] | None = None,
                   grid: int = 500) -> list[dict[str, Any]]:
    """IRIS blocks from DocTags; ``char_conf`` has one probability per character of ``s``."""
    blocks = []
    for e in parse_doctags(s):
        box = None
        if e.box is not None:
            x0, y0, x1, y1 = e.box
            box = clamp_box([x0 * width / grid, y0 * height / grid, x1 * width / grid, y1 * height / grid],
                            width, height)
        if e.kind == "table":
            cells = []
            for c in e.cells:
                conf = min(char_conf[i] for i in c["_idx"]) if char_conf is not None and c["_idx"] else None
                cells.append({k: v for k, v in c.items() if not k.startswith("_")} | {"confidence": conf})
            if cells:
                blocks.append(make_block("table", None, box, _min_conf(cells), make_table(cells)))
            continue
        aligned = [char_conf[i] for i in e.idx] if char_conf is not None else None
        b = text_block(e.kind, e.text, box, aligned)
        if b is not None:
            blocks.append(b)
    return blocks


# --------------------------------------------------------------------------- Florence-2 regions

_FLORENCE_REGION = re.compile(r"([^<]+?)((?:<loc_\d+>){8})")
_FLORENCE_SPECIAL = re.compile(r"</?s>|<pad>|<unk>")


def florence_regions(s: str) -> list[tuple[str, list[int], int]]:
    """``<OCR_WITH_REGION>`` raw output -> (text, 8 quad coordinates on the 0..999 grid, start).
    Special tokens are blanked with spaces of the same length, so offsets still index ``s``."""
    s = _FLORENCE_SPECIAL.sub(lambda m: " " * len(m.group(0)), s)
    out = []
    for m in _FLORENCE_REGION.finditer(s):
        text = m.group(1)
        lead = len(text) - len(text.lstrip())
        coords = [int(v) for v in re.findall(r"<loc_(\d+)>", m.group(2))]
        out.append((text.strip(), coords, m.start(1) + lead))
    return [r for r in out if r[0]]


# --------------------------------------------------------------------------- token confidences


def char_confidences(pieces: Sequence[str], probs: Sequence[float]) -> tuple[str, list[float]]:
    """Join decoded token pieces into one string; each character gets the probability of the
    token that produced it. Used by the generative readers: parse the returned string, then take
    the lowest probability over a word's characters as the word's confidence."""
    text_parts: list[str] = []
    conf: list[float] = []
    for piece, p in zip(pieces, probs, strict=True):
        text_parts.append(piece)
        conf.extend([float(p)] * len(piece))
    return "".join(text_parts), conf


# --------------------------------------------------------------------------- page loop


@dataclass
class ReaderInfo:
    name: str
    version: str
    models: list[dict[str, Any]]
    confidence_threshold: float
    settings: dict[str, Any] = field(default_factory=dict)


def read_pages(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image  # every reader environment has Pillow

    with Image.open(path) as im:
        return int(im.width), int(im.height)


def common_args(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--pages", type=Path, help="JSON lines {dataset, key, image}")
    ap.add_argument("--out", type=Path, help="predictions folder (<out>/<dataset>/<key>.json)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--models-dir", type=Path, default=None, help="where weights are stored")
    ap.add_argument("--variant", default=None, help="model variant, where the reader has several")
    ap.add_argument("--fetch-only", action="store_true", help="download and lock the weights, read nothing")
    ap.add_argument("--describe", action="store_true", help="print what the reader would use and exit")
    ap.add_argument("--limit", type=int, default=None)
    return ap


def _prune_failures(out: Path, pages: list[dict[str, str]]) -> None:
    """Keep in failures.jsonl only pages that still have no prediction (latest error per page)."""
    path = out / "failures.jsonl"
    if not path.is_file():
        return
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            latest[(r["dataset"], r["key"])] = r
    keep = [r for (d, k), r in latest.items() if not (out / d / f"{k}.json").is_file()]
    path.write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")


def run_pages(info: Callable[[], ReaderInfo], load: Callable[[], None],
              read: Callable[[Path], tuple[int, int, list[dict[str, Any]]]], args: argparse.Namespace,
              extra_source: Callable[[], dict[str, Any]] | None = None) -> int:
    """Read every page of ``args.pages`` not already read; write documents and ``reader.json``.

    Returns 0 when every page was read, 3 when some failed (their IDs are in failures.jsonl)."""
    pages = read_pages(args.pages)
    if args.limit is not None:
        pages = pages[: args.limit]
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for p in pages if not (out / p["dataset"] / f"{p['key']}.json").is_file()]
    if not todo:
        # Nothing to read: keep reader.json from the run that read the pages.
        print(f"{len(pages)} pages already read; nothing to do")
        return 0
    t_load = time.perf_counter()
    if todo:
        load()
    load_seconds = time.perf_counter() - t_load
    ri = info()
    failures = 0
    t_run = time.perf_counter()
    with (out / "failures.jsonl").open("a", encoding="utf-8") as ff:
        for i, p in enumerate(todo, 1):
            dst = out / p["dataset"] / f"{p['key']}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            try:
                width, height, blocks = read(Path(p["image"]))
            except Exception as exc:  # noqa: BLE001 - a failed page is recorded by ID, never hidden
                failures += 1
                ff.write(json.dumps({"dataset": p["dataset"], "key": p["key"], "error": type(exc).__name__}) + "\n")
                ff.flush()
                # The message stays on this console only (it could hold a path); the file has IDs only.
                print(f"page {p['dataset']}/{p['key']}: failed ({type(exc).__name__})", file=sys.stderr)
                if os.environ.get("IRIS_READER_TRACEBACK"):
                    traceback.print_exc()
                continue
            secs = time.perf_counter() - t0
            doc = document(width, height, blocks)
            src: dict[str, Any] = {
                "runtime": "research-python",
                "models": ri.models,
                "timings": {"totalSeconds": secs},
                "peakMemoryBytes": peak_rss_bytes(),
                "confidenceThreshold": ri.confidence_threshold,
                "device": args.device,
            }
            if extra_source is not None:
                src.update(extra_source())
            doc["source"] = src
            tmp = dst.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(doc, f, ensure_ascii=False)
            os.replace(tmp, dst)
            if i % 10 == 0 or i == len(todo):
                print(f"{ri.name}: {i}/{len(todo)} pages ({time.perf_counter() - t_run:.0f} s)", flush=True)
    _prune_failures(out, pages)
    meta = {
        "reader": ri.name, "version": ri.version, "models": ri.models, "settings": ri.settings,
        "confidenceThreshold": ri.confidence_threshold, "device": args.device,
        "pages_total": len(pages), "pages_read_this_run": len(todo) - failures, "failures_this_run": failures,
        "load_seconds_this_run": load_seconds, "read_seconds_this_run": time.perf_counter() - t_run,
        "peak_memory_bytes": peak_rss_bytes(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count()},
    }
    if extra_source is not None:
        meta.update(extra_source())
    with (out / "reader.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"{ri.name}: {len(todo) - failures}/{len(todo)} new pages read, {failures} failed, "
          f"{len(pages) - len(todo)} already done")
    return 3 if failures else 0
