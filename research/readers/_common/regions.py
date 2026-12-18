"""Reading a page region by region, shared by PaddleOCR-VL-1.8 and GLM-OCR (``glm-ocr-regions``).

The steps (DECISIONS E30, E32):

1. The layout model PP-DocLayoutV4 finds the regions and their reading order; ``select_regions`` cleans up
   its answer.
2. The VLM reads each region, cut out as an upright rectangle and white outside its outline, with the prompt
   for its kind. Pictures, charts and seals are not read (``NOT_READ``).
3. The safety net: PP-OCRv6 small finds the text lines of the whole page. A line that no region with an
   answer covers (``covered``) is read by the same VLM as a region of its own. If the VLM returns nothing
   for it, PP-OCRv6's own reading is added with the review flag ``outside-regions``; so no text line
   that was found disappears silently (E3).

Steps 1 and 2 are written after PaddleX's ``paddleocr_vl`` pipeline (Apache-2.0; read, not installed: E23),
with its settings: layout threshold 0.3, its clean-up of overlapping regions, and ``cut_repetition``, its rule
for a region whose text ends in the same phrase or line over and over. Step 3 is ours. Differences from PaddleX:
regions are read one at a time instead of in batches (slower, same text), and text continued in the next
column is not joined into one image first. Headers, footers and page numbers, which it leaves out of its
Markdown, are kept as ``other``.

Both models are pinned; with ``HF_HUB_OFFLINE=1`` nothing is downloaded. The layout model runs on the
VLM's device, PP-OCRv6 on the CPU.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import irisdoc

LAYOUT_REPO = "PaddlePaddle/PP-DocLayoutV4_safetensors"
LAYOUT_REVISION = "129c3f7aa406953441d56d443ac6883733d69f24"
LAYOUT_THRESHOLD = 0.3
KEEP_LARGEST = ("chart", "display_formula", "doc_title", "inline_formula", "paragraph_title")
NOT_READ = ("image", "header_image", "footer_image", "chart", "seal")
PICTURES = {"image", "table", "seal", "chart"}
KIND = {"doc_title": "heading", "paragraph_title": "heading", "header": "other", "footer": "other",
        "number": "other", "footnote": "other", "aside_text": "other", "formula_number": "other",
        "vision_footnote": "other"}  # the rest "paragraph"
OTSL = ("<otsl>", "</otsl>")
OUTSIDE = "outside-regions"  # the review flag
# PaddleOCR's settings, but small pages are enlarged to a short side of 736 (RapidOCR's default): at its own
# size a small scan can come out without any text line.
DET: dict[str, Any] = {"limit_side": 736, "limit_type": "min", "thresh": 0.3, "box_thresh": 0.6, "unclip_ratio": 1.5}
Ask = Callable[[Any, str], tuple[str, list[float]]]  # (image, prompt) -> text, one probability per character


@dataclass(frozen=True, eq=False)
class Region:
    label: str
    score: float
    quad: Sequence[Sequence[float]]  # the four corners (x, y), in order around the region

    @property
    def box(self) -> list[float]:
        return irisdoc.points_to_box(self.quad)

    @property
    def area(self) -> float:
        return _area(self.quad)


def _area(points: Sequence[Sequence[float]]) -> float:
    return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(points, [*points[1:], *points[:1]], strict=True))) / 2


def shared_area(a: Region, b: Region) -> float:
    """Area covered by both outlines (the corners of each go around a convex shape)."""
    part = [(float(p[0]), float(p[1])) for p in a.quad]
    clip = [(float(p[0]), float(p[1])) for p in b.quad]
    turn = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(clip, [*clip[1:], clip[0]], strict=True))
    if turn < 0:
        clip.reverse()
    for (x0, y0), (x1, y1) in zip(clip, [*clip[1:], clip[0]], strict=True):  # cut along each side
        side = [(x1 - x0) * (y - y0) - (y1 - y0) * (x - x0) for x, y in part]
        kept = []
        for i, (p, d) in enumerate(zip(part, side, strict=True)):
            q, e = part[i - 1], side[i - 1]
            if (d < 0) != (e < 0):
                t = e / (e - d)
                kept.append((q[0] + t * (p[0] - q[0]), q[1] + t * (p[1] - q[1])))
            if d >= 0:
                kept.append(p)
        part = kept
        if not part:
            return 0.0
    return _area(part)


def select_regions(found: list[Region], width: int, height: int) -> list[Region]:
    """The regions to read, in the order given: PaddleX's clean-up of the layout model's answer."""
    best: list[Region] = []  # of nearly the same region found twice, the surer one
    for r in sorted(found, key=lambda v: -v.score):
        for k in best:
            both = shared_area(r, k)
            if both >= (0.6 if k.label == r.label else 0.98) * (r.area + k.area - both):
                break
        else:
            best.append(r)
    # A picture over nearly the whole page would hide that the page has text.
    large = (0.82 if width > height else 0.93) * width * height
    smaller = [r for r in best if r.label != "image" or r.area <= large]
    best = smaller or best
    inside = [r for r in best if any(k is not r and k.label in KEEP_LARGEST and r.area > 0
                                     and shared_area(r, k) >= 0.9 * r.area for k in best)]
    return filter_overlaps([r for r in found if any(r is k for k in best) and not any(r is k for k in inside)])


def filter_overlaps(regions: list[Region]) -> list[Region]:
    """PaddleX's ``filter_boxes``: of two regions that cover each other, one is read."""
    regions = [r for r in regions if r.label != "reference"]  # a container: its entries are regions too
    dropped: set[int] = set()
    for i, a in enumerate(regions):
        x0, y0, x1, y1 = a.box
        if x1 - x0 < 6 or y1 - y0 < 6:
            dropped.add(i)
        for j in range(i + 1, len(regions)):
            b = regions[j]
            if i in dropped or j in dropped:
                continue
            small = min(a.area, b.area)
            overlap = shared_area(a, b) / small if small > 0 else 0.0
            labels = {a.label, b.label}
            if "inline_formula" in labels:
                if overlap > 0.5:
                    dropped |= {k for k, v in ((i, a), (j, b)) if v.label == "inline_formula"}
                continue
            if overlap <= 0.7:
                continue
            if len(labels) > 1 and labels & PICTURES and ("table" not in labels or labels <= PICTURES):
                continue  # text inside a picture: both stay
            dropped.add(j if a.area >= b.area else i)
    return [r for i, r in enumerate(regions) if i not in dropped]


def cut_out(img: Any, region: Region) -> Any:
    """The region's upright rectangle, white outside its outline (neighbours on a tilted page)."""
    from PIL import Image, ImageDraw

    x0, y0, x1, y1 = (int(v) for v in region.box)
    crop = img.crop((x0, y0, x1, y1))
    mask = Image.new("1", crop.size, 0)
    ImageDraw.Draw(mask).polygon([(int(x) - x0, int(y) - y0) for x, y in region.quad], fill=1, outline=1)
    return Image.composite(crop, Image.new(crop.mode, crop.size, "white"), mask)


def _repeated_suffix(s: str, min_len: int = 8, min_repeats: int = 5) -> tuple[int, int] | None:
    """(start, unit length) of the longest phrase that ``s`` ends with ``min_repeats`` times or more."""
    for n in range(len(s) // min_repeats, min_len - 1, -1):
        unit = s[-n:]
        if s.endswith(unit * min_repeats):
            start = len(s)
            while s.endswith(unit, 0, start):
                start -= n
            return start, n
    return None


def cut_repetition(text: str, min_count: int) -> tuple[int, int]:
    """PaddleX's ``truncate_repetitive_content`` as the (start, end) of the text that is kept."""
    everything = (0, len(text))
    s = text.strip()
    if len(text) < min_count or not s:
        return everything
    lead = text.index(s[0])
    if "\n" not in s:
        if len(s) > 100:
            found = _repeated_suffix(s)
            if found and len(s) - found[0] > len(s) * 0.5:
                return lead, lead + found[0]
        for n in range(1, len(s) // 10 + 1):
            if len(s) % n == 0 and s[:n] * (len(s) // n) == s:
                return lead, lead + n
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 10:
        line, count = Counter(lines).most_common(1)[0]
        if count >= 10 and count / len(lines) >= 0.8:
            at = text.index(line)
            return at, at + len(line)
    return everything


def region_blocks(label: str, box: Sequence[float], text: str, conf: list[float], width: int,
                  height: int) -> list[dict[str, Any]]:
    """The IRIS blocks of one region from the VLM's answer."""
    start, end = cut_repetition(text, 5000 if label == "table" else 50)
    text, conf = text[start:end], conf[start:end]
    if label == "table" and "<nl>" in text:
        pad = [1.0] * len(OTSL[0]), [1.0] * len(OTSL[1])
        blocks = irisdoc.doctags_blocks(text.join(OTSL), width, height, [*pad[0], *conf, *pad[1]])
    else:
        blocks = irisdoc.markup_blocks(text, conf)
    for b in blocks:
        if b["type"] != "table":
            b["type"] = KIND.get(label, "paragraph")
        b["box"] = irisdoc.clamp_box(box, width, height)
    return blocks


# --------------------------------------------------------------------------- text outside the regions


def _inside(x: float, y: float, r: Region) -> bool:
    """Whether a point lies in the region's outline (a convex shape, corners in either direction)."""
    q = r.quad
    side = [(b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) for a, b in zip(q, [*q[1:], q[0]], strict=True)]
    return min(side) >= 0 or max(side) <= 0


def covered(line: Region, read: Sequence[Region], steps: int = 50) -> bool:
    """Whether regions that were read contain the text line, judged along its middle axis (a detected line is
    grown on every side, so its edges say little). It is not covered when more than half of its length, or a
    stretch longer than the line is high, lies outside: room for a word or an amount."""
    tl, tr, br, bl = line.quad
    ends = [(tl, bl), (tr, br)]
    if abs(complex(tr[0] - tl[0], tr[1] - tl[1])) < abs(complex(bl[0] - tl[0], bl[1] - tl[1])):
        ends = [(tl, tr), (bl, br)]  # vertical text
    (ax, ay), (bx, by) = [((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) for p, q in ends]
    length = abs(complex(bx - ax, by - ay))
    high = abs(complex(ends[0][1][0] - ends[0][0][0], ends[0][1][1] - ends[0][0][1]))
    out = 0
    for i in range(steps):
        t = (i + 0.5) / steps
        out += not any(_inside(ax + t * (bx - ax), ay + t * (by - ay), r) for r in read)
    return out / steps * length <= min(high, length / 2)


def place(regions: Sequence[Region], parts: Sequence[list[dict[str, Any]]],
          outside: Sequence[tuple[Region, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    """All blocks in reading order. A line outside goes where the unread region around it stands, else
    directly before or after the nearest region (before it when it lies above)."""
    before: list[list[dict[str, Any]]] = [[] for _ in regions]
    after: list[list[dict[str, Any]]] = [list(p) for p in parts]
    alone: list[dict[str, Any]] = []
    for line, blocks in outside:
        x0, y0, x1, y1 = line.box
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        home = [i for i, r in enumerate(regions) if not parts[i] and _inside(x, y, r)]
        if home:
            after[min(home, key=lambda i: regions[i].area)] += blocks
        elif regions:
            gaps = []
            for r in regions:
                a0, b0, a1, b1 = r.box
                gaps.append(abs(complex(max(a0 - x, x - a1, 0), max(b0 - y, y - b1, 0))))
            i = gaps.index(min(gaps))
            (before if y < regions[i].box[1] else after)[i] += blocks
        else:
            alone += blocks
    return alone + [b for i in range(len(regions)) for b in (*before[i], *after[i])]


def flagged(line: Region, text_line: dict[str, Any] | None, width: int, height: int) -> dict[str, Any]:
    """The block of a text line that the VLM did not read: PP-OCRv6's reading (or only the place, if that
    is empty too), for review."""
    conf = text_line["confidence"] if text_line else None
    b = irisdoc.make_block("paragraph", [text_line] if text_line else None,
                           irisdoc.clamp_box(line.box, width, height), conf)
    b["flags"] = [OUTSIDE]
    return b


# --------------------------------------------------------------------------- the pipeline


class RegionReader:
    """Layout model + VLM + safety net. ``prompts`` has the VLM's prompt for text, table and formula."""

    def __init__(self, models_dir: Path, prompts: Mapping[str, str]) -> None:
        self.models_dir = models_dir
        self.prompts = prompts
        self.device = "cpu"
        self.layout: Any = None
        self.layout_processor: Any = None
        self.detector: Any = None
        self.recogniser: Any = None
        self.counts: dict[str, int] = {}

    def load(self, device: str) -> list[dict[str, Any]]:
        """Loads the layout and text line models; returns their records."""
        import paddle_onnx as px
        import vlm
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        path, models = vlm.fetch(LAYOUT_REPO, LAYOUT_REVISION, self.models_dir / "layout")
        self.device = device
        self.layout_processor = AutoImageProcessor.from_pretrained(path)
        self.layout = AutoModelForObjectDetection.from_pretrained(path).to(device).eval()
        det, rec = "PP-OCRv6_small_det", "PP-OCRv6_small_rec"
        folders, files = px.fetch([det, rec], self.models_dir / "detector")
        self.detector = px.TextDetector(folders[det], **DET)
        self.recogniser = px.TextRecognizer(folders[rec])
        return models + files

    def settings(self) -> dict[str, Any]:
        return {"mode": "layout regions, one prompt per kind", "prompts": dict(self.prompts),
                "layout_threshold": LAYOUT_THRESHOLD, "not_read": list(NOT_READ), "repetition_cut": "PaddleX rule",
                "outside_regions": {"detector": "PP-OCRv6 small (CPU)", "det": DET, "flag": OUTSIDE}}

    def prompt_for(self, label: str) -> str:
        if label == "table":
            return self.prompts["table"]
        if "formula" in label and label != "formula_number":
            return self.prompts["formula"]
        return self.prompts["text"]

    def regions(self, img: Any) -> list[Region]:
        """The page's regions in the layout model's reading order."""
        import torch

        x = self.layout_processor(images=img, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.layout(**x)
        r = self.layout_processor.post_process_object_detection(out, threshold=LAYOUT_THRESHOLD,
                                                                target_sizes=[(img.height, img.width)])[0]
        names = self.layout.config.id2label
        found = [Region(names[int(lb)], float(s), [[min(max(0.0, float(px)), img.width),
                                                    min(max(0.0, float(py)), img.height)] for px, py in q])
                 for s, lb, q in zip(r["scores"], r["labels"], r["polygon_points"], strict=True)]
        return select_regions(found, img.width, img.height)

    def text_lines(self, bgr: Any) -> list[Region]:
        """Every text line on the page, top to bottom."""
        import paddle_onnx as px

        return [Region("text", 1.0, [[float(x), float(y)] for x, y in q]) for q in px.sort_quads(self.detector(bgr))]

    def fast_reading(self, bgr: Any, line: Region) -> dict[str, Any] | None:
        """PP-OCRv6's own reading of one line."""
        import paddle_onnx as px

        crop = px.crop_quad(bgr, line.quad)
        if crop is None:
            return None
        ((text, score, conf),) = self.recogniser([crop])
        h, w = bgr.shape[:2]
        return px.iris_line(px.Line(text, score, conf, line.box), w, h) if text.strip() else None

    def read(self, img: Any, ask: Ask) -> list[dict[str, Any]]:
        """The blocks of one page (a PIL RGB image)."""
        import numpy as np

        w, h = img.width, img.height

        def answer(r: Region) -> list[dict[str, Any]]:
            text, conf = ask(cut_out(img, r), self.prompt_for(r.label))
            return region_blocks(r.label, r.box, text, conf, w, h)

        regions = self.regions(img)
        parts = [[] if r.label in NOT_READ else answer(r) for r in regions]
        read = [r for r, p in zip(regions, parts, strict=True) if p]  # a region without an answer covers nothing
        bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
        lines = self.text_lines(bgr)
        left = [ln for ln in lines if not covered(ln, read)]
        outside = [(ln, answer(ln)) for ln in left]
        self.counts = {"linesFound": len(lines), "linesOutside": len(left),
                       "linesFlagged": sum(not b for _, b in outside)}
        return place(regions, parts, [(ln, b or [flagged(ln, self.fast_reading(bgr, ln), w, h)]) for ln, b in outside])
