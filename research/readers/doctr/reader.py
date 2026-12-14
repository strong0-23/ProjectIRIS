"""docTR 1.2.0 (Mindee, Apache-2.0): text detection + recognition, layout and tables.

``ocr_predictor(pretrained=True, detect_tables=True)`` with docTR's defaults: detection
``fast_base``, recognition ``crnn_vgg16_bn``; ``detect_tables`` turns on the layout model
(``lw_detr_s``) and the table structure model (``tablecenternet``); words inside a detected table
become its cells and leave the text output. Straight pages assumed (docTR's default; page
rotation is the ``prepare`` stage).

Weights are fetched by docTR itself from its published URLs (``doctr-static.mindee.com`` and the
GitHub releases of mindee/doctr); every file name carries the first 8 hex digits of its SHA-256,
which docTR checks on download. ``PINNED`` lists the files the 1.2.0 wheel names for these
architectures. After loading, the size and full SHA-256 of every cached file are recorded.

Mapping: docTR block -> ``paragraph`` block, line -> line, word -> word with docTR's recognition
confidence; table -> ``table`` block with cells (``row_start..row_end`` -> rowSpan, cell
``confidence`` = mean word confidence per docTR). Geometry is relative in docTR and converted to
page pixels. Declared threshold 0.5 (docTR has no drop threshold of its own; 0.5 is the harness
default, not tuned).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402

DOCTR_VERSION = "1.2.0"
THRESHOLD = 0.5
PINNED = ["fast_base-688a8b34.pt", "crnn_vgg16_bn-0417f351.pt", "lw_detr_s-ebbd6ab9.pt",
          "tablecenternet-b0d6f603.pt"]


def _box(geom: Any, width: int, height: int) -> list[float] | None:
    try:
        (x0, y0), (x1, y1) = geom[0], geom[-1]
        if len(geom) > 2:  # rotated polygon: take the enclosing box
            pts = [tuple(p) for p in geom]
            x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
            x1, y1 = max(p[0] for p in pts), max(p[1] for p in pts)
    except (TypeError, ValueError, IndexError):
        return None
    return irisdoc.clamp_box([x0 * width, y0 * height, x1 * width, y1 * height], width, height)


def export_to_blocks(page: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
    """docTR ``Page.export()`` -> IRIS blocks. Pure; unit-tested."""
    blocks: list[dict[str, Any]] = []
    for b in page.get("blocks") or []:
        lines = []
        for ln in b.get("lines") or []:
            words = [irisdoc.make_word(str(w["value"]), _box(w.get("geometry"), width, height),
                                       float(w["confidence"]))
                     for w in ln.get("words") or [] if str(w.get("value", "")).strip()]
            if not words:
                continue
            lines.append(irisdoc.make_line(" ".join(w["text"] for w in words), _box(ln.get("geometry"), width, height),
                                           min(w["confidence"] for w in words), words))
        if lines:
            blocks.append(irisdoc.make_block("paragraph", lines, _box(b.get("geometry"), width, height),
                                             min(ln["confidence"] for ln in lines)))
    for t in page.get("tables") or []:
        cells: list[dict[str, Any]] = []
        for c in t.get("cells") or []:
            r0, r1 = int(c["row_start"]), int(c["row_end"])
            c0, c1 = int(c["col_start"]), int(c["col_end"])
            conf = c.get("confidence")
            cells.append({"row": r0, "col": c0, "rowSpan": r1 - r0 + 1, "colSpan": c1 - c0 + 1,
                          "text": " ".join(str(c.get("value") or "").split()),
                          "box": _box(c.get("geometry"), width, height),
                          "confidence": float(conf) if conf is not None else None})
        if cells:
            confs: list[float] = [c["confidence"] for c in cells if c["confidence"] is not None]
            blocks.append(irisdoc.make_block("table", None, _box(t.get("geometry"), width, height),
                                             min(confs) if confs else None, irisdoc.make_table(cells)))
    return blocks


class Reader:
    def __init__(self, models_dir: Path | None, device: str) -> None:
        self.models_dir = models_dir
        self.device = device
        self.predictor: Any = None
        self.model_files: list[dict[str, Any]] = []

    def load(self) -> None:
        if self.models_dir is not None:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            os.environ["DOCTR_CACHE_DIR"] = str(self.models_dir)
        from importlib.metadata import version

        if version("python-doctr") != DOCTR_VERSION:
            raise SystemExit(f"python-doctr {DOCTR_VERSION} required, found {version('python-doctr')}")
        import torch
        from doctr.models import ocr_predictor

        self.predictor = ocr_predictor(pretrained=True, detect_tables=True)
        if self.device == "cuda":
            if not torch.cuda.is_available():
                raise SystemExit("--device cuda but torch sees no CUDA device")
            self.predictor = self.predictor.cuda()
        cache = Path(os.environ.get("DOCTR_CACHE_DIR", Path.home() / ".cache" / "doctr"))
        found = {p.name: p for p in cache.rglob("*.pt")} if cache.is_dir() else {}
        missing = [n for n in PINNED if n not in found]
        if missing:
            raise SystemExit(f"expected weight files not found in the docTR cache: {missing}")
        for n in PINNED:
            p = found[n]
            self.model_files.append({"name": n, "version": f"python-doctr-{DOCTR_VERSION}",
                                     "sizeBytes": p.stat().st_size, "sha256": irisdoc.sha256_file(p),
                                     "licence": "Apache-2.0"})

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo(
            name="doctr", version=f"python-doctr {DOCTR_VERSION}", models=self.model_files,
            confidence_threshold=THRESHOLD,
            settings={"det_arch": "fast_base", "reco_arch": "crnn_vgg16_bn", "detect_tables": True,
                      "layout_arch": "lw_detr_s", "assume_straight_pages": True, "device": self.device})

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        from doctr.io import DocumentFile

        width, height = irisdoc.image_size(image)
        result = self.predictor(DocumentFile.from_images([str(image)]))
        return width, height, export_to_blocks(result.pages[0].export(), width, height)


def gpu_extra() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            return {"peakGpuMemoryBytes": int(torch.cuda.max_memory_allocated())}
    except ImportError:
        pass
    return {}


def main(argv: list[str] | None = None) -> int:
    ap = irisdoc.common_args(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    r = Reader(a.models_dir, a.device)
    if a.fetch_only or a.describe:
        r.load()
        print(r.info().name, [m["name"] for m in r.model_files])
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")
    return irisdoc.run_pages(r.info, r.load, r.read, a, gpu_extra)


if __name__ == "__main__":
    raise SystemExit(main())
