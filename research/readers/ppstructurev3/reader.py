"""PaddleOCR PP-StructureV3 with PP-OCRv6 (tiny / small / medium): layout, text and tables.

The PP-OCRv6 fast path *with its layout and table models* (issue #2): paddleocr 3.8.0's
``PPStructureV3`` pipeline, run on the official ONNX models through ONNX Runtime
(``engine="onnxruntime"``), so no paddlepaddle install is needed (checked in the sandbox: the
pipeline builds without paddlepaddle up to the model download). Models (all Apache-2.0, official
PaddlePaddle repositories on Hugging Face, ``<name>_onnx``):

- text: ``PP-OCRv6_<variant>_det`` + ``PP-OCRv6_<variant>_rec``, ``PP-LCNet_x1_0_textline_ori``;
- layout: ``PP-DocLayout_plus-L`` (pipeline default), region detection ``PP-DocBlockLayout``;
- tables: ``PP-LCNet_x1_0_table_cls``, ``SLANeXt_wired``, ``SLANet_plus``,
  ``RT-DETR-L_wired_table_cell_det``, ``RT-DETR-L_wireless_table_cell_det``.

Off (separate stages of our pipeline, or not scored): document orientation and unwarping (the
``prepare`` stage), seal, formula and chart recognition.

Mapping to the document model: layout blocks in the pipeline's reading order; a text block's
lines are the OCR lines whose centre lies inside it (text and recognition score from
``overall_ocr_res``); a table block carries the cells of its ``pred_html`` and no lines (a
cell's confidence is the lowest score of the OCR pieces found in it); OCR lines inside no block
are appended as extra paragraphs so no text is lost. ``text_rec_score_thresh = 0`` keeps every
line; the declared confidence threshold is 0.5 (PaddleOCR's long-standing ``drop_score``
default, not tuned here).

Weights are downloaded by PaddleX into ``<models-dir>`` (``PADDLE_PDX_CACHE_HOME``) from its
default source (Hugging Face); after loading, the size and SHA-256 of every model file are
recorded in ``reader.json`` and in each page's ``source.models`` (pinned by record: PaddleX
downloads the current revision and has no revision option).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402

PADDLEOCR_VERSION = "3.8.0"
THRESHOLD = 0.5
VARIANTS = ("tiny", "small", "medium")
KIND = {"doc_title": "heading", "paragraph_title": "heading", "text": "paragraph", "abstract": "paragraph",
        "content": "paragraph", "reference": "paragraph", "reference_content": "paragraph",
        "list": "list", "table": "table", "header": "other", "footer": "other", "number": "other",
        "footnote": "other", "aside_text": "other", "algorithm": "other", "formula": "other",
        "formula_number": "other", "image": "figure", "chart": "figure", "seal": "figure",
        "figure_title": "paragraph", "table_title": "paragraph", "chart_title": "paragraph",
        "vision_footnote": "other", "header_image": "figure", "footer_image": "figure"}


def _centre_in(box: list[float], region: list[float]) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def structure_to_blocks(j: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
    """PP-StructureV3 JSON result (``res.json["res"]``) -> IRIS blocks. Pure; unit-tested."""
    ocr = j.get("overall_ocr_res") or {}
    texts = [str(t) for t in ocr.get("rec_texts") or []]
    scores = [float(s) for s in ocr.get("rec_scores") or []]
    boxes = [list(map(float, b)) for b in ocr.get("rec_boxes") or []]
    if len(boxes) != len(texts):
        polys = ocr.get("rec_polys") or []
        boxes = [irisdoc.points_to_box(p) for p in polys] if len(polys) == len(texts) else [[0, 0, 0, 0]] * len(texts)
    used = [False] * len(texts)
    tables = list(j.get("table_res_list") or [])
    parsing = list(j.get("parsing_res_list") or [])
    parsing.sort(key=lambda b: (b.get("block_order") is None, b.get("block_order") or 0))
    blocks: list[dict[str, Any]] = []
    t_index = 0
    for pb in parsing:
        label = str(pb.get("block_label", "text"))
        region = [float(v) for v in pb.get("block_bbox") or [0, 0, 0, 0]]
        box = irisdoc.clamp_box(region, width, height)
        inside = [i for i in range(len(texts)) if not used[i] and _centre_in(boxes[i], region)]
        if label == "table":
            html = ""
            t_ocr: dict[str, Any] = {}
            if t_index < len(tables):
                html = str(tables[t_index].get("pred_html") or "")
                t_ocr = tables[t_index].get("table_ocr_pred") or {}
            t_index += 1
            parsed = irisdoc.html_tables(html) if html else []
            if parsed:
                pieces = list(zip([str(t) for t in t_ocr.get("rec_texts") or []],
                                  [float(s) for s in t_ocr.get("rec_scores") or []], strict=False))
                if not pieces:
                    pieces = [(texts[i], scores[i]) for i in inside]
                cells = []
                for c in parsed[0]:
                    found = [s for t, s in pieces if t.strip() and t.strip() in c["text"]]
                    cells.append({**c, "confidence": min(found) if found else None})
                for i in inside:
                    used[i] = True
                confs = [c["confidence"] for c in cells if c["confidence"] is not None]
                blocks.append(irisdoc.make_block("table", None, box, min(confs) if confs else None,
                                                 irisdoc.make_table(cells)))
                continue
        lines = []
        for i in inside:
            used[i] = True
            if not texts[i].strip():
                continue
            words = irisdoc.words_with_confidence(texts[i], None)
            for w in words:
                w["confidence"] = scores[i]
            lines.append(irisdoc.make_line(" ".join(texts[i].split()), irisdoc.clamp_box(boxes[i], width, height),
                                           scores[i], words))
        if not lines and str(pb.get("block_content") or "").strip() and label != "table":
            b = irisdoc.text_block(KIND.get(label, "other"), str(pb["block_content"]), box)
            if b is not None:
                blocks.append(b)
            continue
        if lines:
            blocks.append(irisdoc.make_block(KIND.get(label, "other"), lines, box,
                                             min(ln["confidence"] for ln in lines)))
    for i in range(len(texts)):
        if not used[i] and texts[i].strip():
            words = irisdoc.words_with_confidence(texts[i], None)
            for w in words:
                w["confidence"] = scores[i]
            lb = irisdoc.clamp_box(boxes[i], width, height)
            blocks.append(irisdoc.make_block("paragraph", [irisdoc.make_line(" ".join(texts[i].split()), lb,
                                                                              scores[i], words)], lb, scores[i]))
    return blocks


class Reader:
    def __init__(self, variant: str, models_dir: Path | None, device: str) -> None:
        if variant not in VARIANTS:
            raise SystemExit(f"unknown variant {variant!r}; known: {VARIANTS}")
        self.variant = variant
        self.models_dir = models_dir
        self.device = "gpu:0" if device == "cuda" else "cpu"
        self.pipe: Any = None
        self.model_files: list[dict[str, Any]] = []

    def load(self) -> None:
        if self.models_dir is not None:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            os.environ["PADDLE_PDX_CACHE_HOME"] = str(self.models_dir)
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from importlib.metadata import version

        if version("paddleocr") != PADDLEOCR_VERSION:
            raise SystemExit(f"paddleocr {PADDLEOCR_VERSION} required, found {version('paddleocr')}")
        from paddleocr import PPStructureV3

        self.pipe = PPStructureV3(
            engine="onnxruntime", device=self.device,
            text_detection_model_name=f"PP-OCRv6_{self.variant}_det",
            text_recognition_model_name=f"PP-OCRv6_{self.variant}_rec",
            use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=True,
            use_seal_recognition=False, use_formula_recognition=False, use_chart_recognition=False,
            use_table_recognition=True, use_region_detection=True,
        )
        root = Path(self.models_dir or Path.home() / ".paddlex") / "official_models"
        if root.is_dir():
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                files = irisdoc.tree_files(d)
                self.model_files.append({"name": d.name, "version": f"paddleocr-{PADDLEOCR_VERSION}",
                                         "sizeBytes": sum(f["size"] for f in files), "files": files,
                                         "licence": "Apache-2.0"})

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo(
            name=f"ppstructurev3-ppocrv6-{self.variant}", version=f"paddleocr {PADDLEOCR_VERSION}",
            models=self.model_files, confidence_threshold=THRESHOLD,
            settings={"engine": "onnxruntime", "device": self.device, "text_rec_score_thresh": 0.0,
                      "doc_orientation": False, "unwarping": False, "formula": False, "seal": False, "chart": False})

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        width, height = irisdoc.image_size(image)
        results = list(self.pipe.predict(str(image), text_rec_score_thresh=0.0))
        j = results[0].json["res"] if results else {}
        return width, height, structure_to_blocks(j, width, height)


def main(argv: list[str] | None = None) -> int:
    ap = irisdoc.common_args(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    r = Reader(a.variant or "medium", a.models_dir, a.device)
    if a.fetch_only or a.describe:
        r.load()
        print(r.info().name, [m["name"] for m in r.model_files])
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")
    return irisdoc.run_pages(r.info, r.load, r.read, a)


if __name__ == "__main__":
    raise SystemExit(main())
