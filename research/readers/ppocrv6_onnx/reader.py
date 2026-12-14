"""PP-OCRv6 (tiny / small / medium) from Paddle's official ONNX files, run with ONNX Runtime.

The counterpart of ``rapidocr_ppocrv6`` (decision D2, DECISIONS E24): the same published models, but Paddle's own
``PP-OCRv6_*_onnx`` files instead of RapidOCR's conversions, and PaddleOCR's own pipeline settings
(PaddleX 3.8.0 ``OCR.yaml``) instead of RapidOCR's. Models (Apache-2.0, pinned by commit and SHA-256 in
``_common/paddle_onnx.py``): ``PP-OCRv6_<variant>_det``, ``PP-OCRv6_<variant>_rec`` and the 180-degree line
classifier ``PP-LCNet_x1_0_textline_ori``. No paddleocr, paddlex or paddlepaddle.

Detection runs at the page's own resolution (shortest side at least 64, longest at most 4000), binary
threshold 0.3, box threshold 0.6, unclip ratio 1.5. Document orientation and unwarping are off (the
``prepare`` stage).

Mapping: each detected text line -> one ``paragraph`` block with one line, in PaddleOCR's order (top to
bottom); a word's confidence is the mean probability of its characters. No layout, tables or key-values.
Every line is kept (PaddleOCR's ``score_thresh`` is 0); the declared confidence threshold is 0.5
(PaddleOCR's long-standing ``drop_score``), not tuned on our data.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402
import paddle_onnx as px  # noqa: E402

VARIANTS = ("tiny", "small", "medium")
THRESHOLD = 0.5
DET: dict[str, Any] = {"limit_side": 64, "limit_type": "min", "thresh": 0.3, "box_thresh": 0.6, "unclip_ratio": 1.5}


class Reader:
    def __init__(self, variant: str, models_dir: Path) -> None:
        if variant not in VARIANTS:
            raise SystemExit(f"unknown variant {variant!r}; known: {VARIANTS}")
        self.variant = variant
        self.models_dir = models_dir
        self.model_files: list[dict[str, Any]] = []
        self.parts: tuple[px.TextDetector, px.Classifier, px.TextRecognizer] | None = None

    def load(self) -> None:
        det, rec, ori = f"PP-OCRv6_{self.variant}_det", f"PP-OCRv6_{self.variant}_rec", "PP-LCNet_x1_0_textline_ori"
        paths, self.model_files = px.fetch([det, rec, ori], self.models_dir)
        self.parts = (px.TextDetector(paths[det], **DET), px.Classifier(paths[ori]), px.TextRecognizer(paths[rec]))

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo(
            name=f"ppocrv6-{self.variant}-paddle", version="official PP-OCRv6 ONNX", models=self.model_files,
            confidence_threshold=THRESHOLD,
            settings={"runtime": "onnxruntime (CPU)", "reference": px.PADDLEX_REFERENCE, "det": DET,
                      "textline_orientation": True, "score_thresh": 0.0})

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        assert self.parts is not None
        img = px.read_image(image)
        height, width = img.shape[:2]
        blocks = []
        for line in px.read_lines(img, *self.parts):
            ln = px.iris_line(line, width, height)
            blocks.append(irisdoc.make_block("paragraph", [ln], ln.get("box"), line.score))
        return width, height, blocks


def main(argv: list[str] | None = None) -> int:
    ap = irisdoc.common_args(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    r = Reader(a.variant or "small", a.models_dir or Path("models"))
    if a.fetch_only or a.describe:
        r.load()
        print(r.info().name, [(m["name"], m["version"][:12]) for m in r.model_files])
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")
    return irisdoc.run_pages(r.info, r.load, r.read, a)


if __name__ == "__main__":
    raise SystemExit(main())
