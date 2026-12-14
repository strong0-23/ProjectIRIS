"""PaddleOCR-VL-1.8 (Baidu, Apache-2.0; released 3 Dec 2026): document VLM, two ways to run it.

``--variant page-ocr`` (default): the model alone through transformers, prompt "OCR:" on the
whole page, greedy, up to 8192 new tokens; the answer is parsed by ``irisdoc.markup_blocks``
(HTML/Markdown tables -> table blocks, other lines -> paragraphs). The model card recommends the
official pipeline for page-level parsing and documents the transformers path for element-level
recognition, so this mode may under-rate the model; it needs only O4-clear packages.
Confidence per word / cell from token probabilities; declared threshold 0.5 (a prior).

``--variant pipeline``: paddleocr 3.8.0's ``PaddleOCRVL(pipeline_version="v1.8")`` with the
transformers engine (PP-DocLayoutV4 layout, then the VLM per region; no paddlepaddle needed, checked
in the sandbox up to the model download). Blocks come from ``parsing_res_list`` (label, content,
box) in the pipeline's order; table contents are parsed as HTML/Markdown. The pipeline exposes no
confidence, so every block is reported without one (treated as confident: all its errors count as
silent). paddleocr/paddlex install LGPL packages (python-bidi, crc32c, cssutils, encutils), so
this variant is behind a Decision (report, "Decision needed").

Weights: ``PaddlePaddle/PaddleOCR-VL-1.8`` (page-ocr: requested revision ``main``, the commit
actually downloaded is recorded); the pipeline downloads its own models via PaddleX (recorded by
size and SHA-256 after loading).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402

REPO = "PaddlePaddle/PaddleOCR-VL-1.8"
REVISION = "main"
PROMPT = "OCR:"
MAX_NEW_TOKENS = 8192
THRESHOLD = 0.5
PADDLEOCR_VERSION = "3.8.0"
KIND = {"doc_title": "heading", "paragraph_title": "heading", "text": "paragraph", "abstract": "paragraph",
        "content": "paragraph", "reference": "paragraph", "reference_content": "paragraph", "list": "list",
        "table": "table", "header": "other", "footer": "other", "number": "other", "footnote": "other",
        "aside_text": "other", "formula": "other", "image": "figure", "chart": "figure", "seal": "figure",
        "figure_title": "paragraph", "vision_footnote": "other"}


def vl_blocks(j: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
    """PaddleOCR-VL pipeline JSON (``res.json["res"]``) -> IRIS blocks. Pure; unit-tested."""
    blocks: list[dict[str, Any]] = []
    items = list(j.get("parsing_res_list") or [])
    items.sort(key=lambda b: (b.get("block_order") is None, b.get("block_order") or 0))
    for pb in items:
        label = str(pb.get("block_label", "text"))
        content = str(pb.get("block_content") or "")
        if not content.strip() or label in ("image", "header_image", "footer_image"):
            continue
        box = irisdoc.clamp_box([float(v) for v in pb.get("block_bbox") or [0, 0, 0, 0]], width, height)
        if label == "table" or "<table" in content.lower():
            for b in irisdoc.markup_blocks(content):
                b["box"] = box
                blocks.append(b)
            continue
        b2 = irisdoc.text_block(KIND.get(label, "other"), content, box)
        if b2 is not None:
            blocks.append(b2)
    return blocks


class Reader:
    def __init__(self, variant: str, models_dir: Path, device: str) -> None:
        if variant not in ("page-ocr", "pipeline"):
            raise SystemExit("variant must be page-ocr or pipeline")
        self.variant = variant
        self.models_dir = models_dir
        self.device = device
        self.models: list[dict[str, Any]] = []
        self.model: Any = None
        self.processor: Any = None
        self.pipe: Any = None
        self.dtype: Any = None
        self.tokens = 0

    def load(self) -> None:
        if self.variant == "pipeline":
            self._load_pipeline()
            return
        import vlm
        from transformers import AutoModelForImageTextToText, AutoProcessor

        path, self.models = vlm.fetch(REPO, REVISION, self.models_dir)
        dev, self.dtype = vlm.device_dtype(self.device)
        self.device = dev
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=self.dtype).to(dev).eval()

    def _load_pipeline(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(self.models_dir)
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from importlib.metadata import version

        if version("paddleocr") != PADDLEOCR_VERSION:
            raise SystemExit(f"paddleocr {PADDLEOCR_VERSION} required, found {version('paddleocr')}")
        from paddleocr import PaddleOCRVL

        self.pipe = PaddleOCRVL(pipeline_version="v1.8", engine="transformers",
                                device="gpu:0" if self.device == "cuda" else "cpu",
                                use_doc_orientation_classify=False, use_doc_unwarping=False)
        root = self.models_dir / "official_models"
        if root.is_dir():
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                files = irisdoc.tree_files(d)
                self.models.append({"name": d.name, "version": f"paddleocr-{PADDLEOCR_VERSION}",
                                    "sizeBytes": sum(f["size"] for f in files), "files": files,
                                    "licence": "Apache-2.0"})

    def info(self) -> irisdoc.ReaderInfo:
        if self.variant == "pipeline":
            return irisdoc.ReaderInfo("paddleocr-vl-1.8-pipeline", f"paddleocr {PADDLEOCR_VERSION}", self.models,
                                      THRESHOLD, {"pipeline_version": "v1.8", "engine": "transformers",
                                                  "confidence": "none exposed", "device": self.device})
        return irisdoc.ReaderInfo("paddleocr-vl-1.8", "transformers", self.models, THRESHOLD,
                                  {"prompt": PROMPT, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
                                   "mode": "whole page, no layout model", "dtype": str(self.dtype),
                                   "device": self.device})

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        width, height = irisdoc.image_size(image)
        if self.variant == "pipeline":
            res = list(self.pipe.predict(str(image)))
            return width, height, vl_blocks(res[0].json["res"] if res else {}, width, height)
        import vlm

        img = vlm.rgb(image)
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        raw = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                 return_dict=True, return_tensors="pt")
        inputs = vlm.to_device(raw, self.device, self.dtype)
        text, conf, n = vlm.generate(self.model, inputs, self.processor.tokenizer, MAX_NEW_TOKENS)
        self.tokens = n
        return width, height, irisdoc.markup_blocks(text, conf)


def main(argv: list[str] | None = None) -> int:
    ap = irisdoc.common_args(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    r = Reader(a.variant or "page-ocr", a.models_dir or Path("models"), a.device)
    if a.fetch_only or a.describe:
        r.load()
        print(r.info().name, [m["name"] for m in r.models])
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")

    def extra() -> dict[str, Any]:
        out: dict[str, Any] = {"newTokens": r.tokens} if r.variant == "page-ocr" else {}
        try:
            import torch

            if torch.cuda.is_available():
                out["peakGpuMemoryBytes"] = int(torch.cuda.max_memory_allocated())
        except ImportError:
            pass
        return out

    return irisdoc.run_pages(r.info, r.load, r.read, a, extra)


if __name__ == "__main__":
    raise SystemExit(main())
