"""PaddleOCR-VL-1.8 (Baidu, Apache-2.0; released 3 Dec 2026): document VLM, the model alone.

Run through transformers' own implementation (the repository's Python files are not executed) with
the prompt "OCR:" on the whole page, greedy, up to 8192 new tokens; the answer is parsed by
``irisdoc.markup_blocks`` (HTML/Markdown tables -> table blocks, other lines -> paragraphs). The
model card recommends the official pipeline (a layout model, then the VLM per region) for page-level
parsing and documents the transformers path for element-level recognition, so this mode may
under-rate the model. The official pipeline is not run: its packages install LGPL dependencies
(decision D1 of 15 Dec 2026, DECISIONS E23). Confidence per word / cell from token probabilities;
declared threshold 0.5 (a prior).

Weights: ``PaddlePaddle/PaddleOCR-VL-1.8`` at a pinned commit; sizes and SHA-256 recorded.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402

REPO = "PaddlePaddle/PaddleOCR-VL-1.8"
REVISION = "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5"
PROMPT = "OCR:"
MAX_NEW_TOKENS = 8192
THRESHOLD = 0.5


class Reader:
    def __init__(self, models_dir: Path, device: str) -> None:
        self.models_dir = models_dir
        self.device = device
        self.models: list[dict[str, Any]] = []
        self.model: Any = None
        self.processor: Any = None
        self.dtype: Any = None
        self.tokens = 0

    def load(self) -> None:
        import vlm
        from transformers import AutoModelForImageTextToText, AutoProcessor

        path, self.models = vlm.fetch(REPO, REVISION, self.models_dir)
        dev, self.dtype = vlm.device_dtype(self.device)
        self.device = dev
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=self.dtype).to(dev).eval()

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo("paddleocr-vl-1.8", "transformers", self.models, THRESHOLD,
                                  {"prompt": PROMPT, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
                                   "mode": "whole page, no layout model", "dtype": str(self.dtype),
                                   "device": self.device})

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        import vlm

        width, height = irisdoc.image_size(image)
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
    r = Reader(a.models_dir or Path("models"), a.device)
    if a.fetch_only or a.describe:
        r.load()
        print(r.info().name, [m["name"] for m in r.models])
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")

    def extra() -> dict[str, Any]:
        import vlm

        return {"newTokens": r.tokens} | vlm.gpu_extra()

    return irisdoc.run_pages(r.info, r.load, r.read, a, extra)


if __name__ == "__main__":
    raise SystemExit(main())
