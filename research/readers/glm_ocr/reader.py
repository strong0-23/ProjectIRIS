"""GLM-OCR (Z.ai, MIT): whole page -> Markdown/HTML text, read with transformers.

Prompt "Text Recognition:" (one of the model card's document prompts) on the whole page, greedy,
up to 8192 new tokens. This is the model alone; GLM-OCR's official SDK first runs the
PP-DocLayoutV3 layout model and prompts per region (a possible part-2 run). The answer is parsed
by ``irisdoc.markup_blocks``: HTML ``<table>`` and Markdown pipe tables -> table blocks, other
lines -> paragraph lines (Markdown markers dropped). No boxes.

Confidence: per word / cell, the lowest probability of the tokens that produced it; declared
threshold 0.5 (a prior, not tuned). Weights: ``zai-org/GLM-OCR`` at commit ``REVISION``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402
import vlm  # noqa: E402

REPO = "zai-org/GLM-OCR"
REVISION = "2e85a62840ccac27daa451df36c736c4636b8628"
PROMPT = "Text Recognition:"
MAX_NEW_TOKENS = 8192
THRESHOLD = 0.5


def model_class() -> Any:
    import transformers

    return getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText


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
        from transformers import AutoProcessor

        path, self.models = vlm.fetch(REPO, REVISION, self.models_dir)
        dev, self.dtype = vlm.device_dtype(self.device)
        self.device = dev
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = model_class().from_pretrained(path, dtype=self.dtype).to(dev).eval()

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo("glm-ocr", "transformers", self.models, THRESHOLD,
                                  {"prompt": PROMPT, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
                                   "mode": "whole page, no layout model", "dtype": str(self.dtype),
                                   "device": self.device})

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        img = vlm.rgb(image)
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        raw = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                 return_dict=True, return_tensors="pt")
        inputs = vlm.to_device(raw, self.device, self.dtype)
        text, conf, n = vlm.generate(self.model, inputs, self.processor.tokenizer, MAX_NEW_TOKENS)
        self.tokens = n
        return img.width, img.height, irisdoc.markup_blocks(text, conf)


def main(argv: list[str] | None = None) -> int:
    ap = irisdoc.common_args(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    r = Reader(a.models_dir or Path("models"), a.device)
    if a.fetch_only or a.describe:
        r.load()
        print(r.info().name, [m["version"] for m in r.models])
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")
    return irisdoc.run_pages(r.info, r.load, r.read, a, lambda: vlm.gpu_extra() | {"newTokens": r.tokens})


if __name__ == "__main__":
    raise SystemExit(main())
