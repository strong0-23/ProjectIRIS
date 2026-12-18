"""GLM-OCR (Z.ai, MIT), read with transformers in one of two modes (``--variant``).

- ``whole`` (candidate ``glm-ocr``, the default): the whole page -> Markdown/HTML text with the prompt "Text
  Recognition:" (one of the model card's document prompts), up to 8192 new tokens. The model alone.
- ``regions`` (candidate ``glm-ocr-regions``, DECISIONS E32): region by region through ``_common/regions.py``,
  the same pipeline as PaddleOCR-VL-1.8, with the card's prompt for each kind: "Text Recognition:", "Table
  Recognition:" and "Formula Recognition:". The card strongly recommends GLM-OCR's official toolkit, which works
  this way; its generation settings are used (``glmocr/config.yaml``, commit 0288f96; read, not installed):
  greedy, up to 8192 new tokens, repetition penalty 1.1. The toolkit's layout model is PP-DocLayoutV3; here it is
  PP-DocLayoutV4, so that both region readers differ only in the VLM.

The answer is parsed by ``irisdoc.markup_blocks``: HTML ``<table>`` and Markdown pipe tables -> table
blocks, other lines -> paragraph lines (Markdown markers dropped). Boxes only in ``regions`` mode.

Confidence: per word / cell, the lowest probability of the tokens that produced it; declared
threshold 0.5 (a prior, not tuned). Weights: ``zai-org/GLM-OCR`` at commit ``REVISION``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402
import regions  # noqa: E402
import vlm  # noqa: E402

REPO = "zai-org/GLM-OCR"
REVISION = "2e85a62840ccac27daa451df36c736c4636b8628"
PROMPT = "Text Recognition:"
PROMPTS = {"text": PROMPT, "table": "Table Recognition:", "formula": "Formula Recognition:"}
VARIANTS = {"whole": "glm-ocr", "regions": "glm-ocr-regions"}
MAX_NEW_TOKENS = 8192
REPETITION_PENALTY = 1.1  # regions mode only
THRESHOLD = 0.5


def model_class() -> Any:
    import transformers

    return getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText


class Reader:
    def __init__(self, models_dir: Path, device: str, variant: str = "whole") -> None:
        if variant not in VARIANTS:
            raise SystemExit(f"unknown variant {variant!r}; known: {tuple(VARIANTS)}")
        self.name = VARIANTS[variant]
        self.models_dir = models_dir
        self.device = device
        self.models: list[dict[str, Any]] = []
        self.pipeline = regions.RegionReader(models_dir, PROMPTS) if variant == "regions" else None
        self.model: Any = None
        self.processor: Any = None
        self.dtype: Any = None
        self.tokens = 0

    def load(self) -> None:
        from transformers import AutoProcessor

        path, self.models = vlm.fetch(REPO, REVISION, self.models_dir)
        self.device, self.dtype = vlm.device_dtype(self.device)
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = model_class().from_pretrained(path, dtype=self.dtype).to(self.device).eval()
        if self.pipeline:
            self.models = self.models + self.pipeline.load(self.device)

    def info(self) -> irisdoc.ReaderInfo:
        common = {"max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "dtype": str(self.dtype),
                  "device": self.device}
        mode: dict[str, Any] = {"prompt": PROMPT, "mode": "whole page, no layout model"}
        if self.pipeline:
            mode = self.pipeline.settings() | {"repetition_penalty": REPETITION_PENALTY}
        return irisdoc.ReaderInfo(self.name, "transformers", self.models, THRESHOLD, mode | common)

    def ask(self, img: Any, prompt: str, **options: Any) -> tuple[str, list[float]]:
        text, conf, n = vlm.ask(self.model, self.processor, img, prompt, self.device, self.dtype, MAX_NEW_TOKENS,
                                **options)
        self.tokens += n
        return text, conf

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        img = vlm.rgb(image)
        self.tokens = 0
        if self.pipeline:
            return img.width, img.height, self.pipeline.read(
                img, lambda part, prompt: self.ask(part, prompt, repetition_penalty=REPETITION_PENALTY))
        return img.width, img.height, irisdoc.markup_blocks(*self.ask(img, PROMPT))

    def extra(self) -> dict[str, Any]:
        more = {"outsideRegions": self.pipeline.counts} if self.pipeline else {}
        return vlm.gpu_extra() | {"newTokens": self.tokens} | more


def main(argv: list[str] | None = None) -> int:
    ap = irisdoc.common_args(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    r = Reader(a.models_dir or Path("models"), a.device, a.variant or "whole")
    if a.fetch_only or a.describe:
        r.load()
        print(r.info().name, [m["version"] for m in r.models])
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")
    return irisdoc.run_pages(r.info, r.load, r.read, a, r.extra)


if __name__ == "__main__":
    raise SystemExit(main())
