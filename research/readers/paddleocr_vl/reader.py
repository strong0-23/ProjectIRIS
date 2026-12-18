"""PaddleOCR-VL-1.8 (Baidu, Apache-2.0; released 3 Dec 2026): document VLM, read region by region.

The model card documents whole pages only as the official pipeline: the layout model PP-DocLayoutV4
finds the regions and their reading order, then the VLM reads each region with the prompt for its
kind. Reading a whole page with one "OCR:" prompt, as this reader did at first, is not documented:
it returned no tables and looped on some pages (docs/DECISIONS.md E30).

The pipeline is ``_common/regions.py``, with PaddleX's settings and a safety net for text outside the
regions (E32). The official packages are not installed (E23): all models run through transformers' own
implementations (the repositories' Python files are not executed) or ONNX Runtime.

- prompts "OCR:", "Table Recognition:" and "Formula Recognition:"; greedy, at most 4096 new tokens,
  key-value cache on; region images of 112,896 to 1,003,520 pixels (the processor's default).

Tables come back as OTSL and become table blocks, formulas stay LaTeX, the rest is parsed by
``irisdoc.markup_blocks``. Confidence per word / cell from token probabilities; declared threshold
0.5 (a prior). Weights: every repository at a pinned commit; sizes and SHA-256 recorded.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402
import regions  # noqa: E402
import vlm  # noqa: E402

REPO = "PaddlePaddle/PaddleOCR-VL-1.8"
REVISION = "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5"
PROMPTS = {"text": "OCR:", "table": "Table Recognition:", "formula": "Formula Recognition:"}
MAX_NEW_TOKENS = 4096
THRESHOLD = 0.5


class Reader:
    def __init__(self, models_dir: Path, device: str) -> None:
        self.models_dir = models_dir
        self.device = device
        self.models: list[dict[str, Any]] = []
        self.pipeline = regions.RegionReader(models_dir, PROMPTS)
        self.model: Any = None
        self.processor: Any = None
        self.dtype: Any = None
        self.tokens = 0

    def load(self) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        path, models = vlm.fetch(REPO, REVISION, self.models_dir)
        self.device, self.dtype = vlm.device_dtype(self.device)
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=self.dtype).to(self.device).eval()
        self.models = models + self.pipeline.load(self.device)

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo("paddleocr-vl-1.8", "transformers", self.models, THRESHOLD,
                                  self.pipeline.settings() | {
                                      "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "use_cache": True,
                                      "dtype": str(self.dtype), "device": self.device})

    def ask(self, img: Any, prompt: str) -> tuple[str, list[float]]:
        text, conf, n = vlm.ask(self.model, self.processor, img, prompt, self.device, self.dtype, MAX_NEW_TOKENS,
                                use_cache=True)
        self.tokens += n
        return text, conf

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        img = vlm.rgb(image)
        self.tokens = 0
        return img.width, img.height, self.pipeline.read(img, self.ask)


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
    return irisdoc.run_pages(r.info, r.load, r.read, a,
                             lambda: vlm.gpu_extra() | {"newTokens": r.tokens, "outsideRegions": r.pipeline.counts})


if __name__ == "__main__":
    raise SystemExit(main())
