"""Florence-2 base / large (Microsoft, MIT): ``<OCR_WITH_REGION>`` text lines with boxes.

Runs the native transformers port (``Florence2ForConditionalGeneration``) with the converted
checkpoints ``florence-community/Florence-2-base`` and ``-large`` (MIT, the transformers team's
conversion of Microsoft's weights; no ``trust_remote_code``). Task ``<OCR_WITH_REGION>``,
greedy (the card's example uses 3 beams; greedy gives token probabilities), up to 1024 new
tokens (Florence-2's trained output length: dense pages are cut off, which shows as missed words).

The raw answer (special tokens kept) is parsed by ``irisdoc.florence_regions``: each region's
text with 8 ``<loc_*>`` values (quad on a 0..999 grid) -> one line with its box. No tables or
layout. Confidence per word from token probabilities; declared threshold 0.5 (a prior).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402
import vlm  # noqa: E402

REPOS = {"base": ("florence-community/Florence-2-base", "00921df66db728a9ceb750f5eca43e5c203a2051"),
         "large": ("florence-community/Florence-2-large", "4271c66b88cdbc05735372ec13b2360108de5317")}
TASK = "<OCR_WITH_REGION>"
MAX_NEW_TOKENS = 1024
THRESHOLD = 0.5


def regions_to_blocks(text: str, conf: list[float] | None, width: int, height: int) -> list[dict[str, Any]]:
    blocks = []
    for region_text, q, start in irisdoc.florence_regions(text):
        xs = [(v + 0.5) / 1000 * width for v in q[0::2]]
        ys = [(v + 0.5) / 1000 * height for v in q[1::2]]
        box = irisdoc.clamp_box([min(xs), min(ys), max(xs), max(ys)], width, height)
        words = irisdoc.words_with_confidence(region_text, conf, start)
        confs = [w["confidence"] for w in words if w["confidence"] is not None]
        line = irisdoc.make_line(" ".join(region_text.split()), box, min(confs) if confs else None, words)
        blocks.append(irisdoc.make_block("paragraph", [line], box, line["confidence"]))
    return blocks


class Reader:
    def __init__(self, variant: str, models_dir: Path, device: str) -> None:
        if variant not in REPOS:
            raise SystemExit(f"variant must be one of {sorted(REPOS)}")
        self.variant = variant
        self.models_dir = models_dir
        self.device = device
        self.models: list[dict[str, Any]] = []
        self.model: Any = None
        self.processor: Any = None
        self.dtype: Any = None
        self.tokens = 0

    def load(self) -> None:
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        repo, rev = REPOS[self.variant]
        path, self.models = vlm.fetch(repo, rev, self.models_dir)
        dev, self.dtype = vlm.device_dtype(self.device)
        self.device = dev
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = Florence2ForConditionalGeneration.from_pretrained(path, dtype=self.dtype).to(dev).eval()

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo(f"florence2-{self.variant}", "transformers", self.models, THRESHOLD,
                                  {"task": TASK, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
                                   "dtype": str(self.dtype), "device": self.device})

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        img = vlm.rgb(image)
        inputs = vlm.to_device(self.processor(text=TASK, images=img, return_tensors="pt"), self.device, self.dtype)
        text, conf, n = vlm.generate(self.model, inputs, self.processor.tokenizer, MAX_NEW_TOKENS)
        self.tokens = n
        return img.width, img.height, regions_to_blocks(text, conf, img.width, img.height)


def main(argv: list[str] | None = None) -> int:
    ap = irisdoc.common_args(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    r = Reader(a.variant or "base", a.models_dir or Path("models"), a.device)
    if a.fetch_only or a.describe:
        r.load()
        print(r.info().name, [m["version"] for m in r.models])
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")
    return irisdoc.run_pages(r.info, r.load, r.read, a, lambda: vlm.gpu_extra() | {"newTokens": r.tokens})


if __name__ == "__main__":
    raise SystemExit(main())
