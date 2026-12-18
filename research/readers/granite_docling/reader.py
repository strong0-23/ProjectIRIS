"""Granite-Docling-258M (IBM, Apache-2.0): whole page -> DocTags, read with transformers.

Settings are those of the model card and of Docling's own preset for this model: prompt "Convert this
page to docling.", greedy, up to 8192 new tokens, half precision on the GPU, key-value cache on (the
weights' ``generation_config.json`` switches it off), stop at ``</doctag>``; page images as the
processor prepares them (longest edge 2048, tiles of 512). Docling's preset has no guard against
repeated text and neither does this reader: on photos and forms the model often falls into a loop and
runs to the token limit (docs/DECISIONS.md E30).

The DocTags answer is parsed by ``irisdoc.parse_doctags``: text leaves become blocks (titles and
section headers -> heading, list items -> list, page header/footer -> other, the rest ->
paragraph) with their ``<loc_*>`` boxes (0..500 grid) scaled to page pixels; ``<otsl>`` tables
become table blocks with spans from ``lcel``/``ucel``/``xcel``.

Confidence: per word, the lowest probability of the tokens that produced it (``vlm.generate``);
declared threshold 0.5 (a prior, not tuned on our data). Weights: ``ibm-granite/granite-docling-258M``
at commit ``REVISION`` (licence tag checked before download, files hashed after).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402
import vlm  # noqa: E402

REPO = "ibm-granite/granite-docling-258M"
REVISION = "982fe3b40f2fa73c365bdb1bcacf6c81b7184bfe"
PROMPT = "Convert this page to docling."
MAX_NEW_TOKENS = 8192
STOP = "</doctag>"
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
        from transformers import AutoModelForImageTextToText, AutoProcessor

        path, self.models = vlm.fetch(REPO, REVISION, self.models_dir)
        dev, self.dtype = vlm.device_dtype(self.device)
        self.device = dev
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=self.dtype).to(dev).eval()

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo("granite-docling-258m", "transformers", self.models, THRESHOLD,
                                  {"prompt": PROMPT, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
                                   "use_cache": True, "stop": STOP, "dtype": str(self.dtype), "device": self.device})

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        img = vlm.rgb(image)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = vlm.to_device(self.processor(text=prompt, images=[img], return_tensors="pt"), self.device, self.dtype)
        text, conf, n = vlm.generate(self.model, inputs, self.processor.tokenizer, MAX_NEW_TOKENS, stop=STOP,
                                    use_cache=True)
        self.tokens = n
        return img.width, img.height, irisdoc.doctags_blocks(text, img.width, img.height, conf)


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
