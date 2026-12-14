"""PP-OCRv6 (tiny / small / medium) detection + recognition as ONNX, run by RapidOCR.

RapidOCR (Apache-2.0) ships PaddleOCR's PP-OCRv6 models converted to ONNX and runs them with
ONNX Runtime: the same runtime the engine would use (E4). ``small`` is inside the PyPI wheel;
``tiny`` and ``medium`` are downloaded by RapidOCR from its ModelScope repository, revision
``v3.10.0``, and checked against the SHA-256 pinned in the wheel's ``default_models.yaml``
(``PINNED`` below repeats them; the reader refuses a file that differs).

Mapping: each detected text line -> one ``paragraph`` block with one line; words from RapidOCR's
word boxes with their own scores (``return_word_box``). Line order is RapidOCR's (top to bottom).
No layout, tables or key-values: a pure text reader like the Tesseract baseline.

Confidence: RapidOCR's recognition score (0..1). RapidOCR normally drops lines scoring under
``text_score = 0.5``; here every line is kept (``text_score = 0``) and the same 0.5 is declared as
the confidence threshold, so doubtful lines are shown as doubtful instead of silently omitted (E3).
The threshold is the library's own default, not tuned on our data.

Runs on CPU (``--device cpu``; the ONNX models are small). No network access except RapidOCR's
own download of the pinned tiny/medium files on first use (``--fetch-only``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_common"))

import irisdoc  # noqa: E402

RAPIDOCR_VERSION = "3.10.1"
THRESHOLD = 0.5
PINNED = {
    "tiny": {"det": "f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5",
             "rec": "e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b"},
    "small": {"det": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
              "rec": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"},
    "medium": {"det": "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
               "rec": "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b"},
}
CLS_SHA256 = "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"


class Reader:
    def __init__(self, variant: str, models_dir: Path | None) -> None:
        if variant not in PINNED:
            raise SystemExit(f"unknown variant {variant!r}; known: {sorted(PINNED)}")
        self.variant = variant
        self.models_dir = models_dir
        self.engine: Any = None
        self.model_files: list[dict[str, Any]] = []

    def load(self) -> None:
        from importlib.metadata import version

        from rapidocr import RapidOCR
        from rapidocr.utils.typings import ModelType, OCRVersion

        if version("rapidocr") != RAPIDOCR_VERSION:
            raise SystemExit(f"rapidocr {RAPIDOCR_VERSION} required, found {version('rapidocr')}")
        params: dict[str, Any] = {
            "Global.text_score": 0.0,
            "Global.log_level": "warning",
            "Det.ocr_version": OCRVersion.PPOCRV6, "Det.model_type": ModelType(self.variant),
            "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_type": ModelType(self.variant),
        }
        if self.models_dir is not None and self.variant != "small":
            self.models_dir.mkdir(parents=True, exist_ok=True)
            params["Global.model_root_dir"] = str(self.models_dir)
        self.engine = RapidOCR(params=params)
        # RapidOCR 3.10.1 loads (and downloads) a model on its first use; load all three now, so that
        # --fetch-only fetches them and the files can be checked before any page is read.
        for load_model in (self.engine._load_det_model, self.engine._load_cls_model, self.engine._load_rec_model):
            load_model()
        self.model_files = self._check_models(Path(str(self.engine.cfg.Global.model_root_dir)))

    def _check_models(self, root: Path) -> list[dict[str, Any]]:
        """Verify the SHA-256 of the det/rec/cls files RapidOCR loaded from ``root`` against PINNED."""
        found = []
        want = {f"PP-OCRv6_det_{self.variant}.onnx": PINNED[self.variant]["det"],
                f"PP-OCRv6_rec_{self.variant}.onnx": PINNED[self.variant]["rec"],
                "ch_ppocr_mobile_v2.0_cls_mobile.onnx": CLS_SHA256}
        for name, sha in want.items():
            path = root / name
            if not path.is_file():
                raise SystemExit(f"model file {name} not found after loading")
            got = irisdoc.sha256_file(path)
            if got != sha:
                raise SystemExit(f"{name}: sha256 {got} differs from the pinned {sha}")
            found.append({"name": name, "version": f"rapidocr-{RAPIDOCR_VERSION}", "sizeBytes": path.stat().st_size,
                          "sha256": sha, "licence": "Apache-2.0"})
        return found

    def info(self) -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo(
            name=f"ppocrv6-{self.variant}-rapidocr", version=f"rapidocr {RAPIDOCR_VERSION}",
            models=self.model_files, confidence_threshold=THRESHOLD,
            settings={"text_score": 0.0, "det": f"PP-OCRv6_det_{self.variant}",
                      "rec": f"PP-OCRv6_rec_{self.variant}", "cls": "ch_ppocr_mobile_v2.0_cls",
                      "runtime": "onnxruntime"})

    def read(self, image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        width, height = irisdoc.image_size(image)
        res = self.engine(str(image), return_word_box=True)
        blocks: list[dict[str, Any]] = []
        if res.txts is None:
            return width, height, blocks
        word_results = res.word_results or [()] * len(res.txts)
        for text, score, box, wr in zip(res.txts, res.scores, res.boxes, word_results, strict=False):
            if not str(text).strip():
                continue
            words = [irisdoc.make_word(str(w[0]), irisdoc.clamp_box(irisdoc.points_to_box(w[2]), width, height),
                                       float(w[1]))
                     for w in (wr or ()) if str(w[0]).strip()]
            if not words or " ".join(w["text"] for w in words).split() != str(text).split():
                # Word boxes missing or not matching the line text: words inherit the line score.
                words = irisdoc.words_with_confidence(str(text), None)
                for w in words:
                    w["confidence"] = float(score)
            lbox = irisdoc.clamp_box(irisdoc.points_to_box(box), width, height)
            line = irisdoc.make_line(" ".join(str(text).split()), lbox, float(score), words)
            blocks.append(irisdoc.make_block("paragraph", [line], lbox, float(score)))
        return width, height, blocks


def main(argv: list[str] | None = None) -> int:
    ap = irisdoc.common_args(__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    r = Reader(a.variant or "small", a.models_dir)
    if a.fetch_only or a.describe:
        r.load()
        print(r.info())
        return 0
    if a.pages is None or a.out is None:
        ap.error("--pages and --out are required")
    return irisdoc.run_pages(r.info, r.load, r.read, a)


if __name__ == "__main__":
    raise SystemExit(main())
