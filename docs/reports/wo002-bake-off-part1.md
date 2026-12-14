# WO-002 model bake-off, part 1: licences, readers, sandbox runs, owner GPU kit

Part 1 of issue #2 (coding agent, 14 Dec 2026). Status: **part 1 complete**. The owner's GPU run
is pending. Held-out runs, finalists, ONNX conversions and the E4 recommendation are part 2. Four
decisions are open (D1-D4, below).

## Scope of this run (narrowed by the orchestrator)

The orchestrator narrowed issue #2 for this run, for practical reasons:

1. Licences first, for every candidate (code and weights, with the URL read).
2. One reader per candidate (`research/readers/<name>/`), writing the document model the harness
   scores, with confidence where the model gives it and a declared threshold; pinned packages and
   weights; no data sent anywhere.
3. Run what the sandbox can reach (Linux, 2 CPU cores, no GPU; PyPI, npm and GitHub only) on the
   dev split, CPU only.
4. A run kit for the owner's Windows GPU PC for everything else.
5. This report. Nothing on held-out pages (finalists are run on held-out later, by the owner).

Out of scope for part 1: finalists, held-out numbers, ONNX conversion attempts, `onnxruntime-web` /
`onnxruntime-node` trials, the E4 recommendation. The issue's acceptance line (held-out numbers and
a recommendation) is therefore **not** met by part 1, by design.

## Network facts in the sandbox (checked once per host)

| host | answer | used for |
|---|---|---|
| pypi.org, files.pythonhosted.org | reachable | packages; RapidOCR's wheel carries PP-OCRv6 small as ONNX |
| registry.npmjs.org | reachable | not needed in part 1 |
| github.com | git clone of public repositories only; web pages and release downloads refused (403, "access to this repository is not enabled for this session") | read licences from cloned repositories |
| huggingface.co | refused (proxy 403) | - |
| paddle-model-ecology.bj.bcebos.com, paddleocr.bj.bcebos.com (Baidu BOS) | refused | - |
| modelscope.cn / www.modelscope.cn, git.aistudio.baidu.com, aistudio.baidu.com | refused | - |
| doctr-static.mindee.com | refused | - |

No mirrors or workarounds were used. Model cards on huggingface.co and paddleocr.ai documentation
pages were read with the web-fetch tool (which runs outside the sandbox); GitHub web pages needed
an approval that could not be given during this run, so licences there were read from shallow git
clones instead. Three web pages could not be fetched at all: `https://github.com/mindee/doctr` and
`https://github.com/tesseract-ocr/tessdata_best` (approval not answered), and
`https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/PP-StructureV3.html` (same). The facts
they would have given were taken from the repositories and the released packages instead.

The Hugging Face commits pinned in the readers (Granite-Docling, GLM-OCR, Florence-2 base and
large) were read from the Hub API through the web-fetch tool, which served copies stored between
September and November 2026. They are real commits but may not be the newest. PaddleOCR-VL-1.8's
API answer failed, so that reader asks for `main` and records the commit it downloads.

## Licences (O4)

Read 14 Dec 2026. "Repo" = the LICENSE file at the cloned commit; "card" = the Hugging Face
model card's licence tag; "PyPI" = the package metadata.

| candidate | code licence (where read) | weights licence (where read) | O4 |
|---|---|---|---|
| Tesseract 5 (baseline) | Apache-2.0 (repo `tesseract-ocr/tesseract` @ 1a8d2092, LICENSE) | Apache-2.0 (`tesseract-ocr/tessdata_fast` @ 87416418 and `tessdata_best` @ e12c65a9, LICENSE) | clear |
| PP-OCRv6 tiny / small / medium (det + rec) | PaddleOCR Apache-2.0 (repo `PaddlePaddle/PaddleOCR` @ 5cf92330, LICENSE; PyPI paddleocr 3.8.0) | Apache-2.0 (cards: huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det, .../PP-OCRv6_medium_rec, .../PP-OCRv6_tiny_det_onnx) | clear |
| RapidOCR 3.10.1 (runs the PP-OCRv6 ONNX files; added, see below) | Apache-2.0 (PyPI rapidocr 3.10.1) | ONNX conversions of the PaddleOCR models above (Apache-2.0), in the wheel / RapidAI ModelScope repo | clear |
| PP-StructureV3 layout and table models: PP-DocLayout_plus-L, SLANeXt_wired, RT-DETR-L wired/wireless table cell det (+ SLANet_plus, PP-LCNet classifiers, PP-DocBlockLayout) | Apache-2.0 (paddleocr, paddlex 3.8.0 on PyPI) | Apache-2.0 (cards: huggingface.co/PaddlePaddle/PP-DocLayout_plus-L, .../SLANeXt_wired, .../RT-DETR-L_wired_table_cell_det; the others are the same publisher and family, not opened one by one) | models clear; **Python packages pull LGPL dependencies: Decision needed (D1)** |
| docTR 1.2.0 (fast_base, crnn_vgg16_bn, lw_detr_s, tablecenternet) | Apache-2.0 (repo `mindee/doctr` @ badecf1a, LICENSE; PyPI python-doctr 1.2.0) | no separate weights licence; published by the project, whose README says "Distributed under the Apache 2.0 License" (repo README) | clear in practice; **confirm (D3)** |
| Granite-Docling-258M | transformers Apache-2.0 | Apache-2.0 (card: huggingface.co/ibm-granite/granite-docling-258M) | clear |
| GLM-OCR (0.9B) | MIT (card: huggingface.co/zai-org/GLM-OCR; "model and code are MIT"; its SDK's layout model PP-DocLayoutV3 is Apache-2.0) | MIT (same card) | clear |
| PaddleOCR-VL **1.8** (latest; released 3 Dec 2026; PaddleX 3.8.0 already defaults to it) | Apache-2.0 (paddleocr) | Apache-2.0 (card: huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8; layout model card huggingface.co/PaddlePaddle/PP-DocLayoutV4: Apache-2.0) | model clear; pipeline variant behind D1 |
| Florence-2 base / large | transformers Apache-2.0 (native port `Florence2ForConditionalGeneration`) | MIT (cards: huggingface.co/microsoft/Florence-2-base, .../Florence-2-large; converted checkpoints huggingface.co/florence-community/Florence-2-base and -large: MIT) | clear |

Nothing was dropped on licence grounds: every model's weights are Apache-2.0 or MIT.

**Added candidate: RapidOCR as the runtime for PP-OCRv6.** Reason: RapidOCR (Apache-2.0) ships
PP-OCRv6's detection and recognition models as ONNX and runs them on ONNX Runtime, which is
exactly the path E4 proposes for the engine, and its wheel (on PyPI) carries the small models,
so PP-OCRv6 small is the only PP-OCRv6 variant the sandbox could run. It is labelled
`ppocrv6-<size>-rapidocr` everywhere so it is never mistaken for Paddle's own ONNX files (those
are used by the PP-StructureV3 reader). No other candidate was added.

**Reader dependencies.** For each reader environment the resolved package set was checked on
PyPI (14 Dec 2026):

- RapidOCR environment (installed and run here): Apache-2.0, MIT, BSD, MPL-2.0 (certifi, tqdm:
  file-level copyleft, no field-of-use or revenue terms). Clear.
- docTR and transformers environments (resolved for Windows / Python 3.13 with `uv pip compile`,
  59 packages): Apache-2.0, MIT, BSD, ISC, PSF-2.0, MPL-2.0 (tqdm). Clear. PyTorch's CUDA build on
  the owner's PC also brings NVIDIA's CUDA runtime libraries (free of charge, NVIDIA licence, not
  open source): **D4**.
- paddleocr 3.8.0 / paddlex 3.8.0 (installed here, 98 packages): four LGPL packages:
  `python-bidi` 0.6.12 (required even by plain `paddleocr`, via `paddlex[ocr-core]`), `crc32c`
  2.9.post0 (via Baidu's `bce-python-sdk`), `cssutils` 2.15.0 and `encutils` 1.0.0 (via
  `premailer`). E14 treated an LGPL package (inflate64) as not O4-clear. **D1.**

## Candidates: status

| candidate | path | status | why |
|---|---|---|---|
| tesseract | baseline | **ran here**, full dev (522 pages) | WO-001 reader |
| ppocrv6-small-rapidocr | fast | **ran here**, full dev (522 pages) | weights in the PyPI wheel |
| ppocrv6-tiny-rapidocr, ppocrv6-medium-rapidocr | fast | owner kit | weights on ModelScope (refused here) |
| doctr | fast | owner kit | weights on doctr-static.mindee.com / GitHub releases (refused here) |
| ppstructurev3-ppocrv6-{tiny,small,medium} | fast (layout + tables) | owner kit, **skipped until D1** | weights on Hugging Face / BOS / ModelScope / AI Studio (all refused); LGPL dependencies |
| granite-docling-258m | heavy | owner kit (subset) | Hugging Face only; GPU |
| glm-ocr | heavy | owner kit (subset) | Hugging Face only; GPU |
| paddleocr-vl-1.8 (model via transformers, whole page) | heavy | owner kit (subset) | Hugging Face only; GPU |
| paddleocr-vl-1.8-pipeline (official pipeline) | heavy | owner kit, **skipped until D1** | as above, plus LGPL dependencies |
| florence2-base, florence2-large | heavy | owner kit (subset) | Hugging Face only; GPU |
| dropped | - | none | all licences clear |

What was checked in the sandbox for the readers that could not run here: PaddleOCR 3.8.0 builds
`PPStructureV3(engine="onnxruntime")` and `PaddleOCRVL(pipeline_version="v1.8",
engine="transformers")` **without paddlepaddle installed**, up to the model download (which the
proxy refused on all four PaddleX sources). Every reader's output mapping is unit-tested on
synthetic model output. None of the owner-kit readers has been run on a real model: their first
real run is the owner's (the kit runs one page first and stops that candidate on failure).

## Dev results so far

Two readers ran in the sandbox on the **full dev split** (522 pages: 297 on O4-clear datasets and
own photos, 225 on evaluation-only datasets, reported apart per E11), CPU only, 2 cores. Columns
follow E7: silent errors first, then visible quality, then cost. Lower is better except flag
recall, order, TEDS and KV accuracy.

### Full dev split, per category (Tesseract baseline vs PP-OCRv6 small)

| Category | Reader | Pages | Silent words | Silent numbers | Silent cells | KV silent wrong | Missed words | Flag recall | False flags | CER | WER | Order | TEDS | TEDS-struct | KV acc | s/page | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | tesseract | 297 | 15.8% | 20.9% | 0.0% | 0 | 30.7% | 61.7% | 3.6% | 57.4% | 72.0% | 0.695 | 0.000 | 0.000 | 0.0% | 0.93 | 251 |
| ALL | ppocrv6-small-rapidocr | 297 | 9.6% | 16.2% | 0.0% | 0 | 16.9% | 11.4% | 0.0% | 20.7% | 27.8% | 0.754 | 0.000 | 0.000 | 0.0% | 3.83 | 941 |
| ALL [evaluation-only] | tesseract | 225 | 16.4% | 45.2% | 0.0% | 0 | 4.9% | 32.7% | 1.8% | 15.1% | 29.3% | 0.972 | 0.000 | 0.000 | 0.0% | 1.72 | 1046 |
| ALL [evaluation-only] | ppocrv6-small-rapidocr | 225 | 20.0% | 77.4% | 0.0% | 0 | 4.3% | 1.9% | 0.0% | 13.1% | 24.7% | 0.966 | 0.000 | 0.000 | 0.0% | 6.28 | 1213 |
| book-or-scanned-pages [evaluation-only] | tesseract | 90 | 15.0% | 50.8% | 0.0% | 0 | 2.6% | 30.3% | 2.0% | 10.1% | 24.1% | 0.983 | 0.000 | 0.000 | - | 2.38 | 1046 |
| book-or-scanned-pages [evaluation-only] | ppocrv6-small-rapidocr | 90 | 18.3% | 90.4% | 0.0% | 0 | 2.4% | 2.5% | 0.0% | 10.0% | 21.2% | 0.968 | 0.000 | 0.000 | - | 7.38 | 1213 |
| forms [evaluation-only] | tesseract | 45 | 22.5% | 45.1% | - | 0 | 15.5% | 43.3% | 6.0% | 33.7% | 55.3% | - | - | - | 0.0% | 0.52 | 43 |
| forms [evaluation-only] | ppocrv6-small-rapidocr | 45 | 23.1% | 53.8% | - | 0 | 12.4% | 2.3% | 0.0% | 19.4% | 36.0% | - | - | - | 0.0% | 2.78 | 730 |
| invoices | tesseract | 45 | 9.8% | 17.6% | - | 0 | 41.8% | 33.5% | 5.3% | 49.0% | 56.5% | - | - | - | 0.0% | 0.37 | 43 |
| invoices | ppocrv6-small-rapidocr | 45 | 6.8% | 12.7% | - | 0 | 42.8% | 4.1% | 0.0% | 45.8% | 49.8% | - | - | - | 0.0% | 2.00 | 730 |
| letters-and-reports | tesseract | 45 | 7.8% | 24.6% | - | 0 | 24.7% | 39.0% | 2.4% | 20.6% | 37.4% | - | - | - | - | 1.30 | 57 |
| letters-and-reports | ppocrv6-small-rapidocr | 45 | 7.2% | 27.3% | - | 0 | 19.4% | 3.1% | 0.0% | 13.3% | 26.8% | - | - | - | - | 5.45 | 730 |
| letters-and-reports [evaluation-only] | tesseract | 45 | 16.6% | 36.0% | 0.0% | 0 | 5.9% | 32.2% | 0.5% | 17.9% | 30.3% | 0.888 | 0.000 | 0.000 | - | 2.72 | 578 |
| letters-and-reports [evaluation-only] | ppocrv6-small-rapidocr | 45 | 21.8% | 70.7% | 0.0% | 0 | 5.3% | 1.0% | 0.0% | 16.4% | 27.3% | 0.914 | 0.000 | 0.000 | - | 9.16 | 1213 |
| phone-photos-hard | tesseract | 45 | 30.2% | 88.7% | - | 0 | 14.4% | 64.9% | 61.0% | 82.1% | 100.4% | 0.478 | - | - | - | 2.88 | 248 |
| phone-photos-hard | ppocrv6-small-rapidocr | 45 | 11.4% | 8.5% | - | 0 | 12.2% | 19.0% | 0.0% | 21.8% | 26.2% | 0.546 | - | - | - | 6.94 | 931 |
| receipts | tesseract | 57 | 13.5% | 18.6% | - | 0 | 50.3% | 67.9% | 2.7% | 72.6% | 92.3% | - | - | - | 0.0% | 0.65 | 177 |
| receipts | ppocrv6-small-rapidocr | 57 | 17.6% | 27.6% | - | 0 | 6.5% | 7.1% | 0.0% | 13.2% | 25.4% | - | - | - | 0.0% | 2.61 | 890 |
| screenshots [evaluation-only] | tesseract | 45 | 23.5% | 106.2% | 0.0% | 0 | 7.9% | 25.1% | 2.0% | 19.9% | 39.3% | 0.959 | 0.000 | 0.000 | - | 0.60 | 105 |
| screenshots [evaluation-only] | ppocrv6-small-rapidocr | 45 | 25.3% | 155.4% | 0.0% | 0 | 5.5% | 1.0% | 0.0% | 15.8% | 31.1% | 0.968 | 0.000 | 0.000 | - | 4.72 | 1213 |
| tables | tesseract | 105 | 3.1% | 3.0% | 0.0% | 0 | 81.1% | 80.5% | 38.7% | 87.4% | 96.8% | 0.884 | 0.000 | 0.000 | - | 0.34 | 251 |
| tables | ppocrv6-small-rapidocr | 105 | 12.6% | 13.7% | 0.0% | 0 | 4.5% | 5.4% | 0.0% | 12.4% | 17.8% | 0.907 | 0.000 | 0.000 | - | 3.26 | 941 |

### Fixed subset (rule `iris-wo002-subset/1`, 120 pages), headline rows

The owner kit runs the generative candidates on this subset, and every candidate is scored on it,
so these rows are what the heavy-path results will be compared with.

| Category | Reader | Pages | Silent words | Silent numbers | Silent cells | KV silent wrong | Missed words | Flag recall | False flags | CER | WER | Order | TEDS | TEDS-struct | KV acc | s/page | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | tesseract | 70 | 13.6% | 23.0% | 0.0% | 0 | 36.5% | 59.3% | 3.7% | 52.7% | 69.9% | 0.950 | 0.000 | 0.000 | 0.0% | 1.07 | 248 |
| ALL | ppocrv6-small-rapidocr | 70 | 8.6% | 16.4% | 0.0% | 0 | 25.8% | 17.2% | 0.0% | 24.4% | 36.1% | 0.715 | 0.000 | 0.000 | 0.0% | 4.22 | 941 |
| ALL [evaluation-only] | tesseract | 50 | 17.0% | 59.8% | 0.0% | 0 | 4.1% | 29.0% | 1.7% | 13.4% | 28.1% | 0.963 | 0.000 | 0.000 | 0.0% | 1.41 | 104 |
| ALL [evaluation-only] | ppocrv6-small-rapidocr | 50 | 20.7% | 90.1% | 0.0% | 0 | 3.7% | 1.8% | 0.0% | 12.8% | 24.8% | 0.981 | 0.000 | 0.000 | 0.0% | 5.81 | 1213 |

### What the numbers say (dev only; held-out decides, E2)

- **PP-OCRv6 small beats Tesseract on reading** in every O4-clear category: CER 20.7% vs 57.4%
  overall, with the largest gains on tables-as-text (12.4% vs 87.4%), receipts (13.2% vs 72.6%)
  and hard phone photos (21.8% vs 82.1%). It also misses far fewer words (16.9% vs 30.7%).
- **Silent errors** (O4-clear, all categories): 9.6% of words for PP-OCRv6 small vs 15.8% for
  Tesseract; silent numbers 16.2% vs 20.9%. On hard phone photos 11.4% vs 30.2% (numbers 8.5% vs
  88.7%). But in receipts (17.6% vs 13.5%), tables-as-text (12.6% vs 3.1%) and every
  evaluation-only category, PP-OCRv6 has *more* silent errors than Tesseract, because it reads
  text Tesseract does not read at all (Tesseract's errors there are mostly missed words, which
  are counted apart).
- **PP-OCRv6's confidence barely flags its own errors**: flag recall 11.4% (O4-clear) and 1.9%
  (evaluation-only), with 0% false flags. Its recognition scores are almost always above the
  declared 0.5, so nearly every wrong word is silent. Tesseract's confidences flag 62% of its
  errors. E3 needs the `verify` stage, or a threshold calibrated on dev, for PP-OCRv6. The
  threshold here is the library's default and was not tuned (E20).
- **No structure from either reader**: TEDS 0 and key-value accuracy 0. Neither produces tables
  or key-value pairs. "Silent cells 0.0%" means no predicted cells at all, not correct cells. The
  owner's 12 photos have key-value ground truth only, so a text-only reader gets no score there.
  Layout, tables and key-values come with PP-StructureV3 (behind D1), docTR and the generative
  readers on the owner's run.
- Silent-number rates above 100% (screenshots) are real. The denominator is ground-truth tokens
  with a digit, and inserted tokens with digits also count as wrong (E7).

## Cost

| reader | where | s/page mean (p50 / p95), O4-clear | s/page mean, eval-only | peak memory | model download | environment |
|---|---|---|---|---|---|---|
| tesseract 5.3.4 (`eng`) | sandbox, 2 CPU cores | 0.93 (0.41 / 3.47) | 1.72 | 251 MB (O4-clear) / 1,046 MB (eval-only); per-page `tesseract` process | 4.1 MB | system package |
| ppocrv6-small-rapidocr | sandbox, 2 CPU cores | 3.83 (3.00 / 7.72) | 6.28 | 941 MB / 1,213 MB; whole Python process with models loaded | 31.7 MB (det 9.9 + rec 21.2 + orientation cls 0.6) | 376 MB venv (onnxruntime, OpenCV, numpy, rapidocr) |

Model load for PP-OCRv6 small: 0.46 s. The peak memory figures are not like for like (a
per-page C++ process against a long-lived Python process). The sandbox has 2 cores, so the
owner's desktop CPU should be several times faster; the kit measures it there. The estimated
download for the owner-kit candidates is in `research/bakeoff/candidates.json` (about 8 GB in
total, 11 GB with the D1 candidates; the largest are GLM-OCR at about 2.7 GB and PaddleOCR-VL-1.8 at about 2 GB). Those are estimates
from the model sizes, not measured.

## ONNX availability (documentation and source only; no conversion tried in part 1)

| candidate | ONNX? | where it was read |
|---|---|---|
| Tesseract | no (LSTM in `.traineddata`; the browser route is tesseract.js, WASM) | - |
| PP-OCRv6 det/rec (tiny/small/medium) | **yes, official** (`PaddlePaddle/PP-OCRv6_*_onnx` on Hugging Face) and RapidOCR's conversions; **small ran on onnxruntime 1.32 (CPU, Python) in this run** | HF card PP-OCRv6_tiny_det_onnx; paddlex 3.8.0 `official_models.py` (`ONNX_SUPPORTED_MODELS`); this run |
| PP-StructureV3 layout + table models (PP-DocLayout_plus-L, PP-DocBlockLayout, SLANeXt, SLANet_plus, RT-DETR-L cell det, PP-LCNet classifiers, UVDoc), PP-DocLayoutV2/V3/V4 | **yes, official** `*_onnx` packages | paddlex 3.8.0 `ONNX_SUPPORTED_MODELS` |
| docTR | **export built in** (`doctr.models.utils.export_model_to_onnx`; `onnx` is a required dependency of python-doctr 1.2.0; the layout and table model modules contain ONNX code paths). OnnxTR exists on PyPI (0.10.0, Apache-2.0); not examined further | python-doctr 1.2.0 source; PyPI metadata |
| Granite-Docling-258M | card lists ONNX as an inference option but links no ONNX model | HF card |
| GLM-OCR | not mentioned | HF card |
| PaddleOCR-VL-1.8 | not mentioned; PaddleX 3.8.0 offers it as safetensors only (not in `ONNX_SUPPORTED_MODELS`) | HF card, paddleocr.ai VL-1.8 page, paddlex source |
| Florence-2 base/large | not mentioned on the cards | HF cards |

Runs in `onnxruntime-web` (WebGPU/WASM) or `onnxruntime-node`: not tried in part 1.

## Owner run kit

**Command** (Command Prompt in the repository folder, after `git pull`; the dev data must be
prepared on the PC as for WO-003/004):

```
py -3.14 research\bakeoff\bakeoff.py --dry-run --private-dir D:\IRIS-private
py -3.14 research\bakeoff\bakeoff.py --private-dir D:\IRIS-private
```

The full step-by-step and the options are in `research/bakeoff/README.md`. What it does:

1. Installs uv 0.13.15 (MIT/Apache-2.0, from PyPI) into `eval\.data\bakeoff\tools`, unless uv
   is already on PATH, and uses it to install a private **Python 3.13** into
   `eval\.data\bakeoff\python` (python-build-standalone, from GitHub). The owner's Python 3.14
   and PATH are not touched. Why 3.13: paddlepaddle 3.3.1 has no 3.14 wheels, and parts of the ML
   stack lag. The runner itself runs on 3.14 and needs only `research\eval\requirements.txt`.
2. Creates three environments (RapidOCR; docTR; one shared by the four transformers readers) from
   the pinned `requirements.txt` files. For PyTorch, `uv pip install --torch-backend auto` picks the
   CUDA build that matches the NVIDIA driver. The resolved package list is saved per candidate.
3. Downloads pinned weights into `eval\.data\bakeoff\models` (`--fetch-only`). Hugging Face
   repositories are downloaded only if their licence tag is on the O4 list, and every file's size
   and SHA-256 is recorded. RapidOCR's ONNX files must match the SHA-256 pinned in the reader.
4. Runs each candidate on one page first, then on its pages: `full` (522 dev pages plus any new
   own photos) for the fast path, `subset` (120) for the generative models. Model hubs are offline
   during reading (`HF_HUB_OFFLINE=1`), and peak GPU memory is polled with `nvidia-smi`.
5. Scores each candidate with `eval\score.py` on its pages and on the subset. It then prints one
   screen (candidate, status, silent words, CER, TEDS, s/page, RAM, VRAM) and writes
   `bakeoff-results-<date>.zip` (results.json, summary.md, environment, reader and GPU records:
   page IDs and numbers only) and `bakeoff-predictions-dev-<date>.zip` (predicted text of public
   dev pages; own photos only with `--include-private-predictions`).

**Resumable:** environments are marked when installed, weights are cached, and pages already read
are skipped, so after Ctrl+C or a reboot the same command continues. This was exercised in the
sandbox: the direct PP-OCRv6 small run was stopped by the sandbox's 30-minute background limit at
351 pages, and the kit then installed its own environment and finished the remaining 171.
**Dry run:** `--dry-run` lists environments, packages, weights, page counts and estimates, and
changes nothing. With the defaults (candidates behind D1 skipped) it estimates about **7 hours** of
reading: about 1 h for the fast path and about 6 h for the generative models on the subset.

| candidate | device | pages | est. s/page | est. VRAM | est. download |
|---|---|---|---|---|---|
| ppocrv6-tiny / small / medium-rapidocr | CPU | 522 | 0.6 / 1.5 / 4 | - | 20 / 30 / 140 MB |
| doctr | GPU | 522 | 0.8 | 3 GB | 350 MB |
| ppstructurev3-ppocrv6-tiny/small/medium (D1) | CPU (ONNX) | 522 | 6 / 7 / 10 | - | 900 MB shared + 60-150 MB |
| florence2-base / large | GPU | 120 | 6 / 10 | 2 / 4 GB | 0.5 / 1.6 GB |
| granite-docling-258m | GPU | 120 | 45 | 4 GB | 0.5 GB |
| glm-ocr | GPU | 120 | 60 | 7 GB | 2.7 GB |
| paddleocr-vl-1.8 (model alone, whole page) | GPU | 120 | 60 | 7 GB | 2 GB |
| paddleocr-vl-1.8-pipeline (D1) | GPU | 120 | 40 | 8 GB | 2.3 GB |

These estimates are rough (model sizes and published speeds, not measured on that PC). All are
well inside 16 GB of VRAM (O5).

**Untested parts of the kit** (no Windows machine and no GPU here): `uv python install` and
`--torch-backend auto` on Windows, the Windows peak-memory call (ctypes `GetProcessMemoryInfo`),
`nvidia-smi` polling, and every GPU and Hugging Face reader on a real model. Each candidate's
one-page self-test stops only that candidate on failure, and the logs are in
`eval\.data\bakeoff\runs\<name>\`. If a candidate fails, send its `fetch.log` or `reader.log`
(no page text is printed; set `IRIS_READER_TRACEBACK=1` for full tracebacks).

## Decision needed

- **D1: LGPL dependencies of paddleocr/paddlex (research only).** Any install of `paddleocr`
  3.8.0 pulls `python-bidi` (LGPL, via `paddlex[ocr-core]`), and the `doc-parser` extra adds
  `crc32c` (LGPL-2.1+, via Baidu's `bce-python-sdk`) and `cssutils`/`encutils` (LGPL-3.0+, via
  `premailer`). E14 judged an LGPL package not O4-clear. These would be research-only reader
  dependencies, never part of the engine: the engine would load the official PP-OCRv6 and
  PP-StructureV3 ONNX files with ONNX Runtime directly. Options: (a) allow them for research
  readers on the owner's PC only (then run with `--allow-lgpl-research-deps`); (b) refuse, and
  part 2 writes a PP-StructureV3 reader that loads the official `*_onnx` models with onnxruntime
  directly (no paddlex); (c) refuse and drop PP-StructureV3 and the PaddleOCR-VL pipeline. Until
  decided, the kit skips `ppstructurev3-*` and `paddleocr-vl-1.8-pipeline`.
- **D2: RapidOCR's ONNX as the PP-OCRv6 runtime in the bake-off.** The PP-OCRv6 det/rec numbers
  come from RapidOCR's conversions (pinned by SHA-256), not Paddle's own `*_onnx` files. Paddle's
  official files are used only inside PP-StructureV3 (D1). Confirm that this is acceptable as
  "PP-OCRv6" evidence, or ask for a byte comparison with the official ONNX files on the owner's
  run.
- **D3: docTR weights licence.** No separate licence is stated for the pretrained weights. The
  project is "Distributed under the Apache 2.0 License" (README) and publishes the weights itself.
  I treat them as Apache-2.0. Confirm.
- **D4: NVIDIA CUDA runtime in PyTorch's CUDA wheels.** It is free of charge but not open source
  (NVIDIA licence), installed only on the owner's PC for research runs, and never shipped. Confirm
  that it fits "free software only" (O5). The alternative is CPU-only PyTorch, which is too slow
  for the generative models.
- **Acceptance line of issue #2:** not met in part 1, by design (no held-out run, no finalists,
  no recommendation yet). The dev results above are for two readers only.

## Checks

| check | result |
|---|---|
| `research/eval`: `python -m pytest -q` (harness, incl. 2 new `--page-list` tests) | 198 passed |
| `research/readers`: `python -m pytest -q tests` (parsers, mappers, token-confidence decoding, page loop, subset rule, candidate list) | 16 passed |
| `ruff check --config research/eval/pyproject.toml research/readers research/bakeoff research/eval eval/*.py` | all passed |
| `mypy --config-file research/eval/pyproject.toml -p iris_eval` / `eval/*.py` | no issues (44 / 7 files) |
| `mypy --strict` on each reader, `_common/irisdoc.py`, `_common/vlm.py`, `bakeoff.py` (third-party imports unchecked) | no issues (10 files) |
| Tesseract reader, full dev split, then `score.py` (full and subset) | 522/522 pages, 0 failures |
| PP-OCRv6 small reader, full dev split (351 pages in a direct run stopped by the sandbox's 30-min background limit, 171 via the kit's resume), `score.py` full and subset | 522/522 pages, 0 failures; model SHA-256 matched the pins |
| `bakeoff.py --dry-run` (all 13 candidates) | plan printed, 3 environments, ~7.0 h estimate, D1 candidates skipped, nothing written |
| `bakeoff.py --only ppocrv6-small-rapidocr` end to end (uv venv, pinned install, fetch, self-test, resume, scoring, summary, zips) | exit 0; predictions zip holds no own-photo predictions (default) |
| PaddleOCR 3.8.0 without paddlepaddle: `PPStructureV3(engine="onnxruntime")` and `PaddleOCRVL("v1.8", engine="transformers")` | both built up to the model download, which was refused on all four PaddleX sources |
| Privacy: new and changed files scanned for sandbox paths and for every own-photo key | none found |

**Not checked:** any GPU run; docTR, PP-StructureV3, Granite-Docling, GLM-OCR, PaddleOCR-VL and
Florence-2 on a real model (their weights are unreachable here; only their output mappings are
unit-tested on synthetic output); PP-OCRv6 tiny and medium; the kit on Windows (uv Python install,
`--torch-backend auto`, Windows peak memory, `nvidia-smi` polling); ONNX conversions,
`onnxruntime-web` and `onnxruntime-node`; anything on held-out pages (never read).

## Files

- `research/readers/_common/irisdoc.py`, `vlm.py`: shared reader helpers (E20).
- `research/readers/<name>/reader.py` + `requirements.txt`: `rapidocr_ppocrv6`, `ppstructurev3`,
  `doctr`, `granite_docling`, `glm_ocr`, `paddleocr_vl` (+ `requirements-pipeline.txt`),
  `florence2`; tests in `research/readers/tests/`.
- `research/bakeoff/bakeoff.py`, `candidates.json`, `subset-dev-wo002.json`, `README.md`: the
  run kit (E21, E22).
- `research/eval/iris_eval/score.py`, `run_reader.py`: additive `--page-list`; test
  `research/eval/tests/test_page_list.py`; `eval/README.md` one paragraph.
- `docs/DECISIONS.md` (E20-E22, proposed), `docs/MODULES.md` (readers, runner, `--page-list`).
