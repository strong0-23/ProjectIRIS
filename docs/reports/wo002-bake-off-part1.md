# WO-002 model bake-off, part 1: licences, readers, sandbox runs, owner GPU kit

Part 1 of issue #2 (coding agent, 14 Dec 2026), with part 1b (15 Dec 2026, on the owner's PC).
Status: **parts 1 and 1b complete**. D1-D4 and D6 are settled (DECISIONS E23-E27), and every candidate
installs, loads and reads a page on the owner's PC. The full dev run is pending; the owner starts
it. Held-out runs, finalists, ONNX conversions and the E4 recommendation are part 2. One new
decision is open, D5 (the FATURA ground truth); it does not block the full run.

Part 1b is the next section. The rest is the part 1 report, corrected where part 1b changed a fact.

## Part 1b: no LGPL path, and a smoke test on the owner's PC (15 Dec 2026)

Run on the owner's Windows PC: an NVIDIA GPU with 16 GB of VRAM, an 8-core desktop CPU, 32 GB RAM.
The full run was not started, and no held-out page was read.

### What changed

- **D1.** `paddleocr`, `paddlex`, `--allow-lgpl-research-deps`, `needs_decision` and the
  `paddleocr-vl-1.8-pipeline` candidate are gone. `ppstructurev3` is rewritten: it runs Paddle's
  official ONNX files with ONNX Runtime, through the new `_common/paddle_onnx.py` (14 models pinned by
  commit and SHA-256). No package in the four installed environments declares a GPL or LGPL licence, and
  none lacks one. Some wheels contain LGPL libraries all the same, which is accepted for research runs (D6, E27).
- **It is not the PP-StructureV3 package.** The models, thresholds and table matching follow PaddleX
  3.8.0, but the reading order is our own. Read `ppstructurev3-*` results as evidence about the models.
  The differences are listed at the top of the reader.
- **D2.** Three candidates added: `ppocrv6-{tiny,small,medium}-paddle` (Paddle's own ONNX files).
- **Smoke mode.** `bakeoff.py --smoke` installs and fetches every candidate and reads one public dev
  page with it.

### Smoke test

One page, `fatura/Template2_Instance135`: a synthetic public invoice from the dev split, 595 x 841
pixels, about 480 characters, one ruled table. Each candidate read it twice. "First" includes warm-up;
"warm" is the second read. Loading the model is in neither.

| candidate | installs | model downloaded and hashed | GPU used | s/page, first | s/page, warm | peak VRAM MB (whole GPU / PyTorch) | peak RAM MB | tokens |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | yes | yes, 7 MB | no (CPU) | 0.27 | 0.17 | - | 222 | - |
| ppocrv6-small-rapidocr | yes | yes, 32 MB | no (CPU) | 0.58 | 0.40 | - | 289 | - |
| ppocrv6-medium-rapidocr | yes | yes, 139 MB | no (CPU) | 1.79 | 1.32 | - | 515 | - |
| ppocrv6-tiny-paddle | yes | yes, 13 MB | no (CPU) | 0.24 | 0.15 | - | 313 | - |
| ppocrv6-small-paddle | yes | yes, 38 MB | no (CPU) | 0.45 | 0.36 | - | 609 | - |
| ppocrv6-medium-paddle | yes | yes, 146 MB | no (CPU) | 1.42 | 1.33 | - | 935 | - |
| doctr | yes | yes, 217 MB | yes | 1.03 | 0.18 | 2,232 / 1,846 | 2,382 | - |
| ppstructurev3-ppocrv6-tiny | yes | yes, 791 MB | no (CPU) | 1.73 | 1.62 | - | 2,116 | - |
| ppstructurev3-ppocrv6-small | yes | yes, 816 MB | no (CPU) | 1.94 | 1.85 | - | 2,423 | - |
| ppstructurev3-ppocrv6-medium | yes | yes, 923 MB | no (CPU) | 2.91 | 2.83 | - | 2,770 | - |
| florence2-base | yes | yes, 469 MB | yes | 3.28 | 2.44 | 1,056 / 674 | 2,464 | 430 |
| florence2-large | yes | yes, 1,559 MB | yes | 4.98 | 4.12 | 2,470 / 1,913 | 3,562 | 430 |
| granite-docling-258m | yes | yes, 530 MB | yes | 12.20 | 12.05 | 1,292 / 867 | 2,059 | 407 |
| glm-ocr | yes | yes, 2,657 MB | yes | 5.98 | 5.27 | 2,623 / 2,387 | 3,051 | 268 |
| paddleocr-vl-1.8 | yes | yes, 1,931 MB | yes | 5.78 | 4.95 | 2,216 / 1,933 | 2,655 | 284 |

The ONNX candidates use the CPU by design (E23), so "no" is expected there. "Whole GPU" is the rise in
`nvidia-smi`'s figure during the run; "PyTorch" is PyTorch's own peak. This page is small: VRAM will be
higher on large pages, and one page says nothing about which candidate reads best. The readers' text
was checked by eye as well as by the script.

Three things to know when reading the full results:

- **GLM-OCR and PaddleOCR-VL return the table as plain lines** with their whole-page prompts, so they will
  get no table score. That measures the prompt, not the models. In part 2 they could read each table
  region that the PP-StructureV3 layout model finds, which needs no LGPL package.
- **Granite-Docling is sensitive to how the image is prepared.** With `torchvision` installed, transformers
  prepares images with it instead of Pillow; on this page that cost one misread word and one lost address
  line (checked by running both ways). The library's default is kept, not the setting that looked better on
  one page (E20).
- **Florence-2 makes up words on dense text.** On the drawn page used for the time estimates, its lines were
  in the right places, but it replaced words with other plausible ones: 15% CER for base, 34% for large. The
  nine other candidates that read that page stayed at 2% or below. Most of the wrong lines carry low
  confidence, but not all.

The table models were also tried on three drawn images (ruled table, table without lines, table turned
by 90 degrees), because the smoke page has only a ruled one. All three came out cell for cell.

### What the smoke test found

Each of these would have affected the full run. All but the last are fixed, with a test where one is
possible without the models.

| found | effect on the full run | fix |
|---|---|---|
| The transformers readers asked Hugging Face for the licence on every load, but the kit reads pages offline | all five generative candidates would have failed | licence and hashes recorded at download, checked offline against that record |
| The shared generation helper cut off Florence-2's whole answer as if it were the prompt | both Florence-2 candidates would have returned empty pages, scored as 100% wrong | the helper handles encoder-decoder models; the smoke test now fails a candidate that returns no text |
| GLM-OCR's processor needs `torchvision` | GLM-OCR would not load | `torchvision` 0.29.2 (BSD-3-Clause) pinned for the four transformers readers |
| RapidOCR 3.10.1 loads its models only on first use | `ppocrv6-tiny-rapidocr` and `-medium-rapidocr` failed at the hash check | the reader loads all three models first |
| Our Markdown parser deleted every `$` and the numbers of numbered lists | GLM-OCR and PaddleOCR-VL would have lost every currency sign, silently | only real formula marks are removed |
| A resumed run overwrote the recorded GPU peak with that of the last, possibly empty, run | VRAM figures lost after any interruption | the highest peak is kept |
| The Windows peak-memory call passed a cut-off handle | no RAM figure for any candidate | handle passed as 64-bit |
| FATURA's ground truth repeats the page text | invoice error rates are wrong for every reader | **not fixed: D5** |

### RapidOCR's PP-OCRv6 files against Paddle's (D2)

`research/bakeoff/compare_ppocrv6.py` feeds the same tensors to both sets, on the smoke page:

| size | detection, largest difference | recognition, largest difference | lines with the same text | character list |
|---|---|---|---|---|
| tiny | 0 | 0 | 31 of 31 | same (6,904) |
| small | 0 | 0.0000026 | 31 of 31 | same (18,708) |
| medium | 0 | 0.0000014 | 31 of 31 | same (18,708) |

**They are the same models in different files.** The two pipelines around them are not the same: they
differ in input size, box threshold and box growing. Run end to end, they agree on 29 of the 31 lines at
each size. The rest are spaces around ":" and two misreadings, both in Paddle's pipeline ("$S78.37" from
tiny, "SUB TOTAL" for "SUB_TOTAL" from medium). The full run measures that difference.

### Full run: command and estimate

```
py -3.14 research\bakeoff\bakeoff.py --private-dir <your photo folder>
```

Leave `--private-dir` out to run on the public pages only. Everything is already installed and
downloaded on this PC.

**Time: about 6 hours of reading; plan for 4 to 10 hours.** Scoring comes on top and was not timed.  
**Memory: up to about 5.5 GB of the 16 GB of VRAM, and 8 GB of RAM.** Disk: 12 GB, already in use.

The smoke page alone would give figures that are too low, because the average dev page has 3.5 times
its text and 6 times its pixels. So 11 of the 15 candidates also read a page drawn for this purpose: 10.8
megapixels and 2,973 characters, close to the dev set's phone photos (10.0 and 2,875 on average). For the
OCR readers the estimate lies between the two. For the generative models it is set above both, because
their time grows with the text they write; that margin is a judgement, not a measurement.

| candidate | pages | smoke page, s | drawn page, s | estimate, s/page | estimate, h | peak on the drawn page |
|---|---|---|---|---|---|---|
| ppocrv6-tiny / small / medium-rapidocr | 522 | 0.17 / 0.40 / 1.32 | - / - / 7.7 | 0.4 / 1 / 3.5 | 0.1 / 0.1 / 0.5 | 1.2 GB RAM (medium) |
| ppocrv6-tiny / small / medium-paddle | 522 | 0.15 / 0.36 / 1.33 | 1.4 / 2.8 / 9.7 | 0.6 / 1.2 / 4.5 | 0.1 / 0.2 / 0.7 | 5.0 GB RAM (medium) |
| doctr | 522 | 0.18 | 1.1 | 0.5 | 0.1 | 1.9 GB VRAM |
| ppstructurev3-ppocrv6-tiny / small / medium | 522 | 1.62 / 1.85 / 2.83 | - / - / 10.4 | 3 / 3.5 / 6.5 | 0.4 / 0.5 / 0.9 | 6.1 GB RAM (medium) |
| florence2-base / large | 120 | 2.4 / 4.1 | 4.9 / 8.6 | 5 / 9 | 0.2 / 0.3 | 0.7 / 1.9 GB VRAM |
| granite-docling-258m | 120 | 12.1 | 12.7 | 25 | 0.8 | 1.0 GB VRAM |
| glm-ocr | 120 | 5.3 | 10.5 | 15 | 0.5 | 3.3 GB VRAM |
| paddleocr-vl-1.8 | 120 | 5.0 | 9.0 | 15 | 0.5 | 2.0 GB VRAM |

- VRAM in the last column is PyTorch's own peak. The highest figure for the whole GPU was 5.3 GB (GLM-OCR),
  including about 1.1 GB used by the desktop.
- The largest dev page has 61.7 megapixels. The drawn page enlarged to that size was read by seven of the
  candidates, among them the heaviest ones: VRAM did not rise, and RAM peaked at 7.5 GB (PP-StructureV3
  medium).
- The least certain figures are the generative models'. Their time depends on how much they write, and a
  page on which one repeats itself until the 8,192-token limit would take two to four minutes.
- 522 and 120 pages include the owner's 12 private photos (10 in the subset). Without `--private-dir` it
  is 510 and 110.

### Decision needed

**D5: FATURA's ground truth counts most text twice.** In all 45 FATURA dev pages, the annotation's
`OTHER` region holds the text of the whole page, and the converter (WO-003) adds it to the separately
annotated regions. A perfect reading therefore still shows about 42% CER on the smoke page. Exactly
repeated lines make up 20% to 45% of the characters, depending on the page.

- It affects every invoice result, including part 1's (CER 49.0% and 45.8%) and, through them, "ALL".
- Proposed fix: take the text from `OTHER`, and add only the region lines it does not contain (the seller
  name, for example). Fields stay as they are.
- It changes ground truth in both splits, held-out included, so it is the orchestrator's decision. I
  changed nothing and looked at dev pages only.
- It does not block the full run: predictions do not depend on ground truth. After the fix, run
  `prepare` for FATURA and the same kit command again; it skips the pages already read and only scores.

### Decided: D6

**D6, settled: LGPL libraries inside permissively licensed wheels are accepted for research runs (owner,
15 Dec 2026, E27).** No installed package is LGPL itself, but three contain LGPL parts:

| wheel (its own licence) | LGPL part | in the environments of | used when reading? |
|---|---|---|---|
| shapely 2.2.0 (BSD-3-Clause) | GEOS, LGPL-2.1 | RapidOCR, docTR | **yes**: both packages need it for their text boxes |
| opencv-python(-headless) 5.1.0.95 (Apache-2.0) | FFmpeg, LGPL-2.1 | RapidOCR, Paddle ONNX, docTR | no: it is for video. Checked for `ppstructurev3`: never loaded |
| setuptools 84.2.1 (MIT) | autocommand, LGPL-3.0 | docTR, transformers | no: an install tool that PyTorch brings along |

- This was already so in part 1, whose licence notes missed it. NumPy and SciPy also contain GCC's runtime
  (GPL with the exception that allows this use), which is not the same problem.
- All 15 candidates stay in. The engine will need an OpenCV build without FFmpeg and no shapely; the two new
  Paddle readers already work without shapely.

### Checks (part 1b)

| check | result |
|---|---|
| `research/readers`: `python -m pytest -q tests`, Python 3.14 | 36 passed, 2 skipped (they need NumPy and OpenCV) |
| the same in Python 3.13 with NumPy, OpenCV and pyclipper | 38 passed |
| `research/eval`: `python -m pytest -q` | 194 passed, 3 skipped, **1 failed** (below) |
| `ruff check --config research/eval/pyproject.toml research/readers research/bakeoff research/eval eval/*.py` | all passed |
| `mypy --config-file research/eval/pyproject.toml -p iris_eval` / `eval/*.py` | no issues (44 / 7 files) |
| `mypy --strict` on each reader, the three `_common` modules, `bakeoff.py`, `compare_ppocrv6.py` (third-party imports unchecked), for Windows and Linux | no issues (13 files) |
| `bakeoff.py --dry-run` | 15 candidates, 510 public pages, about 5.6 h of reading; it created nothing |
| `bakeoff.py --smoke`, all 15 candidates, final code | all `ok`, exit 0 |
| licences of every package in the four environments: metadata, licence files, bundled libraries | no package declares GPL or LGPL, none is undeclared; three wheels contain LGPL parts (D6, E27) |

The failing test is `test_zip_reader.py::test_zip64_members_beyond_4gb_over_http_ranges`. It is not
related to this work, and `research/eval` is unchanged: the test checks a file's `st_blocks`, which Windows
does not have. Without that clause it passes. On Windows these tests also write about 33 GB of real
temporary files, because NTFS does not make them sparse by itself. Both need a small fix in the test.

**Not checked:** the full run; any candidate on a real page other than the smoke page (the larger pages were
drawn); whether `ppocrv6-*` and docTR load the FFmpeg file; scoring time; the kit with private photos;
held-out pages (never read).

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
| PP-StructureV3 layout and table models: PP-DocLayout_plus-L, SLANeXt_wired, RT-DETR-L wired/wireless table cell det (+ SLANet_plus, PP-LCNet classifiers, PP-DocBlockLayout) | Apache-2.0 (paddleocr, paddlex 3.8.0 on PyPI) | Apache-2.0 (cards: huggingface.co/PaddlePaddle/PP-DocLayout_plus-L, .../SLANeXt_wired, .../RT-DETR-L_wired_table_cell_det; the others are the same publisher and family, not opened one by one) | clear: only the models are used; paddleocr and paddlex are not installed (D1, E23). In part 1b the licence tag of all 14 ONNX repositories was read: Apache-2.0 |
| docTR 1.2.0 (fast_base, crnn_vgg16_bn, lw_detr_s, tablecenternet) | Apache-2.0 (repo `mindee/doctr` @ badecf1a, LICENSE; PyPI python-doctr 1.2.0) | no separate weights licence; published by the project, whose README says "Distributed under the Apache 2.0 License" (repo README) | clear (D3, E25) |
| Granite-Docling-258M | transformers Apache-2.0 | Apache-2.0 (card: huggingface.co/ibm-granite/granite-docling-258M) | clear |
| GLM-OCR (0.9B) | MIT (card: huggingface.co/zai-org/GLM-OCR; "model and code are MIT"; its SDK's layout model PP-DocLayoutV3 is Apache-2.0) | MIT (same card) | clear |
| PaddleOCR-VL **1.8** (latest; released 3 Dec 2026; PaddleX 3.8.0 already defaults to it) | Apache-2.0 (paddleocr) | Apache-2.0 (card: huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8; layout model card huggingface.co/PaddlePaddle/PP-DocLayoutV4: Apache-2.0) | model clear; pipeline variant dropped (D1, E23) |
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
  open source): allowed for research runs on that PC only (D4, E26).
- paddleocr 3.8.0 / paddlex 3.8.0 (installed here, 98 packages): four LGPL packages:
  `python-bidi` 0.6.12 (required even by plain `paddleocr`, via `paddlex[ocr-core]`), `crc32c`
  2.9.post0 (via Baidu's `bce-python-sdk`), `cssutils` 2.15.0 and `encutils` 1.0.0 (via
  `premailer`). E14 treated an LGPL package (inflate64) as not O4-clear. **D1: not installed (E23).**

## Candidates: status

| candidate | path | status | why |
|---|---|---|---|
| tesseract | baseline | **ran here**, full dev (522 pages) | WO-001 reader |
| ppocrv6-small-rapidocr | fast | **ran here**, full dev (522 pages) | weights in the PyPI wheel |
| ppocrv6-tiny-rapidocr, ppocrv6-medium-rapidocr | fast | owner kit | weights on ModelScope (refused here) |
| doctr | fast | owner kit | weights on doctr-static.mindee.com / GitHub releases (refused here) |
| ppocrv6-{tiny,small,medium}-paddle | fast | owner kit (added in part 1b, D2) | weights on Hugging Face (refused here) |
| ppstructurev3-ppocrv6-{tiny,small,medium} | fast (layout + tables) | owner kit, ONNX files run directly since part 1b | weights on Hugging Face / BOS / ModelScope / AI Studio (all refused) |
| granite-docling-258m | heavy | owner kit (subset) | Hugging Face only; GPU |
| glm-ocr | heavy | owner kit (subset) | Hugging Face only; GPU |
| paddleocr-vl-1.8 (model via transformers, whole page) | heavy | owner kit (subset) | Hugging Face only; GPU |
| paddleocr-vl-1.8-pipeline (official pipeline) | heavy | **dropped** (D1, E23) | LGPL dependencies |
| florence2-base, florence2-large | heavy | owner kit (subset) | Hugging Face only; GPU |
| dropped | - | none | all licences clear |

What was checked in the sandbox for the readers that could not run here: PaddleOCR 3.8.0 builds
`PPStructureV3(engine="onnxruntime")` and `PaddleOCRVL(pipeline_version="v1.8",
engine="transformers")` **without paddlepaddle installed**, up to the model download (which the
proxy refused on all four PaddleX sources). Every reader's output mapping is unit-tested on
synthetic model output. None of the owner-kit readers had been run on a real model in part 1; part 1b
did that, one page each, and fixed what broke.

## Dev results so far

**The invoice rows below are too high for both readers.** All 45 invoice pages are FATURA, whose
ground truth repeats most of each page's text (part 1b, D5). The "ALL" rows include them.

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
   and PATH are not touched. Why 3.13: the pinned packages were chosen and
   tested on it. The runner itself runs on 3.14 and needs only `research\eval\requirements.txt`.
2. Creates four environments (RapidOCR; Paddle's ONNX models; docTR; one shared by the four transformers
   readers) from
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
changes nothing. Estimates, now from the smoke test, are in the part 1b section.

**Not tested in part 1** (no Windows machine and no GPU there): everything specific to Windows or the
GPU. Part 1b tested it. If a candidate fails in the full run, only that candidate stops; send its
`fetch.log` or `reader.log` from `eval\.data\bakeoff\runs\<name>\` (no page text is printed; set
`IRIS_READER_TRACEBACK=1` for full tracebacks).

## Decisions

D1-D4 and D6 were settled on 15 Dec 2026:

| | question | answer | recorded in |
|---|---|---|---|
| D1 | LGPL dependencies of paddleocr/paddlex | not installed; Paddle's official ONNX files run directly; the PaddleOCR-VL pipeline is dropped | E23 |
| D2 | RapidOCR's ONNX files as PP-OCRv6 evidence | accepted as preliminary; Paddle's official files run beside them | E24 |
| D3 | docTR weights licence | accepted as Apache-2.0 | E25 |
| D4 | NVIDIA's CUDA runtime in PyTorch | allowed for research runs on the owner's PC only; never shipped | E26 |
| D6 | LGPL libraries inside permissively licensed wheels | accepted for research runs only; never shipped | E27 |

Open: **D5**, the FATURA ground truth (part 1b section).

- **Acceptance line of issue #2:** not met in part 1, by design (no held-out run, no finalists,
  no recommendation yet). The dev results above are for two readers only.

## Checks (part 1; part 1b's are in its section)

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

- `research/readers/_common/irisdoc.py`, `vlm.py`, `paddle_onnx.py` (part 1b): shared reader helpers
  (E20, E23).
- `research/readers/<name>/reader.py` + `requirements.txt`: `rapidocr_ppocrv6`, `ppstructurev3`,
  `ppocrv6_onnx` (part 1b), `doctr`, `granite_docling`, `glm_ocr`, `paddleocr_vl`, `florence2`; tests in `research/readers/tests/`.
- `research/bakeoff/bakeoff.py`, `candidates.json`, `subset-dev-wo002.json`, `README.md`: the
  run kit (E21, E22); `compare_ppocrv6.py` (part 1b, E24).
- `research/eval/iris_eval/score.py`, `run_reader.py`: additive `--page-list`; test
  `research/eval/tests/test_page_list.py`; `eval/README.md` one paragraph.
- `docs/DECISIONS.md` (E20-E22, proposed; E23-E26, part 1b), `docs/MODULES.md` (readers, runner, `--page-list`).
