# Modules

Planned architecture. Nothing here is built yet; the evaluation harness and the model bake-off come
first (docs/DECISIONS.md E2). Contracts are provisional until the bake-off (WO-002) confirms which models fill each stage.

## Pipeline

```
image or PDF page
  → prepare     crop, straighten, de-warp, fix lighting; quality report (blur, dark, glare, cut off)
  → detect      text line regions
  → recognise   text and per-character confidence for each line
  → layout      block types and reading order
  → structure   tables (rows, cells, spans) and key-value pairs
  → read-heavy  optional: a document model reads the page end to end
  → verify      compare readers, run format and arithmetic checks, set confidence and flags
  → export      JSON (the document model) and Markdown
```

`read-heavy` is optional per runtime and per device. When it runs, `verify` reconciles it with
the fast path; when they disagree, the disagreement is flagged, never resolved silently (E3).

## Layout of the code

```
packages/core/       document model, stage interfaces, pipeline, verify, export — pure TypeScript,
                     no DOM, no Node APIs, no model runtime; unit-tested with synthetic input
packages/runtime-web/   ONNX Runtime Web adapters (WebGPU, WASM), canvas image I/O
packages/runtime-node/  ONNX Runtime Node adapters, file I/O, local HTTP service
packages/models/     model manifests: source, licence, version, checksum, input/output spec
research/            Python: candidate runners, scoring, ONNX conversion, fine-tuning
eval/                manifests and download scripts for evaluation data — never the data itself
                     unless its licence allows redistribution, and never private documents
```

Rules:
- `core` imports no runtime, DOM, Node or model SDK code. Stages reach models through
  interfaces; adapters live in the runtime packages.
- A stage is replaceable without touching other stages.
- Model files are fetched from their published source and pinned by checksum; they are not
  committed.

## Document model (provisional)

```
Document  { pages: Page[], issues: Issue[], source: { runtime, models[], timings } }
Page      { width, height, quality: QualityReport, blocks: Block[] }
Block     { type: heading | paragraph | list | table | keyValue | figure | other,
            box, order, confidence, flags: Flag[], lines?: Line[], table?: Table, pairs?: Pair[] }
Line      { text, box, confidence, flags: Flag[], words: Word[] }
Word      { text, box, confidence }
Table     { rows, cols, cells: { row, col, rowSpan, colSpan, text, box, confidence, flags }[] }
Flag      { reason: low-confidence | readers-disagree | check-failed | cut-off | … , detail }
```

Coordinates are in page pixels of the prepared image, with the transform back to the original
image recorded so callers can draw on the photo the user took.

### Fields the evaluation harness reads (WO-001, provisional)

The harness (`research/eval/iris_eval/docmodel.py`) scores any reader that writes this model, one
`Document` per page image. It relies on these details, which the model above leaves open:

```
box       [x0, y0, x1, y1] in page pixels
Pair      { key, value, field?, box?, confidence, flags }   key/value: string or { text, box }
          field: optional canonical name (e.g. "total") when the reader knows it
Word      { text, box, confidence, flags? }                 flags optional; line/block flags apply to its words
Cell      { row, col, rowSpan, colSpan, text, box?, confidence?, flags? }
confidence  0..1; missing confidence is treated as confident (cannot hide an error)
source    { runtime, models: [{ name, version, sizeBytes, licence }],
            timings: { totalSeconds, <stage>Seconds... }, peakMemoryBytes, confidenceThreshold? }
```

Text is taken from block `lines` in block `order`; a table block without lines contributes its
cells row by row, and a key-value block without lines contributes `key value` per pair, so a block
must not repeat text another block already holds.

## Evaluation harness (research/eval)

Research-only Python package `iris_eval`; never imported by the engine.

```
eval/manifests/*.json --fetch_pack.py (pack planner + split rule; locks in eval/locks/)--> eval/.data/raw/<dataset>/
                                                                    (only the split's files + pack.json)
     (download.py: whole files, WO-001)
     --prepare (converter + split rule, checked against eval/splits/)--> eval/.data/gt/, index/
     --export_dev.py (dev only)--> eval/.data/exports/iris-dev-<date>.zip --import--> another data dir
     --run_reader (reader -> Document JSON per page)--> <run>/predictions/<dataset>/<key>.json
     --score--> <run>/results.json (iris-results/2) + summary.md
```

| Module | Job | Contract |
|---|---|---|
| `normalize`, `mathtext` | text normalisation `iris-norm/2` (E28); `mathtext` writes LaTeX as the characters it prints | pure functions |
| `gt` | page ground truth `iris-gt/1` (eval/README.md) | `parse_gt(dict) -> PageGT` |
| `docmodel` | read a reader's `Document` | `parse_document(dict) -> PredPage` |
| `textmetrics`, `teds`, `kv`, `silent`, `repetition`, `fields` | metrics (E7): text, tables, key-values, silent and extra output, repeated text, ground-truth values found in the text | pure functions on `PageGT` / `PredPage` parts |
| `splits`, `index`, `manifests` | split rules `iris-split/1` and `iris-split/1-grouped`, frozen splits, page index (paths may be relative to the data dir), manifests (incl. `pack`) | `compute_splits(manifest, pages, groups)`, `prepare(dataset)`, `load_index(dataset)` |
| `pack/*` | data packs, **standard library only**: safe paths, HTTP + range-read `RemoteFile` (exact `206`/`Content-Range` required), locks, sources, per-dataset planners, the fetch run | `fetch_dataset(manifest, ...) -> Result`; planner `(Context) -> [Page]` (names seen without one wrapping folder; `ctx.member_ref` maps back) |
| `pack/zipread` | archive reader (WO-004, E13): EOCD/ZIP64, offsets over 4 GB with or without ZIP64, local header check, stored/deflate/Deflate64/bzip2/LZMA/xz/zstd, ZipCrypto/WinZip AES, CRC and size checks | `ZipArchive(fp, size?, prefetch?)`: `infolist()`, `getinfo(name)`, `locate(entry)`, `extract_to(entry, dst, pwd?)`, `describe()` |
| `pack/inflate64`, `pack/aes` | pure-Python Deflate64 inflater and WinZip AES decryptor (E14) | `inflate(data, deflate64=True, limit=None)`; `WinZipAesDecryptor` |
| `pack/diagnose` | `fetch_pack.py --diagnose`: host range answer, directory facts, layout, planner result; no content, writes nothing | `diagnose(manifest, data_root=, lock_dir=, ...) -> problems` |
| `private` | private slot (O7), folder from `--private-dir` else `OCR_PRIVATE_DATA`: `<category>/<photo>` and photos directly in the folder (`--private-category` / `iris-private.json` / `receipts`), rule `iris-private/1`, frozen `.iris-split.json`, seen list, `mark-seen`, clean copies, GPS count | `private_root(private_dir?) -> Path | None`, `require_private_root(private_dir?) -> Path`, `load_private(split, root?, seen?, category?) -> [IndexEntry]` (`image` = clean copy), `sync_assignments(root, seen, category=)`, `mark_seen(root, seen_file?, category?)`, `status(...)`, `splitlah_to_gt(ref)` |
| `imageclean` | rule `iris-clean/1`: orientation applied, all metadata removed; originals untouched (E15) | `clean_copy(src, dest_dir, key) -> Path`, `has_gps(path)` |
| `splitlah` | SplitLah references `splitlah-independent-reference-draft-1`: port of SplitLah's validator, conversion of known fields (E16) | `validate_reference(ref) -> [(path, code)]`, `reference_to_gt(ref) -> dict` |
| `export` | dev-split export and import | `plan_export(datasets, ...) -> Plan`, `write_export(plan, out)`, `import_export(zip, data_root)` |
| `datasets/*` | native GT -> `iris-gt/1`, one converter per dataset; packed datasets list pages from `pack.json` (`_pack.PackConverter`) | `list_pages(raw)`, `convert(raw, id)`, optional `page_groups(raw)` |
| `readers/*` | candidate readers | `describe() -> dict`, `read(image) -> Document` |
| `preflight` | start-up check of the `eval/*.py` wrappers (E19), **standard library only**: are the packages installed for the running Python | `require(script_file, *modules)` (prints the Python in use and its pip install line, exits 4), `missing(modules)`, `install_command(...)`, `message(...)` |
| `score`, `run_reader`, `prepare`, `private` | command-line entry points, run through the `eval/*.py` wrappers (own module path, no `PYTHONPATH`) | see eval/README.md; `collect_entries(datasets, private, split, private_category?, private_dir?)` |

Results never contain document text, only IDs and numbers. Held-out pages need an explicit
`--heldout-scoring-run` flag. Pages of evaluation-only datasets are aggregated under
`<category> [evaluation-only]` (DECISIONS E11).

Data owned per location (WO-003): `eval/manifests`, `eval/splits`, `eval/locks` (committed, IDs and
hashes only); `eval/.data/raw/<dataset>/pack.json`, fetched files, `gt/`, `index/`, `exports/`
(owner's PC, git-ignored); `OCR_PRIVATE_DATA/.iris-split.json` (private folder only).
Contract change: the private slot layout moved from `dev|heldout/<category>/` to `<category>/`
with a rule-based frozen split (O7); `load_private(split)` keeps its signature.

Contract changes in WO-004: `Context.zip()` returns a `zipread.ZipArchive` (was `zipfile.ZipFile`);
`Context.names()`/`infolist()` omit a single wrapping folder and `member_ref()` maps names back
(stored paths and lock keys unchanged); `load_private(..., category=None)` returns the clean copy
as `image` and also reads photos directly in the folder; private `.gt.json` accepts SplitLah's real
reference format instead of `splitlah-ref/1`. New private files: `.iris-clean/`, `.iris-seen.txt`,
`iris-private.json` (all inside `OCR_PRIVATE_DATA`).

Contract changes in WO-005 (all additive): the TabRecSet planner reads the real layout (E17:
`TSR_TCR_annotation/english/<name>.json` + `image/english_all-line/<name>.jpg`) and no longer the
WO-004 guesses; `private_root(private_dir=None)` takes the `--private-dir` folder (must exist) and
`require_private_root()` makes a missing folder an error; `collect_entries(..., private_dir=None)`
and `plan_export(..., private_dir=None)` pass the folder to `load_private(root=)`; new wrappers
`eval/private.py`, `eval/prepare.py`, `eval/run_reader.py`, `eval/score.py` (E18).

Contract changes in WO-006 (additive): new module `iris_eval.preflight`; the wrappers
`eval/prepare.py`, `private.py`, `run_reader.py`, `score.py` and `export_dev.py` check their
packages at start-up and exit with 4 and a message when one is missing (E19); no `eval/*.py` script
has a `#!` line.

## Bake-off readers and runner (research/readers, research/bakeoff; WO-002)

Research-only; never imported by the engine. Each candidate model has a stand-alone reader that
runs in its own virtual environment, so their dependencies (PyTorch, ONNX Runtime, transformers)
never meet the harness or each other.

| Module | Job | Contract |
|---|---|---|
| `readers/_common/irisdoc` | **standard library only**: document building, page loop (resume, timing without model load, process peak memory, failures by page ID and exception type only), HTML/Markdown table and text parsing, DocTags and Florence-2 region parsing, per-character confidence from token probabilities | `run_pages(info, load, read, args, extra?) -> 0 or 3`; `read(image) -> (width, height, blocks)`; `markup_blocks(s, char_conf?)`, `doctags_blocks(s, w, h, char_conf?)`, `html_tables(html)`, `florence_regions(s)` |
| `readers/_common/vlm` | transformers generation with greedy decoding and the chosen token's probability per step; incremental detokenisation; Hugging Face download at a pinned revision after an O4 licence-tag check; sizes and SHA-256 recorded in `iris-fetch.json` and checked on every offline load | `fetch(repo, revision, models_dir) -> (path, models)`, `generate(model, inputs, tokenizer, max_new_tokens, stop?, **options) -> (text, char_conf, n_tokens)`, `ask(model, processor, img, prompt, device, dtype, max_new_tokens, **options)` (one image, one prompt) |
| `readers/_common/regions` | the region pipeline shared by `paddleocr_vl` and `glm_ocr` (E30, E32): layout model, clean-up of its regions, the VLM per region, PP-OCRv6 small as the safety net for text outside the regions | `RegionReader(models_dir, prompts)` with `load(device) -> models`, `read(img, ask) -> blocks`, `ask(image, prompt) -> (text, char_conf)`, `counts` (lines found, outside, flagged); the review flag `outside-regions` |
| `readers/_common/paddle_onnx` | Paddle's official ONNX models on ONNX Runtime (CPU) without paddleocr or paddlex (E23): download at a pinned commit after the licence-tag check, SHA-256 verified on every load; text detection and recognition, classifiers, layout and cell detection, table structure | `fetch(names, models_dir) -> (paths, models)`, `read_lines(img, det, ori, rec) -> [Line]`, `TextDetector`, `TextRecognizer`, `Classifier`, `BoxDetector`, `TableStructure`, `iris_line(line, w, h)` |
| `readers/<name>/reader.py` | one candidate: `rapidocr_ppocrv6` (PP-OCRv6, RapidOCR's ONNX files), `ppocrv6_onnx` (PP-OCRv6, Paddle's own ONNX files), `ppstructurev3` (PP-OCRv6 + PP-StructureV3's layout and table models, own assembly and reading order), `doctr`, `granite_docling`, `glm_ocr` (`--variant whole`, the default, or `regions`), `paddleocr_vl` (region by region, E30, E32), `florence2`; pinned `requirements.txt` beside it | CLI: `--pages <jsonl> --out <dir> --device cpu|cuda --models-dir <dir> [--variant] [--fetch-only] [--limit]`; writes `<out>/<dataset>/<key>.json`, `reader.json`, `failures.jsonl` |
| `bakeoff/bakeoff.py` | the run kit: uv-managed Python 3.13 environments, weights fetch, reading (model hubs offline), scoring on the candidate's pages and the subset, one-screen summary, results and predictions zips; `--smoke` installs everything and reads one public dev page per candidate into `<work>/smoke` | `py -3.14 research\bakeoff\bakeoff.py [--dry-run] [--smoke] [--only] [--full|--subset]` (research/bakeoff/README.md) |
| `bakeoff/heldout.py` | the finalists' held-out reporting run (E31): refuses without its flag, keeps page records and text in `<work>/heldout`, writes a zip with totals only | `py -3.14 research\bakeoff\heldout.py --heldout-scoring-run --only <finalists> [--private-dir] [--dry-run]` |
| `bakeoff/compare_ppocrv6.py` | feeds the same tensors to RapidOCR's and Paddle's PP-OCRv6 ONNX files and compares raw outputs and character lists (E24) | `<reader python> research/bakeoff/compare_ppocrv6.py --image <dev page> [--work] [--variant]` |
| `bakeoff/candidates.json` | candidate list: reader, variant, requirements, device, pages (`full`/`subset`), `models` (shared weights folder), estimates | schema `iris-bakeoff-candidates/1` |
| `bakeoff/subset-dev-wo002.json` | the public page IDs of the fixed dev subset (rule `iris-wo002-subset/1`) | schema `iris-page-subset/1` |

Every reader document carries `source.confidenceThreshold` (the reader's declared threshold),
`source.models[]` with sizes and SHA-256, `source.peakMemoryBytes` (process high-water mark) and,
for GPU readers, `source.peakGpuMemoryBytes`; the harness ignores fields it does not read.

Contract change in WO-002 (additive): `eval/score.py` and `eval/run_reader.py` take
`--page-list <jsonl>` (lines with `dataset` and `key`) and then score or read only those pages;
`results.json` records `run.page_list` (file name and page count). New functions
`iris_eval.score.load_page_list(path)` and `filter_entries(entries, page_list)`.
