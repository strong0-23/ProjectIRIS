# Decisions

Significant choices and why. Newest at the bottom of each section. A decision changes only by a new
entry that says what it replaces.

## Owner decisions at kickoff (17 Nov 2026)

### O1: Scope: an OCR engine for any document, receipts included
**Rule.** The engine reads printed documents of any kind and returns their structure, not only
their text: receipts, invoices, forms, letters, reports, tables, book and screen pages, as scans
or as phone photos, including crumpled, torn, faded and low-light ones.
**Not yet.** Handwriting and languages other than English. Both are planned future options, so
nothing may assume English-only or print-only where a plug-in could add them later.
**Why.** SplitLah showed that a receipt-only parser tuned on a few receipts does not generalise.
A general engine, measured on unseen documents, is the better foundation; SplitLah can use it
later.

### O2: Runs in the browser and on a machine the owner controls
**Rule.** One engine, two runtimes:
- **Browser** (phone or desktop): fully on the device, no upload. WebGPU when available, WASM
  otherwise.
- **Server**: a local service on a machine the owner controls (his PC or any self-hosted box).
Recognition never calls a cloud OCR or AI API.
**Why.** Owner decision: both runtimes, open source, nothing leaves the user's control.

### O3: Output is structure
**Rule.** The engine returns a document model (pages → blocks such as heading, paragraph, list,
table, key-value, figure → lines → words) with positions, confidence and review flags, and
exports it to JSON and Markdown. Plain text is one export of that model, not the product.

### O4: Public repository, Apache 2.0
**Rule.** The code is public under Apache 2.0. Every model, dataset and dependency we ship or
download must carry a licence that allows commercial use and redistribution without revenue
caps, field-of-use limits or non-commercial clauses (Apache 2.0, MIT, BSD, CC BY, CDLA-Permissive
and the like). OpenRAIL-style weights with revenue triggers (e.g. Surya, Chandra) and
non-commercial datasets are excluded from what we ship. A non-commercial dataset may be used for
evaluation only if its licence allows that, and is never redistributed.
**Why.** Public and moddable, and safe to build a product on later.

### O5: Free only
**Rule.** No paid services: no paid GPU, hosting or API. Evaluation and any training run on free
compute: Claude's sandbox (CPU), the owner's PC (an NVIDIA GPU with 16 GB of VRAM), or free tiers
whose terms allow it. Models that need more than 16 GB of VRAM to be usable are out of scope for
now. The agents' shell on the owner's PC runs in a small Linux machine without the GPU, so GPU runs
are started on Windows by the owner, or by Claude Code running there.
**Why.** Owner decision. It also keeps the engine usable by anyone who forks it.

## Engineering decisions at kickoff (orchestrator, 17 Nov 2026)

### E1: Our engine, open parts
**Rule.** We write the engine: its stages, interfaces, verification and document model. Each
stage is a plug-in behind a small interface, and the first plug-ins wrap existing open models.
A stage can be replaced by a different model, a fine-tuned one, or our own code without
touching the other stages.
**Why.** Building every model from scratch would need training data and compute we do not have
(O5) and would trail open models for a long time. Owning the engine and its interfaces is what
makes it moddable.

### E2: Measure first, on unseen documents
**Rule.** Before engine code, we build an evaluation set and a scoring harness. The set has a
development split (may be read and diagnosed) and a held-out split (never read by any agent, used
only to report results). Every model choice and every change to how documents are read is judged
on the held-out split before it is adopted. Rules or settings shaped around single documents are
not accepted.
**Why.** SplitLah's development receipts showed 40–60% while unseen receipts showed 0%.

### E3: Never silent
**Rule.** When the engine is unsure of a word, a number, a cell or a block, it says so (low
confidence plus a review flag with a reason) rather than presenting a guess as fact. Silent
errors (wrong output with no flag) are scored separately and weigh more than visible errors.
**Why.** Users act on what the engine returns. A visible doubt costs a glance; a silent error
costs trust.

### E4: Stack, confirmed after the bake-off (E33)
**Rule.**
- **Engine:** TypeScript, one codebase for both runtimes. Models run through ONNX Runtime
  (`onnxruntime-web` in the browser with WebGPU/WASM, `onnxruntime-node` on the server).
- **Research:** Python, in `research/` only: running candidate models in their native form for
  the bake-off, scoring, converting models to ONNX, and any fine-tuning.
**Why.** One language for the engine that ships in both runtimes; Python where the model
ecosystem is. Confirmed or revised after WO-002, depending on which candidates convert to ONNX.
**Confirmed** (owner, 22 Dec 2026): every model chosen in E33 has official ONNX files from its makers.

### E5: Orchestrator, Git agent, coding agent
**Rule.** Work runs through the roles in `docs/WORKFLOW.md`. The orchestrator (the owner with
Claude in his planning chat) decides each task and reviews every result. The Git agent carries out
all git and GitHub operations on instruction. The coding agent builds one task at a time and hands
back for review; it does not commit or touch GitHub. GitHub issues are the task list. The owner
approves each milestone and every gated task, and receives a short review of every finished task.
A test agent and a design agent are planned.
**Why.** Owner decision (19 Nov 2026): agents are simple executors; "we tell and it executes", and
the owner and Claude review the work.

## WO-001 decisions (coding agent, 19 Nov 2026; for orchestrator review)

### E6: Evaluation set: manifests, licence gate and splits
**Rule.**
- Every dataset has a manifest in `eval/manifests/` with its licence (name, URL, date read) and a
  `use` of `allowed`, `evaluation-only-needs-decision` (non-commercial or no-redistribution: never
  shipped; scored only after an owner decision) or `excluded` (licence missing or unclear).
  `eval/download.py` enforces it. Data lives in `eval/.data/` (git-ignored); only manifests,
  scripts and frozen split ID lists are committed.
- Split rule `iris-split/1`: per (dataset, category), rank page IDs by
  `sha256("iris-wo001:<dataset>:<id>")`, keep the first `sample_per_category` (100 for PubTabNet,
  75 elsewhere), first 60% dev, rest held-out. Frozen lists in `eval/splits/` are re-checked on
  every `prepare`; changing one is an orchestrator decision.
- A page whose content an agent has seen before its split was fixed is excluded from both splits
  and listed in the manifest (17 PubTabNet tables in WO-001).
- Datasets with several captures of one document (e.g. SmartDoc) are split by source document.
- Datasets with no stated licence (SROIE, VRDU, cTDaR, UVDoc) are dropped: `use` is `excluded`,
  reason "no licence stated (O4)" (orchestrator decision, WO-001 review, 19 Nov 2026).
- The PubTabNet final-eval repository is covered by the PubTabNet licence because it is
  PubTabNet's own test set; only page IDs are committed (same decision).
**Why.** E2: reproducible, content-blind splits; O4: licences checked before any download.

### E7: Metric definitions
**Rule.**
- Normalisation `iris-norm/1` (now `iris-norm/2`, E28): NFKC, typographic quotes/dashes/minus to
  ASCII, drop zero-width and control characters, collapse whitespace. Case and punctuation are kept.
- CER/WER are order-independent at line level (predicted lines re-sorted by where they best match
  the ground truth, or the reader's own order when that costs less); micro-averaged per category.
  Reading order is scored separately (CER in the reader's order and a pairwise order score).
- Tables: TEDS and TEDS-struct (PubTabNet costs, no thead/tbody nodes, normalised text); missing or
  extra tables score 0.
- Silent errors: a wrong word, number, cell or key-value that is neither flagged nor below the
  confidence threshold (default 0.5, or the reader's declared `confidenceThreshold`). Reported
  separately from visible errors, with missed words (omissions), flag recall and false flags.
- No combined error score (orchestrator decision, WO-001 review, 19 Nov 2026). Every acceptance
  line names silent errors and visible errors separately, and silent errors are always reported
  first. This is how E3's "silent errors weigh more" is applied.
- Cost: seconds per page (mean, p50, p95), peak memory of the reader process, model download size.
**Why.** Separates reading from ordering and visible from silent errors, as E2 and E3 require.

**Amendment (orchestrator's task for WO-002 part 2, 18 Dec 2026; results schema `iris-results/2`).**
- *Matched words only.* Predicted words are aligned to the ground-truth words. A word that stands in the
  place of a ground-truth word and differs is **wrong**, and **silent** when neither flagged nor below the
  threshold. Silent rate = silent words / ground-truth words. Each ground-truth word is counted at most
  once, so no silent rate can exceed 100%. Numbers are the ground-truth words with a digit; a cell is
  matched by its row and column in the paired table.
- *Extra words.* A predicted word that stands for no ground-truth word (invented or repeated text) is
  **extra**. Extra rate = extra words / predicted words. Extra numbers and extra cells are the same.
- *Repetition.* A page is flagged when the reader wrote the same words back to back (a unit of up to 100
  words, digits treated as equal) for at least 30 words more than the ground truth itself repeats. The two
  limits are fixed in advance, not tuned.
- *Fields found in text.* For pages with key-value ground truth: the share of ground-truth values that
  appear in the reader's text, whether or not the reader says which field they are. Amounts are compared
  as numbers (`1,290.00` = `1290.00`), other values by their letters and digits, as whole words. Each place
  in the text counts for one value; values with fewer than two letters or digits are left out. Reported
  for all values and for amounts alone.
- Extra words, repetition and fields found are reported beside the silent and visible errors, never
  mixed into them. Silent errors are still reported first.
**Why.** Looping readers showed 148% silent errors, which says nothing. A reader without field
extraction could not be judged on receipts, invoices and forms at all.

## Owner decisions on evaluation data (23 Nov 2026)

### O4 amendment: evaluation-only datasets
**Rule.** FUNSD, OmniDocBench and BLN600 are approved for evaluation only: never trained on, never
redistributed, nothing from them committed except IDs and numbers, results reported separately
from O4-clear data, and dropped if IRIS becomes commercial. Their manifests carry
`use: evaluation-only`; the tools need `--accept-eval-only`. Datasets with a non-commercial
licence and no such decision stay `evaluation-only-needs-decision` and are not fetched.
**Why.** They are the only sources found for forms, slide-like screenshots and book pages with
full text ground truth (WO-001, decision 2).

### O6: Data access
**Rule.** Evaluation data is downloaded on the owner's PC. The development split is copied to the
sandbox for agent work; held-out pages stay on the PC and are scored there by the runner, never
opened by an agent.
**Why.** The sandbox cannot reach Hugging Face, Zenodo, figshare or IBM COS; the owner's PC can.

### O7: Owner photos
**Rule.** The owner's own photos live in one private folder on his PC that he keeps adding to
(`OCR_PRIVATE_DATA`). Photos already seen by agents during SplitLah are development only. Every
new photo is assigned to development or held-out by a fixed rule the first time the harness sees
it, and the assignment is frozen in a private file inside that folder (never in the repo).
Nothing from these photos is ever committed.
**Why.** A growing, guaranteed-unseen held-out set of real hard-condition photos, without the
owner choosing which photo lands where.

## WO-003 decisions (coding agent, 23 Nov 2026; for orchestrator review)

### E8: Data packs: sample-only download with locks
**Rule.**
- `eval/fetch_pack.py` (standard library only) downloads only the files of the pages the split
  rule selects. It lists pages from archive directories or index files (never page content),
  reads archive members with HTTP range requests where the host allows it, and fetches whole
  files only where there is no other way (parquet shards; archives under 20 MB; a fallback for
  hosts that ignore range requests, capped per source and by `--max-whole-gb`, default 2).
- Each dataset's manifest has a `pack` (planner, sources, estimate) or a `pack_reason`.
- Archive passwords that publishers use to gate a dataset behind its licence page (BLN600) are
  never stored in the repository: the person running the fetch supplies them at run time
  (orchestrator, WO-003 review); without one the dataset is skipped with a pointer to the page.
- The first run writes `eval/locks/<dataset>.lock.json` (size and sha256 of every file written,
  size/ETag or figshare id of every remote source) and the frozen split; later runs verify both.
  New files after a completed run need `--update-lock`; a changed remote source is refused.
- Converters of packed datasets read the page list from `raw/<dataset>/pack.json`, so `prepare`
  recomputes exactly the split the fetch used.
- `eval/export_dev.py` writes the dev split as one zip (data-directory layout, relative paths);
  it stops if any page is outside the frozen dev list. Held-out pages are never exported.
**Why.** O6 and the owner's request for one command under 10 GB: about 1.3 GB instead of more than
100 GB of whole archives.

### E9: Grouped split `iris-split/1-grouped`
**Rule.** Datasets with several pages per source are split by group, so no group has pages in
both dev and held-out: FATURA by template (held-out measures unseen layouts), SmartDoc 2015 by
source document (E6). Groups are ranked by `sha256("<seed>:<dataset>:group:<group>")`; the first
60% are dev groups; pages are then drawn by page hash from each side (45 dev / 30 held-out).
SmartDoc's documents are recognised by identical ground-truth files (CRC-32 and size from the zip
directory, no file opened); the fetch stops unless that gives the 35 documents of the test set.
`iris-split/1` and the frozen PubTabNet split are unchanged.
**Why.** E2: held-out must be unseen; captures of one document, or renders of one template, in
both splits would leak.

### E10: Private split rule `iris-private/1`
**Rule.** Applies O7. A photo on the seen list is dev; any other photo is dev when
`int(sha256("iris-private/1:<sha256 of the photo bytes>")[:8], 16) < 0.6 * 2^32`, else held-out.
Assignments are frozen in `OCR_PRIVATE_DATA/.iris-split.json`, matched by path and by content
hash (a renamed photo keeps its split). The only change ever made to a frozen assignment is
held-out -> dev when a held-out photo later appears on the seen list. The private folder layout
becomes `<category>/<photo>` (the WO-001 `dev/` and `heldout/` folders are refused with a
message). SplitLah owner references are converted to key-value ground truth (eval/README.md).
**Why.** Order-independent, cannot be steered by looking at a photo, and never reshuffles photos
already assigned.

### E11: Evaluation-only results are reported apart
**Rule.** `score` aggregates pages of `evaluation-only` datasets under their own category labels
(`<category> [evaluation-only]`, `ALL [evaluation-only]`), never mixed with O4-clear data.
**Why.** O4 amendment.

### E12: pyarrow for CORD v2 (research only)
**Rule.** The CORD v2 converter reads its parquet shards with pyarrow 26.0.1 (Apache-2.0, a
55 MB wheel), imported only by that converter; the engine never uses it and `fetch_pack.py` does
not need it. Proposed as gated (WORKFLOW: material dependency); see the settlement below.
**Why.** CORD v2 is published only as parquet; reading parquet with the standard library is not
practical. The alternative is dropping CORD (the only O4-clear receipts set).
**Settled** (orchestrator, WO-003 review, 23 Nov 2026): pyarrow 26.0.1 approved. It is
research-only, imported only by the CORD converter, Apache-2.0, and not a runtime, framework or
model under the WORKFLOW gate. E8-E11 and the private slot layout change accepted.

## WO-004 decisions (coding agent, 3 Dec 2026; E13-E16 accepted by the orchestrator (3 Dec 2026))

### E13: The data packs read archives with their own reader
**Rule.** `fetch_pack` reads zip archives with `iris_eval/pack/zipread.py` (standard library only)
instead of `zipfile`:
- ZIP64 end-of-central-directory record (found where the locator says, or just before it) and
  ZIP64 extra fields for sizes and local-header offsets above 4 GB, read as the specification
  orders them;
- archives over 4 GB without ZIP64 (offsets stored modulo 2^32): each member's real offset is the
  candidate `stored + k * 2^32` whose local header carries the member's name, directory order first;
- before any member data is read, its local file header is read with its own name and extra
  lengths, and its name must equal the directory's; an offset that fails is never read as data;
- names decoded exactly as `zipfile` does on Python 3.12+ (so existing locks still match);
- every range answer must be `206` with a `Content-Range` naming exactly the bytes asked for and
  the same total; anything else stops the read without using the body (a host that ignores ranges
  falls back to a whole download only within the caps of E8);
- when every member sits under one top-level folder, planners see names without it; stored paths
  and lock keys keep the full member name (no change for datasets already fetched).
`--diagnose <dataset>` prints directory facts and the folder layout, never content, and writes
nothing.
**Why.** The owner's first run (WO-004): SmartDoc's 26.6 GB archive failed with "Truncated file
header", which `zipfile` produces when such offsets are shifted past the end of the file; TabRecSet
wraps everything in one folder. One `--diagnose` run should be enough to fix the next layout problem.

### E14: Deflate64 and WinZip AES decoded by small in-repo decoders, not a library
**Rule.** `pack/inflate64.py` (Deflate and Deflate64, zip method 9) and `pack/aes.py` (AES forward
cipher, WinZip AE-1/AE-2: PBKDF2-HMAC-SHA1, CTR, HMAC-SHA1 check) are pure Python, Apache-2.0,
standard library only. zstd (method 93) uses the standard library on Python 3.14; on 3.11-3.13 the
run says to use 3.14. PPMd and other methods stop with their number and name.
**Why.** BLN600's failing member uses a method `zipfile` cannot read; the archive is
password-protected, so WinZip AES (method 99) is as likely as Deflate64 (method 9); `--diagnose`
names the method on the owner's next run. The task asked for the smallest O4-clear library, but E8
requires `fetch_pack` to run on the standard library only, and the candidates are:

| package (PyPI, checked 3 Dec 2026) | licence | for | why not |
|---|---|---|---|
| inflate64 1.0.4 | LGPL-2.1-or-later | Deflate64 | not O4-clear |
| zipfile-deflate64 0.2.0 | Apache-2.0 | Deflate64 | C extension, last release Jan 2022, wheels only up to CPython 3.10: needs a compiler on Python 3.14 |
| stream-inflate 0.0.43 | MIT | Deflate64 | O4-clear, wheels to 3.14; adds a compiled dependency to a stdlib-only tool |
| pyzipper 0.4.0 + pycryptodomex 3.24.2 | MIT; BSD / public domain | WinZip AES | ~5 MB compiled dependency |
| cryptography 51.0.0 | Apache-2.0 OR BSD-3-Clause | AES only (WinZip framing still ours) | ~5.7 MB, cffi |

The in-repo decoders add no dependency and no licence. They are checked against the FIPS-197
vectors, against zlib (Deflate), and in the sandbox only against inflate64 (Deflate64, including
length code 285 and distance codes 30/31) and pyzipper (AES archives; one pyzipper-made synthetic
archive is a test fixture). Both are slow next to C (Deflate64 about 6-10 MB/s, AES about 1 MB/s),
which is enough for 75 page images. The O4-clear library alternatives would be stream-inflate
(MIT) and pyzipper (MIT), as optional imports.
**Settled:** accepted by the orchestrator (3 Dec 2026), WO-004 review: in-repo decoders; they
only unpack public dataset archives and are tested against reference implementations. E13, E15 and E16 accepted by the orchestrator (3 Dec 2026).
SplitLah `development_validation_extension` totals are deliberately not converted for now.

### E15: Private photos: flat folders, clean copies, mark-seen
**Rule.** (Applies O7.)
- Photos may sit directly in `OCR_PRIVATE_DATA`; their category comes from `--private-category`,
  else `iris-private.json` (`{"category": ...}`) in the folder, else `receipts`. Category folders
  still work. The assignment key of a photo directly in the folder is its file name.
- Rule `iris-clean/1` (`iris_eval/imageclean.py`): every private photo the harness hands on
  (readers in `run_reader`, `score`, the dev export) is a clean copy in
  `OCR_PRIVATE_DATA/.iris-clean/<sha256>.<jpg|png>`: orientation applied first, then EXIF (GPS
  included), XMP, ICC, comments and trailing data removed. Upright JPEGs are cleaned losslessly
  (pixels compared); rotated JPEGs are re-encoded with their own quantisation tables; other formats
  become PNG; a photo that cannot be opened (HEIC) is left out, never copied as it is. Originals
  are never modified. `private status` counts originals that still carry GPS.
- `private mark-seen` writes the sha256 of every photo now in the folder to the seen list
  (`--seen-list`, `OCR_PRIVATE_SEEN`, or `.iris-seen.txt` in the folder, which is also read by
  default), so every current photo is development only (held-out -> dev, the change E10 allows).
**Why.** The owner's folder is flat, and its photos still carry GPS data.

### E16: SplitLah references in their real format
**Rule.** Private ground truth accepts SplitLah's real reference format
(`splitlah-independent-reference-draft-1`, from SplitLah's `reference-format` folder), checked by a
Python port of its validator `reference-contract.mjs` (same paths and codes), and converted from
`known` fields only (mapping in eval/README.md). This replaces E10's `splitlah-ref/1`, which was
built from a description and never matched a real file; that format is no longer accepted.
**Why.** The owner's references use the real format. `unknownReferenceCredit: false`: a field that
is not known neither earns nor loses points, so it is left out of the ground truth.

## WO-005 decisions (coding agent, 3 Dec 2026; for orchestrator review)

### E17: TabRecSet pages come from the real archive layout
**Rule.** The TabRecSet planner pairs `TSR_TCR_annotation/english/<name>.json` with
`image/english_all-line/<name>.jpg` (same stem; the two folders must be the file's own parents,
compared without regard to case, so the wrapping folder 'TabRecSet (CurveTabSet)' of E13 or any
further one does not matter). `image/english_no-line/`, `image/english_three-line/`,
`TD annotation/` and everything Chinese are ignored. Unpaired files on either side are counted in
the log and left out; no pair at all stops the run with the layout. The WO-004 guesses (an
`English` folder anywhere, images beside their annotation) are no longer accepted. TabRecSet had
no frozen split, so none changes; no other dataset's split or lock is touched.
**Why.** The owner's `--diagnose tabrecset` showed the layout (5,316 annotations and 5,316
all-line images with the same names); the old planner looked for a folder named exactly
`english`, which the image folders (`english_all-line`) never are, so it found 0 images. The
all-line set is complete and the other two are generated copies with the same names, so using
only all-line keeps copies of one table out of both splits (E6, E9).

### E18: Every documented harness command is an `eval\*.py` script; `--private-dir`
**Rule.**
- `eval/private.py`, `eval/prepare.py`, `eval/run_reader.py` and `eval/score.py` are thin
  wrappers (like `fetch_pack.py` and `export_dev.py`) that put `research/eval` on the module path
  and call the module's `main`. They run from any folder in Command Prompt, PowerShell or a Unix
  shell with no `PYTHONPATH`. eval/README.md documents only these scripts; `python -m
  iris_eval.<module>` still works for developers who set the path.
- The private folder is given with `--private-dir <folder>` on `private.py status` and
  `mark-seen`, `run_reader.py`, `score.py` (where it implies `--private`) and `export_dev.py`
  (used only with `--include-private`, because the export leaves the PC); `OCR_PRIVATE_DATA` is
  the fallback. `convert-splitlah` does not use the folder and has no such option.
- A command asked to use private photos with no folder given or set, or with a `--private-dir`
  that does not exist, stops with a message (exit 2 for `private.py`, 1 for the others) instead of
  carrying on without the photos (E3). The folder is never created. Messages do not print the
  folder path.
**Why.** `py -m iris_eval.private ...` failed on the owner's PC (`No module named 'iris_eval'`)
because the module path was not set in his terminal; the owner should not need a `set`,
`setx` or `$env:` step for any documented command.

## WO-006 decisions (coding agent, 12 Dec 2026; for orchestrator review)

### E19: The eval scripts run in the Python that starts them, and say when it lacks a package
**Rule.**
- No `eval/*.py` script has a `#!` line. They are run as `py eval\<script>.py` on Windows and
  `python3 eval/<script>.py` elsewhere, never as executables, so `py` uses the same default
  Python as `py -m pip`. A test fails if a `#!` line comes back.
- Each wrapper that needs third-party packages calls `iris_eval.preflight.require(...)` before it
  imports the harness, with the packages it needs: `private.py`, `run_reader.py` and `score.py`
  rapidfuzz, apted and Pillow (what their harness modules import when they load); `prepare.py`
  rapidfuzz, apted and pyarrow; `export_dev.py` rapidfuzz, apted, Pillow and pyarrow. If one is
  missing it prints the script, the missing packages, the Python in use (`sys.executable` and
  version) and `"<sys.executable>" -m pip install -r <requirements.txt>` (relative to the
  current folder when the file lies under it, so `research\eval\requirements.txt` from the
  repository root; absolute otherwise; on Windows a hint to put `&` in front in PowerShell), and
  exits with code 4. No traceback.
- pyarrow is checked by `prepare.py` and `export_dev.py` only (orchestrator, WO-006 review): both
  prepare fetched datasets, CORD v2 included, and without the check a missing pyarrow would fail
  mid-run without the message. It is still imported only by the CORD v2 converter (E12); the check
  does not import it. `fetch_pack.py` and `download.py` stay standard library only and have no
  check.
- `iris_eval.preflight` is standard library only and checks presence with
  `importlib.util.find_spec`; it imports nothing it checks.
**Why.** On the owner's PC, `py -m pip install -r research\eval\requirements.txt` installed into
Python 3.14 while `py eval\private.py` failed with `No module named 'PIL'`: the `py` launcher
follows `#!/usr/bin/env python3` and runs whichever `python3` is first on PATH (often another
interpreter, such as the Microsoft Store alias), whereas `py -m pip` ignores the line. Without the
line both use the launcher's default. The check makes any remaining mismatch self-explaining.
Exit code 4 is new and distinct from 1 (usage), 2 (manifest or private folder) and 3 (some
datasets failed).

## WO-002 part 1 decisions (coding agent, 14 Dec 2026; for orchestrator review)

### E20: Bake-off readers run out of process, each in its own environment
**Rule.**
- One reader per candidate in `research/readers/<name>/reader.py`, run with the Python of its own
  virtual environment; the readers share only `_common/irisdoc.py` (standard library) and, for
  transformers readers, `_common/vlm.py`. The harness scores their output files; it never imports
  a model package.
- Each reader pins its packages (`requirements.txt`) and its weights: SHA-256 where the files are
  known in advance (RapidOCR's ONNX files, docTR's hash-named files), a Hugging Face commit where
  one was readable from here, otherwise the downloaded commit and every file's SHA-256 recorded at
  download (PaddleX, PaddleOCR-VL-1.8). The full resolved package set is saved with every run.
- Hugging Face weights are downloaded only if the repository's licence tag is on the O4 list.
  Reading runs with model hubs offline (`HF_HUB_OFFLINE=1`); readers send nothing anywhere (O2).
- Declared confidence threshold: the library's own drop threshold where it has one (RapidOCR and
  PaddleOCR: 0.5), else the harness default 0.5. Readers keep every recognised line (drop
  threshold 0) so doubtful text is flagged, not silently omitted. Thresholds are never tuned on
  our data.
- Generative readers (Granite-Docling, GLM-OCR, PaddleOCR-VL, Florence-2; settings: E30) decode
  greedily and give each word the lowest probability of the tokens that produced it. A reader whose
  model exposes no confidence (the PaddleOCR-VL pipeline) reports none, so all its errors count as
  silent (E3).
**Why.** The candidates' dependency trees conflict (PyTorch builds, ONNX Runtime, PaddleX's
pins), and E7's silent-error metric needs a declared threshold and real confidences.

### E21: Fixed dev subset `iris-wo002-subset/1` for slow candidates
**Rule.** Per (dataset, category), dev pages ranked by
`sha256("iris-wo002-subset/1:<dataset>:<key>")`, first 10 (120 pages in the 14 Dec 2026 export,
10 of them owner photos). Generative candidates run on the subset; every candidate is also scored
on it, so all are compared on the same pages. Public page IDs are frozen in
`research/bakeoff/subset-dev-wo002.json`; owner photos are chosen by the rule at run time.
`score.py`/`run_reader.py` `--page-list` restricts a run to such a list (pages not on it are not
counted as missing).
**Why.** A 0.3-1B generative model at 30-60 s per page would need 5-9 hours per candidate for all
522 dev pages; the task allows a fixed, seeded, recorded subset.

### E22: The owner's GPU kit installs its own Python 3.13 with uv
**Rule.** `research/bakeoff/bakeoff.py` runs on the owner's Python 3.14 and installs uv 0.13.15
(MIT/Apache-2.0) and a private Python 3.13 under `eval/.data/bakeoff/`; readers run in 3.13
environments. PyTorch's CUDA build is chosen by `uv pip install --torch-backend auto`. A dry run
prints the plan; reruns resume. Candidates behind an open decision are skipped unless their
`--allow-...` flag is given.
**Why.** paddlepaddle 3.3.1 has no Python 3.14 wheels (PyPI, checked 14 Dec 2026) and the owner
asked for one command with free software only.

## Decisions on WO-002 part 1 (owner and orchestrator, 15 Dec 2026)

Answers to D1-D4 and D6 of `docs/reports/wo002-bake-off-part1.md`.

### E23: No paddleocr or paddlex; Paddle's official ONNX files run directly (owner, D1 = b)
**Rule.** No reader installs `paddleocr` or `paddlex`, and no LGPL package enters a reader
environment. PP-StructureV3's layout and table models, and any other Paddle pipeline, run from
Paddle's official ONNX files with ONNX Runtime directly. The `paddleocr-vl-1.8-pipeline`
candidate is dropped; `paddleocr-vl-1.8` (the model alone, through transformers) stays.
**Replaces** in E20: weights downloaded by PaddleX, and the PaddleOCR-VL pipeline as a reader
without confidence. In E22: candidates skipped behind an open decision, and the `--allow-...`
flags (both removed). Python 3.13 stays, now only because the pinned environments were resolved and
tested on it; nothing needs paddlepaddle.
**How** (coding agent; for orchestrator review)
- `readers/_common/paddle_onnx.py` downloads `PaddlePaddle/<name>_onnx` at a pinned commit, after
  the licence-tag check, and verifies the pinned SHA-256 on every load. The processing around the
  models is ours, written after PaddleX 3.8.0's (Apache-2.0; read, not installed).
- The result is evidence about Paddle's models, not about the PP-StructureV3 package. Reading
  order is our own XY-cut, so the order metric of `ppstructurev3-*` is ours, not Paddle's. The
  other differences are listed at the top of `readers/ppstructurev3/reader.py`.
- These readers run on the CPU: the `onnxruntime` wheel is CPU-only, and the GPU builds need NVIDIA's
  libraries outside PyTorch (E26 does not cover that) or Microsoft's DirectML binary, which is not
  open source.
- "LGPL package" means a package whose own licence is LGPL. LGPL libraries inside permissively licensed
  wheels: E27.
**Why.** Owner decision: O4 applies to research dependencies too (as E14). It is also the path E4
proposes for the engine.

### E24: RapidOCR's PP-OCRv6 files are preliminary evidence; Paddle's own run beside them (orchestrator, D2)
**Rule.** Results of RapidOCR's PP-OCRv6 ONNX files count as preliminary evidence for PP-OCRv6.
Paddle's official ONNX files run in the same bake-off as `ppocrv6-{tiny,small,medium}-paddle`, on
the same pages, and the two are compared.
**First result** (one dev page, `research/bakeoff/compare_ppocrv6.py`): the files have different
SHA-256 but compute the same thing. For all three sizes the detection output is identical, the
recognition output differs by less than 0.000003, and the character lists are the same. Any
difference in the bake-off therefore comes from the two pipelines' settings, not from the weights.

### E25: docTR's weights are Apache-2.0 (orchestrator, D3)
**Rule.** docTR's pretrained weights, which state no licence of their own, are accepted as
Apache-2.0 under the project's licence.
**Why.** The project publishes the weights itself and is "Distributed under the Apache 2.0 License".

### E26: NVIDIA's CUDA runtime, research runs on the owner's PC only (owner, D4)
**Rule.** NVIDIA's CUDA runtime is allowed inside PyTorch's CUDA build, for research runs on the
owner's PC. It is never shipped, and nothing we ship may need it.
**Why.** It is free of charge but not open source (O4, O5). Without it the generative candidates
are too slow to measure.

### E27: LGPL libraries inside permissively licensed wheels, research runs only (owner, D6 = a)
**Rule.** A research reader may use a permissively licensed package whose wheel contains an LGPL
library. Packages that are LGPL themselves stay out (E23). Nothing we ship may contain such a library.
**Applies to** shapely 2.2.0 (GEOS; used by RapidOCR and docTR), opencv-python(-headless) 5.1.0.95
(FFmpeg; for video, which no reader uses) and setuptools 84.2.1 (autocommand; an install tool).
**For the engine** it needs an OpenCV build without FFmpeg, and no shapely. The two readers that run
Paddle's own files already work without shapely.
**Why.** Nothing in the research environments is distributed. Refusing would have removed docTR and
RapidOCR's three PP-OCRv6 candidates from the bake-off.

## WO-002 part 2 decisions (coding agent, 18 Dec 2026; for orchestrator review)

The new error definitions are in E7 (amendment).

### E28: Normalisation `iris-norm/2`: formula markup and dot leaders
**Rule.** Before the steps of `iris-norm/1`, on ground truth and predictions alike:
- LaTeX becomes the characters it prints (`$\mathbf{a}_{(1)}$` -> `a(1)`, `2.67 \pm 1.15` ->
  `2.67 ± 1.15`), with spaces where TeX prints them. Only known commands count, so paths, prices and
  ordinary text stay as they are.
- Dot leaders (five dots or more, as in a table of contents) become one space.
Scores made with `iris-norm/1` cannot be compared with `iris-norm/2`.
**Why.** Some ground truth (OmniDocBench, DocLayNet) and some readers write formulas as LaTeX, others
as plain characters, for the same print. On the DocLayNet dev pages 2,283 "words" were single dots of
leaders, 2,086 of them on one contents page.

### E29: Ground truth says when it is incomplete; FATURA's text (D5, orchestrator)
**Rule.**
- `iris-gt/1` gets an optional `text.complete` (default true). False means that the page prints more text
  than the ground truth holds. Such a page has no CER, WER, order score or extra words, because correct
  reading would be punished; its wrong, silent and missed words still count.
- FATURA: the text is the `OTHER` region plus the region lines it does not contain. Fields unchanged.
- DocLayNet: the lines keep the PDF's own order. Sorted by height, as before, the lines of neighbouring
  columns alternated, which no reader that returns whole paragraphs could match. Still no reading-order
  claim. Cells inside `Formula` boxes are dropped (their PDF text is scrambled) and the page is
  incomplete. A page whose text layer is letter-spaced (5% of its words or more in runs of single
  letters) has no text ground truth.
- OmniDocBench: a page is incomplete when it has a displayed formula, a masked or ignored region, or a
  text or table region without transcription.
- The rules look at annotations only, never at what a reader wrote. Splits are unchanged.
**Why.** Found on dev pages only (docs/reports/wo002-bake-off-part2.md): every reader "missed" the same
words because the ground truth was wrong, not the readers.

### E30: Documented settings for Granite-Docling and PaddleOCR-VL-1.8
**Rule.**
- PaddleOCR-VL-1.8 reads a page region by region, as its model card documents: PP-DocLayoutV4 (Apache-2.0,
  pinned commit) finds the regions and their order, the VLM reads each with the prompt for its kind.
  Settings and clean-up steps are those of PaddleX's `PaddleOCR-VL-1.8` pipeline (read, not installed:
  E23), including its rule that cuts off text repeated over and over. Known differences are listed at the
  top of `readers/_common/regions.py`. Text outside the regions: E32.
- Granite-Docling keeps the model card's whole-page prompt; new are the key-value cache and the stop text
  `</doctag>` of Docling's own preset. It gets no repetition guard, because Docling's preset has none.
- No setting was chosen by its score on our pages.
- The transformers environment gets scipy 1.18.1 (BSD-3-Clause; docTR's environment already has it),
  which transformers needs to sort PP-DocLayoutV4's regions.
**Why.** Both looped. For PaddleOCR-VL the cause was our setup: whole pages with one "OCR:" prompt are
not documented. For Granite-Docling the settings already matched; read again, it still looped on 25 of
110 public pages, so its loops are the model's own.

### E31: Held-out runs have their own script
**Rule.** `research/bakeoff/heldout.py` is the only kit script that reads held-out pages. It needs
`--heldout-scoring-run` and the finalists by name, writes to `<work>/heldout`, and its zip has totals
only: no page IDs, no text. `bakeoff.py` still has no option for held-out pages.
**Why.** E2 and WORKFLOW.md: held-out pages are scored by the runner, once, and never opened by an agent.

### E32: Text outside the regions is read or flagged, never dropped; GLM-OCR by regions (D7, orchestrator)
**Rule.** A reader that reads a page region by region must account for every text line on it:
- PP-OCRv6 small finds the text lines of the whole page. A line is covered when regions that were read, and that
  returned text, contain its middle axis except for at most one line height (for short lines, half the line).
- A line that is not covered is read by the same model as a region of its own, with the text prompt.
- If the model returns nothing for it, PP-OCRv6's own reading is added with the review flag
  `outside-regions`. If that is empty too, the block has only its box and the flag.
- Each page records how many lines were found, outside and flagged (`source.outsideRegions`).
- Detection uses PaddleOCR's settings, but small pages are enlarged to a short side of 736 pixels (RapidOCR's
  default). No value was chosen by its score on our pages (E20).

Both region readers share one pipeline (`readers/_common/regions.py`): `paddleocr-vl-1.8` and
`glm-ocr-regions`. The latter uses GLM-OCR's documented prompts for text, tables and formulas and its
official toolkit's generation settings (greedy, 8,192 tokens, repetition penalty 1.1), with the layout model
of PaddleOCR-VL (PP-DocLayoutV4). `glm-ocr` stays the whole-page mode.
**Why.** E3. The documented pipelines skip what the layout model takes for a picture, without a word: on one
form that was 63% of the page. A missing text that nobody is told about is worse than one to review.
**Limit.** It catches lines that no region covers, not words the model leaves out inside a region it did read.
A line that a region cuts through is read again in full, so part of its text can appear twice, without a flag.
**Result.** On the subset both GLM-OCR modes make the same share of silent errors (4.49% whole page, 4.51%
regions); whole page finds more receipt fields (183 against 181 of 189), so `glm-ocr` is the heavy finalist
next to `paddleocr-vl-1.8`.

## Model choice and milestone 1 close (owner and orchestrator, 22 Dec 2026)

Held-out results: `docs/reports/wo002-heldout.md`.

### E33: The models of v1.0 (owner)
**Rule.**
- **Text, in every runtime (browser and local service):** PP-OCRv6 small from Paddle's official ONNX files
  (`PP-OCRv6_small_det`, `PP-OCRv6_small_rec`, `PP-LCNet_x1_0_textline_ori`; Apache-2.0), pinned as in
  `research/readers/_common/paddle_onnx.py` (E23).
- **Layout and tables, on the local service:** PP-StructureV3's layout and table models, official ONNX files (Apache-2.0),
  as in `research/readers/ppstructurev3`, with PP-OCRv6 small for the text. In the browser, structure follows once these
  models fit a browser's memory (milestones 4 and 5); until then the browser returns text and simple structure.
- **No heavy reader in v1.0.** GLM-OCR, PaddleOCR-VL, Granite-Docling, Florence-2 and docTR are not used. The engine keeps
  its reader stage swappable, so a reader can be added later by a new owner decision.
- **Never silent (E3) rests on the engine's own checks:** calibrated confidence, format and arithmetic checks and photo
  quality (milestone 3), not on a second reader.
**Why.**
- PP-OCRv6 small held up on held-out pages (4.3% silent words, against 6.2% on dev), is small (about 38 MB of
  models) and fast on a CPU, so one reader serves phones, browsers and PCs.
- PP-StructureV3 is the only finalist that rebuilds tables (held-out TEDS 0.92 on PubTabNet).
- GLM-OCR was the most accurate on receipts (3.1% silent words against 8.8%), but on some unseen pages it wrote text that
  is not on the page (17% extra words on hard photos), it is weak on tables and it needs a GPU. The owner chose one model
  family: lighter, the same in every runtime, no GPU needed.
- PaddleOCR-VL-1.8 failed to load in the held-out run and was not run again: it reports no confidence, so it cannot flag
  its own errors (E3); it found only 84% of the fields on the owner's receipts (dev); and PP-StructureV3 covers tables.
- Paddle's official PP-OCRv6 small files and RapidOCR's copies scored the same on dev (6.7% silent words each); the
  official files are D1's choice (E23) and also run inside PP-StructureV3.
**Known gap.** On receipts PP-OCRv6 small leaves 8.8% of words wrong without a flag (held-out CORD). Milestone 3 measures
its checks against that number.

### E34: Text files are stored with LF (orchestrator)
**Rule.** `.gitattributes` sets `* text=auto eol=lf`: git stores and checks out text files with LF on every system and
detects binary files by itself.
**Why.** Files edited on Windows came back with CRLF, so every line showed as changed and reviews of the real changes were
hard to read.
