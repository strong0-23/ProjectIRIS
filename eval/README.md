# Evaluation data

Manifests and scripts for the evaluation set (docs/DECISIONS.md E2, O6). **No dataset files are
committed here.** Downloads and everything derived from them live in `eval/.data/` (git-ignored).
The scoring harness is in `research/eval/`.

```
eval/
  manifests/<dataset>.json   one per dataset: source, licence, categories, ground truth, files, split rule, data pack
  splits/<dataset>.json      frozen dev / held-out page IDs per category (IDs only), with sha256 digests
  locks/<dataset>.lock.json  sizes and sha256 of every file fetch_pack wrote (no content)
  fetch_pack.py              sample-only download: just the pages the splits need (standard library only)
  export_dev.py              the development split as one zip, held-out never included
  prepare.py                 convert a fetched dataset's split pages to ground truth
  run_reader.py, score.py    run a reader over a split; score its predictions
  private.py                 your own photos: status, mark-seen, SplitLah conversion
  download.py                whole-dataset download (WO-001; kept for small datasets)
  .data/                     git-ignored: raw/, gt/, index/, runs/, exports/
```

## On the owner's Windows PC (step by step)

The data is downloaded on your PC (O6). You do this once, then again whenever the orchestrator
asks. You need about **2 GB** of free disk space.

1. **Install Python.** Go to <https://www.python.org/downloads/windows/>, download the latest
   Python 3.14 "Windows installer (64-bit)", run it, tick **"Add python.exe to PATH"**, then click
   **Install Now**.
2. **Install Git.** Go to <https://git-scm.com/download/win>, download the installer and accept
   the defaults.
3. **Get the project.** Open the Start menu, type `cmd`, open **Command Prompt**, and run:
   ```
   cd %USERPROFILE%\Documents
   git clone https://github.com/strong0-23/ProjectIRIS.git
   cd ProjectIRIS
   ```
   (Already cloned? Run `cd %USERPROFILE%\Documents\ProjectIRIS` then `git pull`.)
4. **Fetch the data pack** (one command; it can take a while and can be re-run safely if it is
   interrupted):
   ```
   py eval\fetch_pack.py --all --accept-eval-only --archive-password bln600=<password>
   ```
   BLN600's publishers protect its archive with a password shown on the
   [dataset page](https://orda.shef.ac.uk/articles/dataset/BLN600_A_Parallel_Corpus_of_Machine_Human_Transcribed_Nineteenth_Century_Newspaper_Texts/25439023),
   next to its licence (CC BY-NC-ND 4.0). Read the licence there and put the password in place of
   `<password>` (or `set IRIS_BLN600_PASSWORD=<password>` first). It is never stored in the
   repository. Without it, BLN600 is skipped with a one-line message and everything else is
   fetched.
   It prints a short table at the end: pages per dataset, category and split, and how much was
   downloaded. A line `NOT FETCHED: ...` means a dataset failed: run
   `py eval\fetch_pack.py --diagnose <dataset> --accept-eval-only` for it and copy that line and
   the diagnosis to the orchestrator (see "`--diagnose`" below). Nothing needs to be installed for
   this step.
5. **Install the harness requirements** (once):
   ```
   py -m pip install -r research\eval\requirements.txt
   ```
6. **Export the development split** (one command):
   ```
   py eval\export_dev.py --accept-eval-only
   ```
   It prints the size first, then writes `eval\.data\exports\iris-dev-<date>.zip`. That zip holds
   only development pages; hand it to the orchestrator. Add `--include-private --private-dir <your folder>`
   to include your own development photos (see "Your own photos" below). Never share the zip publicly.
7. **Commit the new split and lock files** (IDs and hashes only, no content): ask the Git agent,
   or tell the orchestrator they were created (`eval\splits\*.json`, `eval\locks\*.lock.json`).

Held-out pages stay on your PC. They are scored there (`--heldout-scoring-run`) and never
exported or opened by an agent.

Every command is a script in `eval\`, run from the repository folder exactly as written: each
script finds the harness itself, so there is nothing to `set` first (no `PYTHONPATH`, no
`$env:`), and the same line works in Command Prompt and PowerShell. `py eval\<script>.py --help`
lists a script's options.

### If a command says a package is missing

A computer can have more than one Python, and `pip` installs into one of them only. When a script
needs a package that the Python running it does not have, it stops with a short message: which
Python is running (its full path and version), the missing packages, and the line that installs
the requirements into that same Python, for example:

```
"C:\Users\<you>\AppData\Local\Programs\Python\Python314\python.exe" -m pip install -r research\eval\requirements.txt
```

Copy the line from the message (not this example), run it from the repository folder, then run
your command again. In PowerShell, type `&` and a space in front of the line. `fetch_pack.py` and
`download.py` need no packages.

## Quick start (any machine)

```bash
python eval/fetch_pack.py --list                       # datasets, licence use, estimated download
python eval/fetch_pack.py --all --accept-eval-only     # fetch every pack the licence gate allows
pip install -r research/eval/requirements.txt          # plus Tesseract 5 with eng for the baseline
python eval/prepare.py cord-v2                         # converts the split's pages, checks the frozen split
python eval/export_dev.py --accept-eval-only           # dev zip (prepares every fetched dataset first)
python eval/export_dev.py --import iris-dev.zip --data-dir <empty folder>   # receiving side (e.g. the sandbox)
python eval/run_reader.py --reader tesseract --dataset pubtabnet-final-eval --split dev --out eval/.data/runs/tesseract-dev/predictions
python eval/score.py --predictions eval/.data/runs/tesseract-dev/predictions --dataset pubtabnet-final-eval --split dev --out eval/.data/runs/tesseract-dev
```

On Windows write `py` for `python` and `\` for `/`; nothing else changes. The scripts in `eval/`
set their own module path, so no `PYTHONPATH` is needed (`python -m iris_eval.<module>` still
works for developers who set it).

`score` writes `results.json` (schema `iris-results/2`) and `summary.md`. `--page-list <file>`
(JSON lines with `dataset` and `key`, as written by the WO-002 bake-off runner) restricts
`run_reader.py` and `score.py` to those pages, e.g. a fixed subset. Add
`--private-dir <folder>` to `run_reader.py` and `score.py` to include your own photos (it implies
`--private`; `--private` alone uses `OCR_PRIVATE_DATA`).

## `fetch_pack.py`: sample-only download

For each dataset with a `pack` in its manifest:

1. **Licence gate** (O4): `excluded` is refused; `evaluation-only` needs `--accept-eval-only`;
   `evaluation-only-needs-decision` is refused until the owner decides. A source marked
   `password_required` needs its password at run time (`--archive-password <dataset>=<password>`
   or the variable named by `password_env`); without it the dataset is skipped. Manifests never
   hold a password (the validator refuses one).
2. **List the pages on offer** without opening any page: from the archive's directory (the list
   of member names, read with an HTTP range request), or from a small index file (COCO
   `test.json`, `OmniDocBench.json`, `final_eval.json`).
3. **Apply the split rule** and check it against `eval/splits/<dataset>.json` (written on the
   first run; a later difference stops the run).
4. **Fetch only the files of the dev and held-out pages**: one range request per archive member
   where the host allows it, one request per file for per-file hosts. A whole archive is fetched
   only where there is no other way: parquet shards (CORD), FUNSD (17 MB), or as a fallback when
   a host ignores range requests, and only up to `--max-whole-gb` (default 2) and the source's
   `whole_max_bytes`. Otherwise the run stops and says so.
5. **Lock**: the first run records each file's size and sha256 (and each remote archive's size
   and ETag, or figshare file id) in `eval/locks/<dataset>.lock.json`. Later runs verify against
   it: a damaged local file is fetched again and must match; a remote archive that changed is
   refused; new files need `--update-lock`. Each archive member's CRC-32 is also checked.
6. Writes `raw/<dataset>/pack.json` (`iris-pack/1`: the page list with categories, groups and
   a few attributes, and the files of each selected page by role) and prints the summary.

Archives are read by the harness's own small reader (`iris_eval/pack/zipread.py`, standard
library only): ZIP64 records and extra fields for sizes and offsets above 4 GB; archives over 4 GB
written *without* ZIP64 (offsets stored modulo 2^32: each member's real offset is found by
checking its local header); every member's local header is read with its own name and extra
lengths and must carry the member's name before any data is read; methods stored, deflate,
Deflate64, bzip2, LZMA, xz and (Python 3.14+) zstd; ZipCrypto and WinZip AES passwords. Every
range answer must be `206` with a `Content-Range` naming exactly the bytes asked for; a host that
ignores ranges is never read as if it honoured them. When every member of an archive sits under
one top-level folder, planners see the names without it (storage paths and locks keep the full
member name).

Archive members are stored under `raw/<dataset>/<source>/<member path>`; paths are checked for
Windows rules (no `..`, drive letters, reserved names such as `CON`, or `<>:"|?*`), and a path
longer than 120 characters is stored under `<source>/_long/<hash><ext>` to stay within Windows'
260-character limit.

### `--diagnose <dataset>`: what an archive looks like (no content)

```
py eval\fetch_pack.py --diagnose smartdoc2015-ch2
py eval\fetch_pack.py --diagnose bln600 --accept-eval-only      (no password needed)
```

It reads only archive directories, a few local file headers and (for figshare) the item's file
list, and prints: what the host answered to a one-byte range request (status, `Content-Range`,
`Accept-Ranges`, ETag) and whether that counts as honouring ranges; entry counts; compression
methods by number and name (and the real method inside WinZip AES); encryption; ZIP64 records and
extra fields, members beyond 4 GB, offsets stored modulo 2^32; a single wrapping folder; the folder
layout (folders to three levels, files per extension, first names); and what the page planner
makes of it. It writes nothing (no lock, split or data) and exits with 3 when it finds a problem.
Copy its whole output to the orchestrator.

## Datasets (manifests as of 23 Nov 2026)

Estimated download on the owner's PC with range requests working; pages per split once fetched
(dev / held-out per category, from the split rule and the documented dataset sizes).

| id | use | categories | download method | est. download | pages (dev / held-out) | converter |
|---|---|---|---|---|---|---|
| pubtabnet-final-eval | allowed | tables | `final_eval.json` whole + range reads into `final_eval.zip` | ~23 MB | 60 / 40 (frozen) | yes |
| cord-v2 | allowed | receipts | 2 parquet shards whole (test, validation) | ~476 MB | 45 / 30 | yes (pyarrow) |
| doclaynet | allowed | letters-and-reports | range reads into `DocLayNet_core.zip` and `DocLayNet_extra.zip` | ~70 MB | 45 / 30 | yes |
| fatura | allowed | invoices (synthetic) | range reads into `FATURA2.zip` (fallback: whole, 691 MB) | ~10 MB | 45 / 30, by template (30 / 20 templates) | yes |
| smartdoc2015-ch2 | allowed | phone-photos-hard | range reads into `testDataset.zip` (26.6 GB, never whole) | ~240 MB | 45 / 30, by document (21 / 14 documents) | yes |
| tabrecset | allowed | tables | figshare API, then range reads into the archive | ~60 MB | 45 / 30 | yes |
| olmocr-bench | allowed | book-or-scanned-pages, letters-and-reports, tables | no pack yet (needs a test-pass metric) | 0 | - | no |
| funsd | evaluation-only | forms | whole `dataset.zip` from GitHub (17 MB) | ~17 MB | 45 / 30 | yes |
| omnidocbench | evaluation-only | book-or-scanned-pages, letters-and-reports, screenshots | `OmniDocBench.json` whole + one request per page image | ~235 MB | up to 45 / 30 per category (English pages only) | yes |
| bln600 | evaluation-only | book-or-scanned-pages | figshare API, then range reads into the password-protected archive (password supplied at run time) | ~150 MB | 45 / 30 | yes |
| sroie, vrdu, ctdar2019, uvdoc | excluded | - | refused (no licence stated, O4) | - | - | - |

**Total estimated download: about 1.3 GB.** Worst case, if every host that may fall back to a
whole archive does so: about 2.2 GB plus the BLN600 archive (size unknown from here, capped at
2 GB), so at most about 4.2 GB. SmartDoc (26.6 GB), DocLayNet (35.5 GiB) and TabRecSet are never
downloaded whole.

Evaluation-only datasets (O4 amendment, 23 Nov 2026) are never trained on, never redistributed,
nothing from them is committed except IDs and numbers, and `score` reports them separately (their
categories carry `[evaluation-only]`).

## Licence gate (O4)

| use | meaning | fetch_pack.py / download.py |
|---|---|---|
| `allowed` | licence allows commercial use and redistribution | fetches |
| `evaluation-only` | non-commercial or no-redistribution licence, approved by the owner for evaluation only | needs `--accept-eval-only` |
| `evaluation-only-needs-decision` | as above, no owner decision yet | fetch_pack refuses |
| `excluded` | licence missing or unclear | refuses |

## Splits: `iris-split/1` and `iris-split/1-grouped`

`iris-split/1`, per (dataset, category): drop `split.exclude`; rank page IDs by
`sha256("<seed>:<dataset>:<page id>")`; keep the first `sample_per_category`; the first
`round(n * dev_fraction)` are **dev**, the rest **held-out**. Seed `iris-wo001`, dev fraction 0.6.
Sample sizes: 100 for PubTabNet (60 / 40), 75 elsewhere (45 / 30).

`iris-split/1-grouped` keeps pages that share a source on one side: groups are ranked by
`sha256("<seed>:<dataset>:group:<group>")`, the first `round(G * dev_fraction)` groups are dev,
and pages are then drawn by page hash from each side (`round(sample * dev_fraction)` dev, the rest
held-out). Used for FATURA (group = template) and SmartDoc (group = source document, found from
identical ground-truth files in the archive directory).

Both depend only on IDs and group labels, never on content. `prepare` and `fetch_pack` recompute
the split and fail if it differs from `eval/splits/<dataset>.json`. Changing a frozen split is an
orchestrator decision.

**Held-out pages are never read by agents** (AGENTS.md). `run_reader` and `score` refuse
`--split heldout` without `--heldout-scoring-run`, which is for reporting runs only. Every tool
prints counts, never document content, and results never contain text.

## Your own photos: `OCR_PRIVATE_DATA` (O7)

One private folder on your PC that you keep adding to, outside the repository. Every command
that uses it takes `--private-dir <folder>`, so nothing needs to be set first. From the
repository folder, in Command Prompt or PowerShell (replace `D:\IRIS-private` with your folder;
put it in quotes if its name has a space):

```
py eval\private.py status --private-dir D:\IRIS-private
py eval\private.py mark-seen --private-dir D:\IRIS-private
py eval\run_reader.py --reader tesseract --private-dir D:\IRIS-private --split dev --out eval\.data\runs\tesseract-dev\predictions
py eval\score.py --predictions eval\.data\runs\tesseract-dev\predictions --private-dir D:\IRIS-private --split dev --out eval\.data\runs\tesseract-dev
py eval\export_dev.py --accept-eval-only --include-private --private-dir D:\IRIS-private
```

Photos can sit directly in it, or in category folders, or both:

```
D:\IRIS-private\
  IMG_0412.jpg                        a photo directly in the folder (category: see below)
  IMG_0412.jpg.gt.json                optional ground truth (or IMG_0412.gt.json)
  phone-photos-hard\IMG_0533.jpg      a photo in a category folder
  iris-private.json                   optional: {"category": "receipts"}
  .iris-split.json                    written by the harness: the frozen split of every photo
  .iris-seen.txt                      written by "mark-seen": photos agents have seen
  .iris-clean\                        written by the harness: clean copies (no EXIF, no GPS)
```

- Category folders: `receipts`, `invoices`, `forms`, `letters-and-reports`, `tables`,
  `book-or-scanned-pages`, `screenshots`, `phone-photos-hard`. Other folders are skipped.
- A photo directly in the folder takes its category from `--private-category <category>` (on
  `private.py status`, `private.py mark-seen`, `run_reader.py`, `score.py` and `export_dev.py`),
  else from `iris-private.json` in the folder, else `receipts`.
- `--private-dir` is optional where the `OCR_PRIVATE_DATA` variable is already set (it is used
  when `--private-dir` is not given). Without either, the private commands stop and say so; a
  `--private-dir` folder that does not exist is an error, never created.
- **Split rule `iris-private/1`**: the first time the harness sees a photo it assigns it and
  writes the assignment to `.iris-split.json` inside that folder (never in the repository). Photos
  on the *seen list* go to dev; every other photo goes to dev when
  `int(sha256("iris-private/1:" + sha256(photo bytes))[:8], 16) < 0.6 * 2^32`, else held-out.
  Assignments never change, except that a held-out photo that later appears on the seen list
  moves to dev. A renamed or moved photo keeps its assignment.
- **Seen list**: photos agents already saw. A text file outside the repository, one entry per
  line: the photo's file name, `<category>/<file name>`, or its sha256; `#` starts a comment. Given
  with `--seen-list`, else `OCR_PRIVATE_SEEN`, else `.iris-seen.txt` in the private folder.
- **Mark every current photo as seen** (all become development only, O7):
  `py eval\private.py mark-seen --private-dir D:\IRIS-private`. It adds the sha256 of
  every photo now in the folder to the seen list (`.iris-seen.txt` unless you name another) and
  moves any held-out photo to dev. Photos you add later are assigned by the rule again.
- **Location data.** Every photo the harness hands on (to a reader in `run_reader`, to `score`,
  into the dev export) is a clean copy in `.iris-clean\`: orientation applied first, then EXIF
  (including GPS), XMP, ICC profile, comments and anything after the image data removed. An
  upright JPEG is cleaned losslessly (same pixels, checked); a rotated one is re-encoded with its
  own quantisation tables; other formats become PNG. Your original photos are never modified. A
  photo the harness cannot open (e.g. HEIC) is left out with a message, never copied as it is.
- Check counts (no file names are printed):
  `py eval\private.py status --private-dir D:\IRIS-private`. It also prints `photos_with_gps`: how many of your originals
  still carry GPS data.
- Photos without ground truth are assigned but not scored until a `.gt.json` exists.

### Ground truth for your photos

Either `iris-gt/1` (below; `id`, `dataset`, `category`, `split` and `image` can be left out) or a
**SplitLah owner reference** (`*.reference.private.json`, format
`splitlah-independent-reference-draft-1`), detected automatically by its `schema_version` (or
converted explicitly with `py eval\private.py convert-splitlah ref.json --out
IMG_0412.jpg.gt.json`).

The SplitLah format is the one in SplitLah's `tools/receipt-regression/reference-format`
(`reference-template.json`, validator `reference-contract.mjs`). Every field is
`{state, value | value_cents | quantity..., evidence}`; only fields in state `known` count. The
reference is first checked with a Python port of SplitLah's validator (a failing reference is
refused, with paths and codes only), then converted to key-value ground truth:

| known field | pair `field` | `key` |
|---|---|---|
| `products[].description` | `item_name` | - |
| `products[].quantity` (exact rational) | `item_quantity` (`3/2` -> `1.5`; `1/3` stays `1/3`) | item description |
| `products[].unit_price` | `item_unit_price` | item description |
| `products[].full_line_amount` | `item_amount` | item description |
| `discounts[].printed_amount` | `discount` | its description |
| `returns_and_adjustments[].printed_amount` | `adjustment` | its description |
| `charges[].printed_amount` / `rate_basis_points` | from `kind`: `service_charge`, `gst`, `tax`, ... else `charge` / `<field>_rate` | its description |
| `gst.printed_amount` / `gst.rate_basis_points` | `gst` / `gst_rate` (`900` -> `9%`) | - |
| `preparation_extension.rounding.adjustments[].signed_amount` | `rounding` | its label |
| `printed_payable_total` | `total` | - |

Money is integer cents, written as two decimals (`1070` -> `10.70`, `-100` -> `-1.00`). Known
`annotation.photo_condition_tags` become `conditions`. `text` and `tables` are not annotated. The
guessed `splitlah-ref/1` format of WO-003 is no longer accepted.

## Categories

`receipts`, `invoices`, `forms`, `letters-and-reports`, `tables`, `book-or-scanned-pages`,
`screenshots`, `phone-photos-hard` (crumpled, torn, faded, low light, skewed, shadowed). A page
belongs to one category; capture conditions go in the GT's `conditions` list.

## Ground-truth format: `iris-gt/1`

```json
{
  "schema": "iris-gt/1",
  "id": "<dataset>/<native id>", "dataset": "...", "category": "receipts", "split": "dev",
  "image": "<path>",
  "conditions": ["crumpled", "low-light"],
  "text":   {"lines": ["SHOP NAME", "Total 12.50"], "reading_order": true, "complete": true},
  "tables": [{"cells": [{"row": 0, "col": 0, "rowSpan": 1, "colSpan": 1, "text": "Item"}]}],
  "pairs":  [{"key": "Total", "field": "total", "value": "12.50"}]
}
```

`null` (or absent) = not annotated, so that metric is skipped; `[]` = annotated, none present.
`lines` are in reading order when `reading_order` is true. Keep line order natural; line breaks
do not cost anything in CER. `complete` (optional, default true) is false when the page prints more
text than `lines` holds; such a page has no CER, WER, order score or extra words, but its wrong,
silent and missed words count (DECISIONS E29). In a dev export, `image` is relative to the data directory.

What each converter produces (`research/eval/iris_eval/datasets/`): CORD rows of words and
item/total fields; DocLayNet PDF text cells outside formulas; FATURA region text and invoice fields; SmartDoc and
BLN600 transcription lines in reading order; TabRecSet tables only; FUNSD entity text and
question -> answer pairs; OmniDocBench text in reading order plus tables; PubTabNet tables and
cell text. Each module's docstring gives the details.

## Checks (developers)

From the repository root (the mypy config adds `research/eval` to mypy's search path, so the
`eval/` scripts type-check without setting `MYPYPATH`):

```bash
cd research/eval && python -m pytest -q && cd ../..
ruff check --config research/eval/pyproject.toml research/eval eval/*.py
mypy --config-file research/eval/pyproject.toml -p iris_eval
mypy --config-file research/eval/pyproject.toml eval/*.py
```

## Metrics

Defined in `research/eval/iris_eval/` (each module's docstring) and recorded in
docs/DECISIONS.md E7: CER and WER (order-independent at line level, `iris-norm/2`
normalisation), reading order (CER in the reader's order plus a pairwise order score), TEDS and
TEDS-struct, key-value accuracy, silent errors (words, numbers, cells, key-values; visible =
flagged or confidence below the threshold, default 0.5), missed words, extra words (invented or
repeated text, over predicted words), pages with repetition, ground-truth fields and amounts found
in the text, flag recall, false flags,
and cost (seconds per page, peak memory, model download size).
