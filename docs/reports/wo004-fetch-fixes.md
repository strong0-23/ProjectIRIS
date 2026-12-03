# WO-004 report: the three failed downloads and the private photo folder

Coding agent, 3 Dec 2026, branch `wo/004-fetch-fixes` (from `origin/main` 3405ff7). Issue #6.

## Outcome against the acceptance line

| Acceptance item | Status |
|---|---|
| Tests cover each fix: ZIP64 offsets above 4 GB, a range-ignoring host, a wrapped layout, flat private folders, metadata stripping (a synthetic JPEG with GPS comes out without it) | **Met.** 142 tests pass (101 before, 3 of them rewritten for the real SplitLah format), on Python 3.11, 3.13 and 3.14.6. |
| The owner's next run either fetches all three or prints a diagnosis that names the problem | **Prepared, not provable from here** (the sandbox cannot reach Zenodo or figshare). Each failure now has a fix for its most likely cause (below), and every remaining failure path ends with "run `--diagnose <dataset>`", which names the compression method, the ZIP64 and offset state, the host's range answer and the folder layout. |
| No dataset content, owner photo, private path or receipt detail in the diff | **Met.** Synthetic archives, images and references only; one 471-byte synthetic AES archive is a test fixture. |

## The three failures: best determination and fix

**SmartDoc 2015 (`Truncated file header`).** `zipfile` raises this when a member's computed local
header position is at or past the end of the file. For a 26.6 GB archive whose directory it could
read (the planner ran and grouped the pages), the consistent explanation is an archive over 4 GB
written **without ZIP64 records**: member offsets stored modulo 2^32. `zipfile` then adds the same
multiple of 4 GB to every member, so most members land past the end of the file. A synthetic
archive built that way reproduces the owner's exact message with `zipfile`
(`test_archive_over_4gb_without_zip64_reads_where_zipfile_fails`). Range handling was checked as
well: it already required `206`, but did not check the end of the range or the total; it now does.
**Fix:** the packs read archives with their own reader (`pack/zipread.py`, E13): ZIP64 end records
and extra fields; for archives over 4 GB without ZIP64, each member's real offset is the candidate
`stored + k * 2^32` whose local header carries its name; every local header is read with its own
name and extra lengths and must match before any data is read; exact `206`/`Content-Range`
answers only. Zenodo sending no ETag is fine (the size is locked). If the cause is something else,
`--diagnose smartdoc2015-ch2` prints the ZIP64 state and checks the local headers of the first,
last and farthest members.

**BLN600 (`That compression method is not supported`).** This is `zipfile`'s message for any method
it does not know, raised before the password is used. The archive is protected with a password
given on the dataset page; such archives are typically WinRAR/7-Zip/WinZip **AES** archives
(method 99), and the WO-003 manifest already warned that AES was unsupported. **Deflate64** (method
9, Windows Explorer) is the other realistic candidate. LZMA and bzip2 are read by the standard
library, and zstd by Python 3.14 (the owner's version), so they are unlikely. **Fix (E14):**
pure-Python decoders in the repository for WinZip AES (AE-1 and AE-2, 128/192/256-bit) and
Deflate64, plus ZipCrypto; zstd on 3.14; any other method stops with its number and name. The
range-read path is kept (the directory was read by range on the owner's run), so the archive is
not downloaded whole. `--diagnose bln600` prints the method actually used.

**TabRecSet (`found none; top-level folders: ['TabRecSet (CurveTabSet)']`).** The archive wraps
everything in one folder, and the message showed only that folder. The planner found annotations
(the first check passed) but no image with a matching name, most likely because images sit beside
their labelme JSON inside `TSR_TCR_annotation`, a folder the old planner excluded for images. The
real folder names are still unknown. **Fix:** planners see names without one wrapping folder (all
datasets, E13); the TabRecSet planner accepts an image next to its annotation (preferring the
annotation's own folder, then images outside annotation folders, and stopping on ambiguity); when
nothing matches it prints the folder layout it found (folders to three levels, files per extension,
first names) and stops. `--diagnose tabrecset` prints the same layout for the whole archive.

## Decision on the BLN600 decoder

No third-party decoder was added. The task asked for the smallest O4-clear library, but E8 keeps
`fetch_pack.py` on the standard library only, and the candidates were (PyPI, 3 Dec 2026):
inflate64 1.0.4 (LGPL-2.1-or-later: not O4-clear), zipfile-deflate64 0.2.0 (Apache-2.0, but wheels
only to CPython 3.10, last release 2022), stream-inflate 0.0.43 (MIT, compiled wheels to 3.14),
pyzipper 0.4.0 (MIT) with pycryptodomex 3.24.2 (BSD/public domain, about 5 MB), cryptography 51.0.0
(Apache-2.0 or BSD-3-Clause, about 5.7 MB). The in-repo decoders (Apache-2.0, about 500 lines)
need nothing installed and cover both candidate methods. They were checked against FIPS-197,
against zlib, and in a throwaway sandbox environment against inflate64 (Deflate64 streams using
length code 285 and distance codes 30/31) and pyzipper (AES archives of every key size with
deflate, stored, LZMA and bzip2 inside). Neither package is a dependency. Speed: Deflate64 6-10
MB/s, AES about 1 MB/s, enough for 75 page images. Accepted by the orchestrator (3 Dec 2026);
stream-inflate and pyzipper remain the recorded O4-clear alternatives (E14).

## Example: `--diagnose` on a synthetic archive

A synthetic 8.6 GB sparse SmartDoc-like archive without ZIP64 records, served by the fake server
(port replaced):

```
== diagnose smartdoc2015-ch2 (reads archive directories only; writes nothing)
source 'archive' (zip, access range):
  host 127.0.0.1:PORT (answer from 127.0.0.1:PORT): range request bytes=0-0 -> 206, Content-Range 'bytes 0-0/8589944602', Accept-Ranges None, ETag none, Content-Length 1
  range requests: honoured
  archive 8.59 GB (8589944602 bytes): 48 entries, 48 files, 0 folders
  compression methods: 0 stored: 48
  encryption: none: 48
  ZIP64: end record no, locator no; extra fields: sizes 0/0, offsets 0; members beyond 4 GB: 28 (estimated)
  offsets: archive is over 4 GB WITHOUT ZIP64, so member offsets are stored modulo 2**32; each member's real offset is found by checking its local header
  names: 0 flagged UTF-8; data descriptors: 0
  local header ok: entry 0 at offset 0
  local header ok: entry 47 at offset 8589940474 (beyond 4 GB)
smartdoc2015-ch2: archive: every member is under one folder; planning without it
  wrapping folder: 'testDataset' (planners see names without it)
  layout inside 'testDataset' (folders to 3 levels; files per extension; first names):
    groundtruth/: .txt 24; e.g. img_00_000.txt, img_00_001.txt, img_00_002.txt
    input_test/: .jpg 24; e.g. img_00_000.jpg, img_00_001.jpg, img_00_002.jpg
planner:
  OK: 24 pages (phone-photos-hard 24), 6 groups
  first page: id 'img_00_000', files: image=testDataset/input_test/img_00_000.jpg, text=testDataset/groundtruth/img_00_000.txt
== smartdoc2015-ch2: no problem found
```

On a synthetic BLN600-like archive the method line reads
`99 aes (AES-256 AE-1, inner 9 deflate64): 10; 99 aes (AES-256 AE-2, inner 0 stored): 10` and
`encryption: AES: 20`. A host that ignores ranges shows
`range requests: NOT honoured (answered 200 instead of 206)`.

## What was built

- **`pack/zipread.py`** (E13): the archive reader; `describe()` gives the diagnosis facts.
- **`pack/inflate64.py`, `pack/aes.py`** (E14): Deflate/Deflate64 inflater; AES forward cipher and
  WinZip AE-1/AE-2 decryption (PBKDF2-HMAC-SHA1, CTR, HMAC-SHA1 check).
- **`pack/remote.py`**: `check_range` (status `206`, exact start/end, same total, else
  `RangeNotSupported` without reading the body), `probe` for the diagnosis, retries on connections
  cut mid-body.
- **`pack/sources.py`**: `Context` uses `ZipArchive`; one wrapping folder hidden from planners
  (`wrapping_folder`, `names`, `infolist`, `full_name`, `member_ref`); dry-run mode for diagnosis;
  error messages point at `--diagnose`.
- **`pack/planners.py`**: `layout_summary` printed whenever a layout is not found; TabRecSet
  matching as above; PubTabNet keeps full member names.
- **`pack/diagnose.py`** and **`eval/fetch_pack.py --diagnose <dataset>`** (licence gate applies;
  no password needed; writes nothing; exit 3 on a problem).
- **Private photos** (E15): `private.py` flat layout (`--private-category`, `iris-private.json`,
  default `receipts`; on `status`, `mark-seen`, `run_reader`, `score`, `export_dev.py`);
  `imageclean.py` (rule `iris-clean/1`) clean copies used everywhere a private photo is handed on;
  `status` reports `photos_with_gps`; `private mark-seen`.
- **SplitLah references** (E16): `splitlah.py` ports SplitLah's validator and converts the real
  `splitlah-independent-reference-draft-1` format (known fields only); `splitlah-ref/1` removed.
- **Docs**: `eval/README.md` (reader, `--diagnose`, private folder, location data, SplitLah
  mapping), `docs/DECISIONS.md` (E13-E16), `docs/MODULES.md` (new modules and contract changes),
  notes in the three manifests.

## Checks run

| Check | Result |
|---|---|
| `pytest` (research/eval), Python 3.14.6 (uv-managed CPython, pinned requirements) | 142 passed |
| `pytest`, Python 3.13.18 | 142 passed |
| `pytest`, Python 3.11 (uv venv, pinned requirements) | 142 passed |
| `ruff check` 0.17.5 (pinned) on `research/eval` and `eval/*.py` | all checks passed |
| `mypy --strict` 2.3.1 on `iris_eval` (43 files) and on `eval/fetch_pack.py`, `eval/export_dev.py` | no issues |
| `fetch_pack.py` with site-packages disabled (`-S -I`), in the suite | passes (`--list`, refusal, skip) |
| Python port of SplitLah's `reference-contract.mjs` vs the original under Node 22, on 21 synthetic references and on the owner's private references (codes compared, outside the repo) | identical results on all 33 inputs; 20 error codes exercised |
| Deflate64 decoder vs inflate64 1.0.4 (sandbox only) on streams with length code 285 and distance codes 30/31 | identical output; zlib refuses the same stream |
| AES decoder vs pyzipper 0.4.0 (sandbox only), AES-128/192/256 with deflate/stored/LZMA/bzip2 | identical output; wrong password refused |
| Reproduction of the owner's SmartDoc error with `zipfile` on a synthetic archive | `BadZipFile: Truncated file header` reproduced; the new reader reads every member |

## Not checked

- The real Zenodo and figshare archives (not reachable from the sandbox, O6). The causes above are
  best determinations; the owner's next run (or `--diagnose`) confirms them.
- Windows itself (paths and console were covered in WO-003 tests; name decoding mirrors `zipfile`
  including the `os.sep` rule, but was run on Linux only).
- HEIC photos: Pillow cannot open them here, so they are left out with a message rather than
  cleaned; a real HEIC file was not tried.
- Real phone JPEGs with maker notes, MPF secondary images or progressive scans from a phone: tested
  on synthetic progressive and baseline JPEGs with EXIF, GPS, ICC, a comment and trailing data.

## Decisions

Accepted by the orchestrator (3 Dec 2026), recorded in `docs/DECISIONS.md`: E13 (own archive reader, strict range answers, one
wrapping folder), E14 (in-repo Deflate64 and AES decoders instead of a library; options listed),
E15 (flat private folders, clean copies, mark-seen), E16 (SplitLah's real reference format replaces
`splitlah-ref/1`).

## Limitations and follow-ups

- Clean copies accumulate in `.iris-clean/` when photos are edited (one file per content); nothing
  prunes them yet.
- Totals that SplitLah references keep outside the public template (the
  `development_validation_extension` section) are deliberately not converted (orchestrator
  decision, 3 Dec 2026); only the template's sections are.
- `members_beyond_4gb` in a diagnosis is an estimate for archives without ZIP64 (directory order);
  the local header check is the authority.
