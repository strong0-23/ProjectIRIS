# Model bake-off runner (WO-002)

One command runs every bake-off candidate on the development split and scores it. The readers are
in `research/readers/<name>/`; the candidate list, with estimates, is `candidates.json`.

## On the owner's Windows PC

You need: the repository (`git pull`), the dev data already fetched and prepared on this PC (the
same steps as eval/README.md, "On the owner's Windows PC", steps 1-5), an NVIDIA driver, about
**15 GB** free disk (Python, PyTorch with CUDA, model weights) and an internet connection.
Nothing here costs money.

1. Open **Command Prompt** in the repository folder:
   ```
   cd %USERPROFILE%\Documents\ProjectIRIS
   git pull
   ```
2. See the plan first (installs, downloads, estimated time per candidate; changes nothing):
   ```
   py -3.14 research\bakeoff\bakeoff.py --dry-run --private-dir D:\IRIS-private
   ```
3. Check that every candidate works on this PC. This installs everything, downloads the weights and
   reads one public page with each candidate; it needs no photos:
   ```
   py -3.14 research\bakeoff\bakeoff.py --smoke
   ```
   It ends with a table. If a line does not say `ok`, send the orchestrator that candidate's folder
   from `eval\.data\bakeoff\smoke\`. What it installs and downloads is reused by the real run.
4. Run it (it takes several hours; leave the PC on; it is safe to stop with Ctrl+C and run the
   same command again later, it continues where it stopped):
   ```
   py -3.14 research\bakeoff\bakeoff.py --private-dir D:\IRIS-private
   ```
   Replace `D:\IRIS-private` with your photo folder, or leave `--private-dir` out.
5. At the end it prints one screen of results and the paths of two zip files in
   `eval\.data\bakeoff\`: `bakeoff-results-<date>.zip` (numbers and page IDs) and
   `bakeoff-predictions-dev-<date>.zip` (predicted text of public development pages). Send both
   to the orchestrator. Never commit or publish them.

If a script says a package is missing, run the install line it prints (eval/README.md, "If a
command says a package is missing").

### What the command does on your PC

- Installs **uv** 0.13.15 (a free Python package manager, MIT/Apache-2.0, from PyPI) into
  `eval\.data\bakeoff\tools`, unless `uv` is already installed.
- Uses uv to install **Python 3.13** into `eval\.data\bakeoff\python` (a private copy, downloaded
  from the python-build-standalone project on GitHub; it does not touch your Python 3.14 or your
  PATH). The readers use 3.13 because their pinned packages were chosen and tested on it; this
  script itself runs on your 3.14.
- Creates four virtual environments in `eval\.data\bakeoff\venvs` (RapidOCR, Paddle's ONNX models,
  docTR, and one shared by the transformers readers) and installs each reader's pinned `requirements.txt`. For
  PyTorch readers, uv picks the CUDA build of PyTorch that matches your NVIDIA driver
  (`--torch-backend auto`); PyTorch's CUDA build includes NVIDIA's CUDA runtime libraries
  (free, under NVIDIA's licence; allowed for research runs on this PC only, DECISIONS E26). No
  paddleocr, paddlex or other LGPL-licensed package is installed (DECISIONS E23). Some permissively
  licensed packages contain LGPL libraries (shapely: GEOS; OpenCV: FFmpeg; setuptools: autocommand);
  that is accepted for research runs only (DECISIONS E27).
- Downloads the pinned model weights into `eval\.data\bakeoff\models` (from Hugging Face,
  ModelScope, doctr-static.mindee.com and GitHub). A Hugging Face repository is downloaded only
  if its licence tag is on the O4 list; every file's size and SHA-256 is recorded.
- Reads the pages with model-hub access switched off (`HF_HUB_OFFLINE=1`). Your photos are read
  from the clean copies (no EXIF, no GPS) as usual; nothing is uploaded anywhere.
- Scores each candidate with `eval\score.py` on its pages and on the fixed subset.

Everything lives in `eval\.data\bakeoff\` (git-ignored). To remove it all, delete that folder.

### Options

| option | what it does |
|---|---|
| `--dry-run` | print the plan and estimates, change nothing |
| `--list` | list the candidates |
| `--only a,b` | run only these candidates |
| `--full` / `--subset` | every candidate on every dev page / on the subset only (default: as in `candidates.json`) |
| `--smoke` | install and fetch everything, read one fixed public dev page with each candidate, print a table; no real run |
| `--include-private-predictions` | add your own photos' predicted text to the predictions zip (off by default) |
| `--work <folder>`, `--data-dir <folder>` | other working or data folder |

`compare_ppocrv6.py` compares RapidOCR's PP-OCRv6 ONNX files with Paddle's official ones on one
page (DECISIONS E24); how to run it is at the top of the script.

`bakeoff.py` has no option for held-out pages. The finalists are read and scored on them once, by a
separate script, after the orchestrator has approved them (DECISIONS E31):

```
py -3.14 research\bakeoff\heldout.py --dry-run --only <finalists> --private-dir D:\IRIS-private
py -3.14 research\bakeoff\heldout.py --heldout-scoring-run --only <finalists> --private-dir D:\IRIS-private
```

It ends with the path of `heldout-results-<date>.zip` (totals only). Send that file; the folder
`eval\.data\bakeoff\heldout\` stays on the PC and no agent opens it.

## Pages

`full` is every dev page. `subset` is rule `iris-wo002-subset/1`: per (dataset, category), pages
ranked by `sha256("iris-wo002-subset/1:<dataset>:<key>")`, first 10; content-blind, the same pages
for every candidate. `subset-dev-wo002.json` lists the public pages (120 in the dev export, 110
public); your own photos are chosen by the same rule at run time and are not listed. The slow
generative candidates run on the subset; every candidate is also scored on it, so all can be
compared on the same pages.

## Reader protocol

`<venv python> research/readers/<name>/reader.py --pages <jsonl> --out <folder> --device cpu|cuda
--models-dir <folder> [--variant v] [--fetch-only] [--limit n]` writes
`<out>/<dataset>/<key>.json` (one IRIS document per page), `<out>/reader.json` (models with sizes
and SHA-256, settings, load time, peak memory) and `<out>/failures.jsonl` (page IDs and exception
type only). See `research/readers/_common/irisdoc.py`.
