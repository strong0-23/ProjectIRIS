"""WO-002 model bake-off runner: one command that installs, fetches, runs and scores every candidate.

On the owner's Windows PC, from the repository folder (Command Prompt or PowerShell):

    py -3.14 research\\bakeoff\\bakeoff.py --dry-run --private-dir D:\\IRIS-private
    py -3.14 research\\bakeoff\\bakeoff.py --smoke
    py -3.14 research\\bakeoff\\bakeoff.py --private-dir D:\\IRIS-private

What it does, per candidate in ``candidates.json`` (``--only a,b`` to pick some):

1. Python: the readers run in Python 3.13 (the version their pins were chosen and tested on),
   installed by ``uv`` (MIT/Apache-2.0, from PyPI) into ``<work>/python``. This script itself runs
   in the Python that starts it (3.14 is fine) and needs only the harness packages
   (``research/eval/requirements.txt``).
2. Environment: one virtual environment per distinct requirements file (``<work>/venvs``),
   installed with ``uv pip install -r <reader>/requirements.txt``; for PyTorch readers
   ``--torch-backend auto`` picks the CUDA build that matches the installed NVIDIA driver. The
   resolved package list is saved as ``environment.txt`` with the results.
3. Weights: ``reader.py --fetch-only`` downloads the pinned weights into ``<work>/models`` (Hugging
   Face repositories have their licence tag checked first) and records size and SHA-256.
4. Read: the dev pages (``full``) or the fixed subset (``subset``, rule ``iris-wo002-subset/1``),
   with the network for model hubs switched off (``HF_HUB_OFFLINE=1``); peak GPU memory is polled
   with ``nvidia-smi`` when present. Already-read pages are skipped, so an interrupted run
   continues where it stopped: just run the same command again.
5. Score: ``eval/score.py`` on the candidate's pages and on the subset.

At the end it prints one screen of results and writes ``<work>/bakeoff-results-<date>.zip``
(results.json, summary.md, environment and reader records: page IDs and numbers only) and
``<work>/bakeoff-predictions-dev-<date>.zip`` (predicted text of the public dev pages; your own
photos' predictions only with ``--include-private-predictions``). Send both to the orchestrator;
never commit or publish them. Held-out pages are never read here: ``heldout.py`` does that, once, for
the finalists.

``--smoke`` checks the installation instead: every candidate is installed, its weights are fetched
and hashed, and it reads ONE fixed public dev page (``SMOKE_PAGE``) twice, the second time with
everything warm. Results go to ``<work>/smoke``, apart from the real run's, and say whether the
candidate works, not how good it is. ``--dry-run`` prints the plan, estimates and downloads and
changes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
READERS = REPO / "research" / "readers"
sys.path.insert(0, str(REPO / "research" / "eval"))

UV_VERSION = "0.13.15"
SUBSET_RULE = "iris-wo002-subset/1"
SUBSET_PER_GROUP = 10
SMOKE_PAGE = ("fatura", "Template2_Instance135")  # a synthetic public invoice with a ruled table, dev split


# --------------------------------------------------------------------------- pages


def subset(entries: list[dict[str, Any]], per_group: int = SUBSET_PER_GROUP) -> list[dict[str, Any]]:
    """Rule iris-wo002-subset/1: per (dataset, category), rank pages by
    sha256("iris-wo002-subset/1:<dataset>:<key>") and keep the first ``per_group``."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in entries:
        groups.setdefault((e["dataset"], e["category"]), []).append(e)
    out = []
    for g in sorted(groups):
        ranked = sorted(groups[g], key=lambda e: hashlib.sha256(
            f"{SUBSET_RULE}:{e['dataset']}:{e['key']}".encode()).hexdigest())
        out += ranked[:per_group]
    return out


def dev_pages(data_dir: Path, private_dir: Path | None) -> tuple[list[dict[str, Any]], list[str]]:
    os.environ["IRIS_EVAL_DATA"] = str(data_dir)
    from iris_eval.score import collect_entries

    datasets = sorted(p.stem for p in (data_dir / "index").glob("*.jsonl"))
    entries = collect_entries(datasets, private_dir is not None, "dev", None, private_dir)
    pages = [{"dataset": e.dataset, "key": e.key, "category": e.category, "image": str(Path(e.image).resolve()),
              "private": bool(getattr(e, "private", False)) or e.dataset == "private"} for e in entries]
    return pages, datasets


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# --------------------------------------------------------------------------- tools


class Kit:
    def __init__(self, work: Path, dry: bool, python: str) -> None:
        self.work = work
        self.dry = dry
        self.python = python
        self.log = work / "bakeoff.log"
        self.env = dict(os.environ)
        self.env.update({"UV_CACHE_DIR": str(work / "uv-cache"), "UV_PYTHON_INSTALL_DIR": str(work / "python"),
                         "PYTHONUTF8": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"})
        self._uv: str | None = None

    def say(self, msg: str) -> None:
        print(msg, flush=True)
        if not self.dry:
            self.work.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")

    def run(self, cmd: list[str], env: dict[str, str] | None = None, log: Path | None = None) -> int:
        self.say("  $ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        if log is None:
            return subprocess.call(cmd, env=env or self.env)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, env=env or self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            assert proc.stdout is not None
            for line in proc.stdout:
                f.write(line)
                if not line.startswith(("Downloading", "Fetching")) and "%|" not in line:
                    print("    " + line.rstrip(), flush=True)
            return proc.wait()

    def uv(self) -> str:
        if self._uv:
            return self._uv
        found = shutil.which("uv")
        if found:
            self._uv = found
            return found
        tools = self.work / "tools"
        exe = tools / ("Scripts/uv.exe" if os.name == "nt" else "bin/uv")
        if not exe.is_file():
            self.say(f"installing uv {UV_VERSION} (MIT/Apache-2.0) into {tools}")
            subprocess.check_call([sys.executable, "-m", "venv", str(tools)])
            py = tools / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            subprocess.check_call([str(py), "-m", "pip", "install", "--quiet", f"uv=={UV_VERSION}"])
        self._uv = str(exe)
        return self._uv


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_env(kit: Kit, cand: dict[str, Any], python: str) -> Path | None:
    req = READERS / cand["reader"] / cand["requirements"]
    text = req.read_text(encoding="utf-8")
    key = hashlib.sha256((text + str(cand["torch"])).encode()).hexdigest()[:10]
    # Keyed by the requirements alone, so readers with the same requirements share one environment.
    venv = kit.work / "venvs" / f"env-{key}"
    marker = venv / ".iris-installed"
    if marker.is_file():
        return venv
    if kit.dry:
        kit.say(f"  would create {venv} (Python {python}) and install {req.relative_to(REPO)}"
                + (" with the CUDA build of torch matching the driver" if cand["torch"] else ""))
        return None
    uv = kit.uv()
    if not Path(python).is_file() and kit.run([uv, "python", "install", python]) != 0:
        return None
    if kit.run([uv, "venv", "--allow-existing", "--python", python, str(venv)]) != 0:
        return None
    cmd = [uv, "pip", "install", "--python", str(venv_python(venv)), "-r", str(req)]
    if cand["torch"]:
        cmd += ["--torch-backend", "auto"]
    if kit.run(cmd) != 0:
        return None
    marker.write_text(key, encoding="utf-8")
    return venv


def gpu_used_mb() -> int | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return max(int(x) for x in out.split() if x.strip().isdigit())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class GpuPoll:
    def __init__(self, interval: float = 1.0) -> None:
        self.interval = interval
        self.base = gpu_used_mb()
        self.peak = self.base
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            v = gpu_used_mb()
            if v is not None and (self.peak is None or v > self.peak):
                self.peak = v

    def __enter__(self) -> GpuPoll:
        if self.base is not None:
            self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()

    def result(self) -> dict[str, Any]:
        if self.base is None or self.peak is None:
            return {"gpu": None}
        return {"gpu_used_before_mb": self.base, "gpu_peak_mb": self.peak, "gpu_peak_delta_mb": self.peak - self.base}


# --------------------------------------------------------------------------- per candidate


def reader_cmd(venv: Path, cand: dict[str, Any], models: Path) -> list[str]:
    cmd = [str(venv_python(venv)), str(READERS / cand["reader"] / "reader.py"), "--device", cand["device"],
           "--models-dir", str(models)]
    if cand.get("variant"):
        cmd += ["--variant", cand["variant"]]
    return cmd


def score(kit: Kit, cand: str, preds: Path, datasets: list[str], private_dir: Path | None,
          page_list: Path, out: Path) -> int:
    cmd = [sys.executable, str(REPO / "eval" / "score.py"), "--predictions", str(preds), "--split", "dev",
           "--reader-name", cand, "--out", str(out), "--page-list", str(page_list)]
    for d in datasets:
        cmd += ["--dataset", d]
    if private_dir is not None:
        cmd += ["--private-dir", str(private_dir)]
    return kit.run(cmd, log=out / "score.log")


def save_gpu(path: Path, now: dict[str, Any]) -> None:
    """Keep the highest GPU use over all runs: a resumed run may read few pages, or none."""
    before = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if (before.get("gpu_peak_delta_mb") or 0) > (now.get("gpu_peak_delta_mb") or 0):
        now = before | {"wall_seconds_this_run": now.get("wall_seconds_this_run")}
    path.write_text(json.dumps(now), encoding="utf-8")


def models_dir(kit: Kit, cand: dict[str, Any]) -> Path:
    """Candidates with the same ``models`` value share one folder, so shared weights are stored once."""
    return kit.work / "models" / str(cand.get("models") or cand["name"])


def freeze(kit: Kit, venv: Path, out: Path) -> None:
    out.write_text(subprocess.run([kit.uv(), "pip", "freeze", "--python", str(venv_python(venv))], capture_output=True,
                                  text=True, env=kit.env).stdout, encoding="utf-8")


def run_candidate(kit: Kit, cand: dict[str, Any], a: argparse.Namespace, pages_files: dict[str, Path],
                  n_pages: dict[str, int], datasets: list[str]) -> dict[str, Any]:
    name = cand["name"]
    run_dir = kit.work / "runs" / name
    which = "full" if a.full else ("subset" if a.subset else cand["pages"])
    est = cand["estimate"]
    hours = n_pages[which] * est["seconds_per_page"] / 3600
    kit.say(f"\n== {name} ({cand['path']} path, {which}: {n_pages[which]} pages, device {cand['device']}) ==")
    kit.say(f"  weights: {cand['weights']}")
    kit.say(f"  estimate: {est['seconds_per_page']} s/page -> ~{hours:.1f} h, download ~{est['download_mb']} MB, "
            f"RAM ~{est['ram_gb']} GB, VRAM ~{est['vram_gb']} GB")
    if a.dry_run:
        ensure_env(kit, cand, kit.python)
        return {"name": name, "status": "dry run", "hours": hours}
    venv = ensure_env(kit, cand, kit.python)
    if venv is None:
        return {"name": name, "status": "FAILED: environment install"}
    run_dir.mkdir(parents=True, exist_ok=True)
    freeze(kit, venv, run_dir / "environment.txt")
    models = models_dir(kit, cand)
    if kit.run(reader_cmd(venv, cand, models) + ["--fetch-only"], log=run_dir / "fetch.log") != 0:
        return {"name": name, "status": "FAILED: weights download or load (see fetch.log)"}
    offline = dict(kit.env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    preds = run_dir / "predictions"
    base = reader_cmd(venv, cand, models) + ["--pages", str(pages_files[which]), "--out", str(preds)]
    kit.say("  self-test on the first page")
    if kit.run(base + ["--limit", "1"], env=offline, log=run_dir / "reader.log") != 0:
        return {"name": name, "status": "FAILED: first page (see reader.log; IRIS_READER_TRACEBACK=1 for details)"}
    t0 = time.time()
    with GpuPoll() as gp:
        rc = kit.run(base, env=offline, log=run_dir / "reader.log")
    save_gpu(run_dir / "gpu.json", gp.result() | {"wall_seconds_this_run": time.time() - t0})
    priv = a.private_dir
    s_rc = 0
    for label in sorted({which, "subset"}):
        s_rc |= score(kit, name, preds, datasets, priv, pages_files[label], run_dir / f"score-{label}")
    if rc == 0 and s_rc == 0:
        status = "ok"
    else:
        status = "some pages failed" if rc == 3 else f"FAILED (reader {rc}, score {s_rc})"
    return {"name": name, "status": status, "pages": which}


# --------------------------------------------------------------------------- smoke test


def _fmt(v: Any, pct: bool = False, digits: int = 1) -> str:
    if v is None:
        return "-"
    return f"{100 * v:.{digits}f}%" if pct else f"{v:.{digits}f}"


def smoke_candidate(kit: Kit, cand: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    """Install, fetch and read the smoke page twice; write ``<work>/smoke/<name>/smoke.json``."""
    name = cand["name"]
    run_dir = kit.work / "smoke" / name
    kit.say(f"\n== smoke test: {name} (device {cand['device']}) ==")
    if run_dir.is_dir():
        shutil.rmtree(run_dir)  # only this candidate's previous smoke test
    run_dir.mkdir(parents=True)
    r: dict[str, Any] = {"name": name, "device": cand["device"], "page": "/".join(SMOKE_PAGE), "installed": False,
                         "models_hashed": False, "gpu_used": False, "status": "FAILED: environment install"}

    def done(status: str) -> dict[str, Any]:
        r["status"] = status
        (run_dir / "smoke.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        kit.say(f"  {name}: {status}")
        return r

    venv = ensure_env(kit, cand, kit.python)
    if venv is None:
        return done("FAILED: environment install")
    r["installed"] = True
    freeze(kit, venv, run_dir / "environment.txt")
    base = reader_cmd(venv, cand, models_dir(kit, cand))
    env = dict(kit.env, IRIS_READER_TRACEBACK="1")  # the page is public, so full errors may go to the log
    t0 = time.time()
    if kit.run(base + ["--fetch-only"], env=env, log=run_dir / "fetch.log") != 0:
        return done("FAILED: weights download or load (see fetch.log)")
    r["fetch_and_load_seconds"] = round(time.time() - t0, 1)
    pages = run_dir / "pages.jsonl"
    write_jsonl(pages, [page, page])  # read twice: the prediction keeps the time of the second, warm, read
    preds = run_dir / "predictions"
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with GpuPoll(0.2) as gp:
        rc = kit.run(base + ["--pages", str(pages), "--out", str(preds)], env=env, log=run_dir / "reader.log")
    doc = preds / page["dataset"] / f"{page['key']}.json"
    if rc != 0 or not doc.is_file():
        return done(f"FAILED: page not read (exit {rc}, see reader.log)")
    meta = json.loads((preds / "reader.json").read_text(encoding="utf-8"))
    d = json.loads(doc.read_text(encoding="utf-8"))
    warm = float(d["source"]["timings"]["totalSeconds"])
    files = [f for m in meta["models"] for f in (m.get("files") or [m])]
    torch_peak = meta.get("peakGpuMemoryBytes")
    r |= {"models_hashed": bool(files) and all(f.get("sha256") for f in files),
          "model_bytes": sum(int(m.get("sizeBytes") or 0) for m in meta["models"]),
          "load_seconds": round(meta["load_seconds_this_run"], 2),
          "seconds_first_read": round(meta["read_seconds_this_run"] - warm, 2), "seconds_warm_read": round(warm, 2),
          "new_tokens": meta.get("newTokens"), "peak_ram_mb": round((meta.get("peak_memory_bytes") or 0) / 1e6),
          "gpu_used": bool(torch_peak), "torch_peak_vram_mb": round(torch_peak / 1e6) if torch_peak else None,
          **gp.result(), "blocks": len(d["pages"][0]["blocks"])}
    parts = [b.get("lines") or b.get("table", {}).get("cells") or [] for b in d["pages"][0]["blocks"]]
    r["characters"] = sum(len(x["text"]) for part in parts for x in part)
    if not r["characters"]:
        return done("FAILED: the page was read but no text came out")
    out = run_dir / "score"
    if score(kit, name, preds, [page["dataset"]], None, pages, out) != 0:
        return done("read, but scoring failed (see score/score.log)")
    agg = json.loads((out / "results.json").read_text(encoding="utf-8"))["aggregates"].get("dev|ALL", {})
    r |= {"cer": agg.get("cer"), "teds": agg.get("teds")}
    return done("ok")


def smoke(kit: Kit, cands: list[dict[str, Any]], pages: list[dict[str, Any]]) -> int:
    page = next((p for p in pages if (p["dataset"], p["key"]) == SMOKE_PAGE), None)
    if page is None:
        print(f"the smoke page {'/'.join(SMOKE_PAGE)} is not in the dev data: prepare fatura first", file=sys.stderr)
        return 1
    ok = True
    for c in cands:
        try:
            ok &= smoke_candidate(kit, c, page)["status"] == "ok"
        except KeyboardInterrupt:
            kit.say("interrupted")
            return 130
        except Exception as exc:  # noqa: BLE001 - one candidate failing must not stop the others
            kit.say(f"  FAILED: {type(exc).__name__}: {exc}")
            ok = False
    kit.say("\n" + smoke_screen(kit.work, cands))
    return 0 if ok else 3


def smoke_screen(work: Path, cands: list[dict[str, Any]]) -> str:
    """The table of every candidate's latest smoke test."""
    def yes(v: Any) -> str:
        return "yes" if v else "no"

    rows = [f"{'candidate':30} {'install':>7} {'hashed':>6} {'GPU':>4} {'1st s':>7} {'warm s':>7} {'VRAM MB':>8} "
            f"{'torch MB':>8} {'RAM MB':>7} {'CER':>7} {'TEDS':>6}  status", "-" * 124]
    for c in cands:
        f = work / "smoke" / c["name"] / "smoke.json"
        if not f.is_file():
            rows.append(f"{c['name']:30} not tested")
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        vram = r.get("gpu_peak_delta_mb") if r["gpu_used"] else None
        rows.append(f"{r['name']:30} {yes(r['installed']):>7} {yes(r['models_hashed']):>6} {yes(r['gpu_used']):>4} "
                    f"{_fmt(r.get('seconds_first_read'), digits=2):>7} {_fmt(r.get('seconds_warm_read'), digits=2):>7} "
                    f"{_fmt(vram, digits=0):>8} {_fmt(r.get('torch_peak_vram_mb'), digits=0):>8} "
                    f"{_fmt(r.get('peak_ram_mb'), digits=0):>7} {_fmt(r.get('cer'), True):>7} "
                    f"{_fmt(r.get('teds'), digits=3):>6}  {r['status']}")
    rows.append(f"One public dev page ({'/'.join(SMOKE_PAGE)}): shows that a candidate runs, not how good it is. "
                "VRAM = rise of the whole GPU's use (nvidia-smi); torch = PyTorch's own peak.")
    return "\n".join(rows)


# --------------------------------------------------------------------------- summary and bundles


def summary_screen(work: Path, results: list[dict[str, Any]]) -> str:
    rows = [f"{'candidate':30} {'status':26} {'silent words':>12} {'CER':>7} {'TEDS':>6} {'s/page':>7} "
            f"{'RAM MB':>7} {'VRAM MB':>8}",
            "-" * 108]
    for r in results:
        name = r["name"]
        res = work / "runs" / name / "score-subset" / "results.json"
        agg: dict[str, Any] = {}
        if res.is_file():
            agg = json.loads(res.read_text(encoding="utf-8"))["aggregates"].get("dev|ALL", {})
        gpu: dict[str, Any] = {}
        g = work / "runs" / name / "gpu.json"
        if g.is_file():
            gpu = json.loads(g.read_text(encoding="utf-8"))
        mem = agg.get("peak_memory_bytes_max")
        rows.append(f"{name:30} {str(r['status'])[:26]:26} {_fmt(agg.get('silent_word_rate'), True):>12} "
                    f"{_fmt(agg.get('cer'), True):>7} {_fmt(agg.get('teds'), digits=3):>6} "
                    f"{_fmt(agg.get('seconds_per_page_mean'), digits=2):>7} "
                    f"{(str(round(mem / 1e6)) if mem else '-'):>7} {str(gpu.get('gpu_peak_delta_mb', '-')):>8}")
    rows.append("Numbers: subset pages, O4-clear datasets (dev|ALL); silent errors first (E7). "
                "Per-category tables: runs/<name>/score-*/summary.md")
    return "\n".join(rows)


def bundles(work: Path, results: list[dict[str, Any]], include_private: bool) -> list[Path]:
    today = date.today().isoformat()
    res_zip = work / f"bakeoff-results-{today}.zip"
    pred_zip = work / f"bakeoff-predictions-dev-{today}.zip"
    with zipfile.ZipFile(res_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("SUMMARY.txt", summary_screen(work, results))
        z.writestr("host.json", json.dumps({"platform": platform.platform(), "python": platform.python_version(),
                                            "gpu_mb_before": gpu_used_mb()}))
        for r in results:
            d = work / "runs" / r["name"]
            for rel in ("environment.txt", "gpu.json", "predictions/reader.json", "predictions/failures.jsonl",
                        "score-full/results.json", "score-full/summary.md", "score-subset/results.json",
                        "score-subset/summary.md"):
                if (d / rel).is_file():
                    z.write(d / rel, f"{r['name']}/{rel}")
    with zipfile.ZipFile(pred_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("NOTE.txt", "Predicted text of development pages. Never commit or publish (O4, O6, O7).")
        for r in results:
            preds = work / "runs" / r["name"] / "predictions"
            if not preds.is_dir():
                continue
            for f in preds.glob("*/*.json"):
                if f.parent.name == "private" and not include_private:
                    continue
                z.write(f, f"{r['name']}/{f.relative_to(preds).as_posix()}")
    return [res_zip, pred_zip]


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and estimates; change nothing")
    ap.add_argument("--only", default="", help="comma-separated candidate names (default: all)")
    ap.add_argument("--work", type=Path, default=REPO / "eval" / ".data" / "bakeoff",
                    help="working folder (default eval/.data/bakeoff, git-ignored)")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="evaluation data folder (default IRIS_EVAL_DATA or eval/.data)")
    ap.add_argument("--private-dir", type=Path, default=None, help="your own photos (OCR_PRIVATE_DATA)")
    ap.add_argument("--full", action="store_true", help="every candidate on every dev page")
    ap.add_argument("--subset", action="store_true", help="every candidate on the subset only")
    ap.add_argument("--python", default="3.13",
                    help="Python version for the reader environments (installed by uv), or an interpreter path")
    ap.add_argument("--smoke", action="store_true",
                    help="install and fetch every candidate and read one public dev page with it; no real run")
    ap.add_argument("--include-private-predictions", action="store_true",
                    help="put your own photos' predicted text into the predictions zip")
    ap.add_argument("--list", action="store_true", help="list the candidates and exit")
    a = ap.parse_args(argv)

    cands = json.loads((HERE / "candidates.json").read_text(encoding="utf-8"))["candidates"]
    if a.list:
        for c in cands:
            print(f"{c['name']:30} {c['path']:6} {c['device']:5} {c['pages']:7}")
        return 0
    if a.only:
        wanted = {s.strip() for s in a.only.split(",") if s.strip()}
        unknown = wanted - {c["name"] for c in cands}
        if unknown:
            print(f"unknown candidates: {sorted(unknown)}; use --list", file=sys.stderr)
            return 1
        cands = [c for c in cands if c["name"] in wanted]

    from iris_eval.preflight import require

    require(__file__, "rapidfuzz", "apted", "PIL")
    data_dir = (a.data_dir or Path(os.environ.get("IRIS_EVAL_DATA") or REPO / "eval" / ".data")).resolve()
    if a.private_dir is not None and not a.private_dir.is_dir():
        print("bakeoff: --private-dir does not exist", file=sys.stderr)
        return 1
    os.environ["IRIS_EVAL_DATA"] = str(data_dir)  # before Kit copies the environment for score.py
    kit = Kit(a.work.resolve(), a.dry_run, a.python)
    pages, datasets = dev_pages(data_dir, a.private_dir)
    if not pages:
        print("no dev pages found: fetch and prepare the datasets first (eval/README.md)", file=sys.stderr)
        return 1
    if a.smoke and not a.dry_run:
        return smoke(kit, cands, pages)
    sub = subset(pages)
    pages_files = {"full": kit.work / "pages-full.jsonl", "subset": kit.work / "pages-subset.jsonl"}
    n_pages = {"full": len(pages), "subset": len(sub)}
    if not a.dry_run:
        write_jsonl(pages_files["full"], pages)
        write_jsonl(pages_files["subset"], sub)
    kit.say(f"bake-off: {len(cands)} candidates; dev pages {len(pages)} (subset {len(sub)}, rule {SUBSET_RULE}); "
            f"work folder {kit.work}" + ("  [DRY RUN: nothing installed, downloaded or written]" if a.dry_run else ""))
    gpu_note = "nvidia-smi found" if shutil.which("nvidia-smi") else "nvidia-smi not found (CUDA readers will fail)"
    kit.say(f"GPU: {gpu_note}")
    results = []
    for c in cands:
        try:
            results.append(run_candidate(kit, c, a, pages_files, n_pages, datasets))
        except KeyboardInterrupt:
            kit.say("interrupted: run the same command again to continue where it stopped")
            return 130
        except Exception as exc:  # noqa: BLE001 - one candidate failing must not stop the others
            kit.say(f"  FAILED: {type(exc).__name__}: {exc}")
            results.append({"name": c["name"], "status": f"FAILED: {type(exc).__name__}"})
    if a.dry_run:
        total = sum(r.get("hours", 0) for r in results)
        kit.say(f"\nDRY RUN total estimate: ~{total:.1f} h of reading (plus installs and downloads). "
                "Nothing was changed.")
        return 0
    screen = summary_screen(kit.work, results)
    kit.say("\n" + screen)
    for z in bundles(kit.work, results, a.include_private_predictions):
        kit.say(f"wrote {z}")
    kit.say("Send both zip files to the orchestrator. Never commit or publish them.")
    return 0 if all(r["status"] == "ok" for r in results) else 3


if __name__ == "__main__":
    raise SystemExit(main())
