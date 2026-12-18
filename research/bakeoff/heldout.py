"""Score the bake-off finalists on the held-out pages (WO-002): a reporting run, done once (E2).

On the owner's Windows PC, from the repository folder, after the orchestrator has approved the finalists:

    py -3.14 research\\bakeoff\\heldout.py --heldout-scoring-run --only <finalists> --private-dir D:\\IRIS-private

It uses the environments, weights and readers of ``bakeoff.py``, unchanged: nothing is chosen or
tuned here. It reads every held-out page with each finalist named in ``--only``, scores them, and
writes to ``<work>/heldout`` (git-ignored). Already-read pages are skipped, so an interrupted run
continues with the same command. ``--dry-run`` prints the plan and changes nothing.

Held-out pages, and text read from them, are never opened by an agent. The zip to send to the
orchestrator (``<work>/heldout-results-<date>.zip``) therefore has totals per category and dataset
only: no page IDs and no text. The screen shows the same totals.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bakeoff as kitlib  # noqa: E402

FLAG = "--heldout-scoring-run"
NOTE = ("Text read from held-out pages, and their page-by-page scores. No agent opens this folder "
        "(docs/WORKFLOW.md); send only the heldout-results zip. Never commit or publish it.\n")


def heldout_pages(data_dir: Path, private_dir: Path | None) -> tuple[list[dict[str, Any]], list[str]]:
    """Every held-out page (path and IDs; no page is opened), and the prepared datasets."""
    os.environ["IRIS_EVAL_DATA"] = str(data_dir)
    from iris_eval.score import collect_entries

    datasets = sorted(p.stem for p in (data_dir / "index").glob("*.jsonl"))
    entries = collect_entries(datasets, private_dir is not None, "heldout", None, private_dir)
    return [{"dataset": e.dataset, "key": e.key, "category": e.category, "image": str(Path(e.image).resolve())}
            for e in entries], datasets


def score_cmd(name: str, preds: Path, datasets: list[str], private_dir: Path | None, out: Path) -> list[str]:
    cmd = [sys.executable, str(kitlib.REPO / "eval" / "score.py"), "--predictions", str(preds), "--split", "heldout",
           FLAG, "--reader-name", name, "--out", str(out)]
    for d in datasets:
        cmd += ["--dataset", d]
    if private_dir is not None:
        cmd += ["--private-dir", str(private_dir)]
    return cmd


def run_finalist(kit: kitlib.Kit, cand: dict[str, Any], pages: Path, datasets: list[str],
                 private_dir: Path | None) -> str:
    name, run_dir = cand["name"], kit.work / "heldout" / cand["name"]
    kit.say(f"\n== held-out: {name} ({cand['path']} path, device {cand['device']}) ==")
    venv = kitlib.ensure_env(kit, cand, kit.python)
    if venv is None:
        return "FAILED: environment install"
    run_dir.mkdir(parents=True, exist_ok=True)
    kitlib.freeze(kit, venv, run_dir / "environment.txt")
    base = kitlib.reader_cmd(venv, cand, kitlib.models_dir(kit, cand))
    if kit.run([*base, "--fetch-only"], log=run_dir / "fetch.log") != 0:
        return "FAILED: weights download or load (see fetch.log)"
    preds = run_dir / "predictions"
    t0 = time.time()
    with kitlib.GpuPoll() as gp:
        rc = kit.run([*base, "--pages", str(pages), "--out", str(preds)], log=run_dir / "reader.log",
                     env=dict(kit.env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"))
    kitlib.save_gpu(run_dir / "gpu.json", gp.result() | {"wall_seconds_this_run": time.time() - t0})
    if rc not in (0, 3):  # 3: some pages failed; they are scored as missing
        return f"FAILED: reader (exit {rc}, see reader.log)"
    if kit.run(score_cmd(name, preds, datasets, private_dir, run_dir / "score"), log=run_dir / "score.log") != 0:
        return "FAILED: scoring (see score.log)"
    return "ok" if rc == 0 else "some pages failed"


def results_zip(work: Path, status: dict[str, str]) -> Path:
    """Totals only: per-page records (page IDs) and predicted text stay in ``<work>/heldout``."""
    out = work / f"heldout-results-{date.today().isoformat()}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("status.json", json.dumps(status, indent=1))
        for name in status:
            d = work / "heldout" / name
            results = d / "score" / "results.json"
            if results.is_file():
                r = json.loads(results.read_text(encoding="utf-8"))
                totals = {k: r[k] for k in ("schema", "run", "aggregates")}
                z.writestr(f"{name}/totals.json", json.dumps(totals, indent=1))
            for rel in ("score/summary.md", "environment.txt", "gpu.json", "predictions/reader.json"):
                if (d / rel).is_file():
                    z.write(d / rel, f"{name}/{Path(rel).name}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(FLAG, action="store_true", dest="heldout_ok",
                    help="required: held-out pages are read for a reporting run only, after the finalists are fixed")
    ap.add_argument("--only", required=True, help="the finalists, comma-separated names from candidates.json")
    ap.add_argument("--private-dir", type=Path, default=None, help="your own photos (OCR_PRIVATE_DATA)")
    ap.add_argument("--work", type=Path, default=kitlib.REPO / "eval" / ".data" / "bakeoff")
    ap.add_argument("--data-dir", type=Path, default=None, help="default IRIS_EVAL_DATA or eval/.data")
    ap.add_argument("--python", default="3.13", help="Python version for the reader environments")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and estimates; change nothing")
    a = ap.parse_args(argv)
    if not a.heldout_ok and not a.dry_run:
        print(f"refusing to read held-out pages without {FLAG} (E2: held-out is for reporting only)", file=sys.stderr)
        return 2
    by_name = {c["name"]: c for c in
               json.loads((kitlib.HERE / "candidates.json").read_text(encoding="utf-8"))["candidates"]}
    wanted = [s.strip() for s in a.only.split(",") if s.strip()]
    unknown = [n for n in wanted if n not in by_name]
    if unknown or not wanted:
        print(f"unknown candidates: {unknown}; see bakeoff.py --list", file=sys.stderr)
        return 1
    if a.private_dir is not None and not a.private_dir.is_dir():
        print("heldout: --private-dir does not exist", file=sys.stderr)
        return 1

    from iris_eval.preflight import require

    require(__file__, "rapidfuzz", "apted", "PIL")
    data_dir = (a.data_dir or Path(os.environ.get("IRIS_EVAL_DATA") or kitlib.REPO / "eval" / ".data")).resolve()
    os.environ["IRIS_EVAL_DATA"] = str(data_dir)  # before Kit copies the environment for score.py
    kit = kitlib.Kit(a.work.resolve(), a.dry_run, a.python)
    pages, datasets = heldout_pages(data_dir, a.private_dir)
    if not pages:
        print("no held-out pages found: fetch and prepare the datasets first (eval/README.md)", file=sys.stderr)
        return 1
    kit.say(f"held-out reporting run: {len(pages)} pages, {len(wanted)} finalists"
            + ("  [DRY RUN: nothing is read or written]" if a.dry_run else ""))
    if a.dry_run:
        for n in wanted:
            s = by_name[n]["estimate"]["seconds_per_page"]
            kit.say(f"  {n}: {s} s/page -> ~{len(pages) * s / 3600:.1f} h")
        return 0
    folder = kit.work / "heldout"
    kitlib.write_jsonl(folder / "pages.jsonl", pages)
    (folder / "NOTE.txt").write_text(NOTE, encoding="utf-8")
    status: dict[str, str] = {}
    for n in wanted:
        try:
            status[n] = run_finalist(kit, by_name[n], folder / "pages.jsonl", datasets, a.private_dir)
        except KeyboardInterrupt:
            kit.say("interrupted: run the same command again to continue where it stopped")
            return 130
        except Exception as exc:  # noqa: BLE001 - one finalist failing must not stop the others
            status[n] = f"FAILED: {type(exc).__name__}"
        kit.say(f"  {n}: {status[n]}")
        summary = folder / n / "score" / "summary.md"
        if summary.is_file():
            print(summary.read_text(encoding="utf-8"))
    kit.say(f"wrote {results_zip(kit.work, status)}: send this file only, never the heldout folder")
    return 0 if all(s == "ok" for s in status.values()) else 3


if __name__ == "__main__":
    raise SystemExit(main())
