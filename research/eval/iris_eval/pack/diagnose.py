"""``fetch_pack.py --diagnose <dataset>``: what an archive looks like, without its content.

For each archive source of a dataset it prints:

- the figshare file list (names and sizes) when the source is a figshare item;
- what the host answered to a one-byte range request (status, ``Content-Range``,
  ``Accept-Ranges``, whether there is an ETag) and whether that counts as honouring ranges;
- from the archive directory: entry counts, compression methods by number and name (and the real
  method inside WinZip AES), encryption, ZIP64 records and extra fields, members beyond 4 GB,
  offsets stored modulo 2**32, bytes before the archive, a single wrapping folder;
- a check of a few local file headers (first, last and highest offset): 30 bytes plus the name;
- the folder layout: folders to three levels, file counts per extension, first names per folder;
- what the planner makes of it: pages per category (and groups), or the message it stops with.

Only directory records, local headers and the figshare listing are read, never member data. It
writes nothing (no lock, no split, no data) and needs no archive password.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..splits import GROUPED_RULE
from .fetch import gate
from .lock import Lock, LockError
from .planners import PLANNERS, layout_summary
from .remote import FetchError, probe
from .sources import ARCHIVE_KINDS, Context, DryRun
from .zipread import FOUR_GB, ZipError


def _mb(n: int | None) -> str:
    if n is None:
        return "unknown size"
    return f"{n / 1e6:,.1f} MB" if n < 1e9 else f"{n / 1e9:,.2f} GB"


def diagnose(manifest: dict[str, Any], *, data_root: Path, lock_dir: Path, accept_eval_only: bool = False,
             max_whole_bytes: int = 2 * 10**9, log: Callable[[str], None] = print) -> int:
    """Print the diagnosis; returns the number of problems found (0 = the planner would run)."""
    gate(manifest, accept_eval_only)
    ds = manifest["id"]
    lock_path = lock_dir / f"{ds}.lock.json"
    try:
        lock = Lock(lock_path, ds, update=True)  # compared with, never saved
    except LockError as exc:
        log(f"{ds}: lock: {exc}")
        lock = Lock(Path(tempfile.gettempdir()) / f"iris-diagnose-{ds}.lock.json", ds, update=True)
    ctx = Context(manifest, data_root / "raw" / ds, lock, max_whole_bytes, log, dry_run=True)
    problems = 0
    log(f"== diagnose {ds} (reads archive directories only; writes nothing)")
    try:
        for s in manifest["pack"]["sources"]:
            name = s["name"]
            if s["kind"] not in ARCHIVE_KINDS:
                where = s.get("url") or s.get("base_url") or ""
                log(f"source {name!r}: {s['kind']} from {where.split('/')[2] if '//' in where else where}; "
                    "not an archive, nothing to diagnose")
                continue
            problems += _archive(ctx, s, log)
        log("planner:")
        try:
            pages = PLANNERS[manifest["pack"]["planner"]](ctx)
            cats: dict[str, int] = {}
            for p in pages:
                cats[p.category] = cats.get(p.category, 0) + 1
            groups = len({p.group for p in pages}) if manifest["split"]["rule"] == GROUPED_RULE else None
            log(f"  OK: {len(pages)} pages (" + ", ".join(f"{c} {n}" for c, n in sorted(cats.items())) + ")"
                + (f", {groups} groups" if groups is not None else ""))
            if pages:
                log(f"  first page: id {pages[0].id!r}, files: "
                    + ", ".join(f"{f.role}={f.member or f.rel}" for f in pages[0].files))
        except DryRun as exc:
            log(f"  needs an index file before it can list pages ({exc}); run the fetch itself")
        except (FetchError, LockError) as exc:
            problems += 1
            log(f"  stopped: {exc}")
    finally:
        ctx.close()
    log(f"== {ds}: {'no problem found' if not problems else f'{problems} problem(s); report this output'}")
    return problems


def _archive(ctx: Context, s: dict[str, Any], log: Callable[[str], None]) -> int:
    name = s["name"]
    log(f"source {name!r} ({s['kind']}, access {s.get('access', 'range')}):")
    try:
        url = ctx.archive_url(name)
    except (FetchError, LockError) as exc:
        for f in ctx.figshare_files.get(name, []):
            log(f"  figshare file: {f.get('name')!r} {_mb(f.get('size'))}")
        log(f"  cannot resolve the archive: {exc}")
        return 1
    for f in ctx.figshare_files.get(name, []):
        log(f"  figshare file: {f.get('name')!r} {_mb(f.get('size'))}")
    pr = probe(url)
    if "error" in pr:
        log(f"  host {pr.get('host')}: not reachable ({pr['error']})")
        return 1
    honoured = pr["honoured"]
    log(f"  host {pr['host']} (answer from {pr['final_host']}): range request bytes=0-0 -> {pr['status']}, "
        f"Content-Range {pr['content_range']!r}, Accept-Ranges {pr['accept_ranges']!r}, "
        f"ETag {'yes' if pr['etag'] else 'none'}, Content-Length {pr['content_length']}")
    log(f"  range requests: {'honoured' if honoured else 'NOT honoured (' + pr['why'] + ')'}")
    try:
        arc = ctx.zip(name)
    except DryRun:
        log("  the directory can only be read after a whole download (host ignores ranges); "
            "not done in --diagnose")
        return 1
    except (FetchError, LockError, ZipError) as exc:
        log(f"  cannot read the archive directory: {exc}")
        return 1
    d = arc.describe()
    log(f"  archive {_mb(d['archive_bytes'])} ({d['archive_bytes']} bytes): {d['entries']} entries, "
        f"{d['files']} files, {d['folders']} folders")
    log("  compression methods: " + "; ".join(f"{k}: {v}" for k, v in d["methods"].items()))
    log("  encryption: " + "; ".join(f"{k}: {v}" for k, v in d["encryption"].items()))
    z = d["zip64_extra_fields"]
    log(f"  ZIP64: end record {'yes' if d['zip64_record'] else 'no'}, locator "
        f"{'yes' if d['zip64_locator'] else 'no'}; extra fields: sizes {z['file_size']}/{z['compress_size']}, "
        f"offsets {z['header_offset']}; members beyond 4 GB: {d['members_beyond_4gb']}"
        + (" (estimated)" if d["offsets_wrapped"] else ""))
    if d["offsets_wrapped"]:
        log("  offsets: archive is over 4 GB WITHOUT ZIP64, so member offsets are stored modulo 2**32; "
            "each member's real offset is found by checking its local header")
    if d["prepended_bytes"]:
        log(f"  {d['prepended_bytes']} bytes before the archive (offsets shifted)")
    log(f"  names: {d['utf8_names']} flagged UTF-8; data descriptors: {d['data_descriptors']}")
    for note in d["notes"]:
        if "modulo" not in note and "bytes before the archive" not in note:  # already said above
            log(f"  note: {note}")
    files = [e for e in arc.infolist() if not e.is_dir()]
    if files:
        picks = {files[0].index: files[0], files[-1].index: files[-1]}
        far = max(files, key=lambda e: e.header_offset)
        picks[far.index] = far
        bad = 0
        for e in picks.values():
            try:
                off, start, _, _ = arc.locate(e, prefetch_member=False)
                log(f"  local header ok: entry {e.index} at offset {off}"
                    + (" (beyond 4 GB)" if off >= FOUR_GB else ""))
            except (ZipError, FetchError) as exc:
                bad += 1
                log(f"  local header check failed: {exc}")
        if bad:
            return 1
    names = ctx.names(name)
    wrap = ctx.prefix.get(name)
    log("  wrapping folder: " + (repr(wrap) + " (planners see names without it)" if wrap else "none"))
    log("  layout" + (f" inside {wrap!r}" if wrap else "")
        + " (folders to 3 levels; files per extension; first names):")
    for line in layout_summary(names, max_folders=60):
        log("  " + line)
    return 0
