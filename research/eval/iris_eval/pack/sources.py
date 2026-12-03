"""Opening a manifest's ``pack.sources`` and writing the files a page needs.

Source kinds (``kind`` in the manifest):

- ``file``: one file downloaded whole (``url``, ``dest``; optional pinned ``sha256``/``md5``/``bytes``).
- ``zip``: an archive, read with ``zipread`` (ZIP64, archives over 4 GB without ZIP64, Deflate64,
  WinZip AES; see there). ``access: "range"`` (default) reads the central directory and the chosen
  members with HTTP range requests; ``access: "whole"`` downloads the archive once (small archives,
  or hosts without range support) and reads members locally. A range source may fall back to a
  whole download when the server ignores ``Range``, but only up to ``whole_max_bytes`` (and the
  run's ``--max-whole-gb``); otherwise the run stops and says why. An archive whose publisher
  protects it with a password (``password_required``) is opened with a password the person
  running the fetch supplies at run time (``--archive-password`` or the source's ``password_env``
  variable); passwords are never stored in the repository (ZipCrypto and WinZip AES).
- ``url-files``: individual files under ``base_url`` (one request per page file).
- ``figshare-zip``: a ``zip`` whose URL is resolved from the figshare API (``article``, a
  ``file_regex`` that must match exactly one file); the resolved file id, size and md5 are
  recorded in the lock.

Members are written to ``raw/<dataset>/<source name>/<member path>`` (see ``safepath``).

**One wrapping folder.** When every member of an archive sits under one top-level folder (e.g.
``TabRecSet (CurveTabSet)/...``), planners see the names with that folder removed (``names``,
``infolist``); ``member_ref`` maps a name back to the full member name, so storage paths and lock
entries are those of the full name, as before.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

from .lock import Lock, sha256_file
from .remote import FetchError, RangeNotSupported, RemoteFile, download, get_json
from .safepath import as_path, safe_relpath, storage_rel
from .zipread import UnsupportedMethod, WrongPassword, ZipArchive, ZipEntry, ZipError

FIGSHARE_API = "https://api.figshare.com/v2"
KINDS = ("file", "zip", "url-files", "figshare-zip")
ARCHIVE_KINDS = ("zip", "figshare-zip")


class DryRun(FetchError):
    """Raised under ``--diagnose`` when a planner would need to fetch a file."""


def is_junk(name: str) -> bool:
    p = PurePosixPath(name)
    return "__MACOSX" in p.parts or p.name.startswith("._") or p.name == ".DS_Store"


def wrapping_folder(names: list[str]) -> str | None:
    """The single top-level folder every (non-junk) member sits under, if there is one."""
    tops: set[str] = set()
    deeper = False
    for n in names:
        if is_junk(n):
            continue
        head, sep, rest = n.partition("/")
        if not sep:
            return None  # a file at the top level
        tops.add(head)
        deeper = deeper or bool(rest)
        if len(tops) > 1:
            return None
    return next(iter(tops)) if len(tops) == 1 and deeper else None


@dataclass(frozen=True)
class FileRef:
    """One file a page needs: ``member`` of ``source`` (None for a whole-file source)."""

    source: str
    member: str | None
    rel: str
    role: str


class Context:
    """What a planner may use: archive directories, small index files, and the fetch itself."""

    def __init__(self, manifest: dict[str, Any], raw: Path, lock: Lock, max_whole_bytes: int,
                 log: Callable[[str], None] = print, passwords: dict[str, str] | None = None,
                 dry_run: bool = False) -> None:
        self.manifest = manifest
        self.dataset = manifest["id"]
        self.pack: dict[str, Any] = manifest["pack"]
        self.raw = raw
        self.lock = lock
        self.max_whole_bytes = max_whole_bytes
        self.log = log
        self.passwords = passwords or {}  # source name -> archive password, given at run time
        self.dry_run = dry_run  # --diagnose: list and plan, never fetch a file
        self._sources = {s["name"]: s for s in self.pack["sources"]}
        self._zips: dict[str, ZipArchive] = {}
        self._remotes: dict[str, RemoteFile] = {}
        self._handles: list[IO[bytes]] = []
        self.prefix: dict[str, str] = {}  # source -> wrapping folder removed from names
        self._full: dict[str, dict[str, str]] = {}  # source -> name seen by planners -> member name
        self.figshare_files: dict[str, list[dict[str, Any]]] = {}
        self.whole_bytes = 0
        self.member_bytes = 0
        self.fetched_files = 0
        self.reused_files = 0

    # bookkeeping
    @property
    def bytes_downloaded(self) -> int:
        return self.whole_bytes + sum(r.bytes_fetched for r in self._remotes.values())

    def source(self, name: str) -> dict[str, Any]:
        if name not in self._sources:
            raise FetchError(f"{self.dataset}: manifest has no source {name!r}")
        src: dict[str, Any] = self._sources[name]
        return src

    def close(self) -> None:
        for h in self._handles:
            h.close()
        self._handles.clear()
        self._zips.clear()

    # whole files
    def _whole(self, name: str, url: str, dest_rel: str, pins: dict[str, Any]) -> Path:
        path = as_path(self.raw, dest_rel)
        if self.lock.matches(dest_rel, path):
            self.reused_files += 1
            return path
        if path.is_file() and self.lock.entry(dest_rel) is None and _pins_ok(path, pins):
            self.lock.record(dest_rel, path.stat().st_size, sha256_file(path))
            self.reused_files += 1
            return path
        if self.dry_run:
            raise DryRun(f"{self.dataset}: {dest_rel} would be downloaded (never in --diagnose)")
        self.log(f"{self.dataset}: downloading {dest_rel} from {urllib.parse.urlparse(url).netloc}")
        got = download(url, path, progress=self.log)
        self.whole_bytes += got["bytes"]
        self.fetched_files += 1
        problems = _pin_problems(got, pins)
        if problems:
            bad = path.with_name(path.name + ".rejected")
            path.replace(bad)
            raise FetchError(f"{self.dataset}/{dest_rel}: checksum failed: {'; '.join(problems)} (kept as {bad.name})")
        self.lock.record(dest_rel, got["bytes"], got["sha256"])
        return path

    def file_path(self, name: str) -> Path:
        s = self.source(name)
        if s["kind"] != "file":
            raise FetchError(f"{self.dataset}: source {name!r} is not a whole file")
        return self._whole(name, s["url"], s["dest"], s)

    # archives
    def _open_local(self, name: str, path: Path) -> ZipArchive:
        f = path.open("rb")
        self._handles.append(f)
        try:
            return ZipArchive(f)
        except ZipError as exc:
            raise FetchError(f"{self.dataset}: {name}: {exc}. Run --diagnose {self.dataset} and report its "
                             "output to the orchestrator.") from exc

    def remote(self, name: str) -> RemoteFile | None:
        return self._remotes.get(name)

    def archive_url(self, name: str) -> str:
        s = self.source(name)
        if s["kind"] not in ARCHIVE_KINDS:
            raise FetchError(f"{self.dataset}: source {name!r} is not an archive")
        url: str | None = self._resolve_figshare(name, s) if s["kind"] == "figshare-zip" else s.get("url")
        if not url:
            raise FetchError(f"{self.dataset}: source {name!r} has no URL")
        return url

    def zip(self, name: str) -> ZipArchive:
        if name in self._zips:
            return self._zips[name]
        s = self.source(name)
        url = self.archive_url(name)
        dest = s.get("dest") or f"{name}.zip"
        if s.get("access", "range") == "whole":
            z = self._open_local(name, self._whole(name, url, dest, s))
        else:
            try:
                rf = RemoteFile(url)
            except RangeNotSupported as exc:
                cap = min(int(s.get("whole_max_bytes") or 0), self.max_whole_bytes)
                if exc.total is not None and exc.total <= cap:
                    self.log(f"{self.dataset}: {name}: server ignores range requests ({exc.why}); downloading "
                             f"the whole archive ({exc.total / 1e6:.0f} MB) instead")
                    z = self._open_local(name, self._whole(name, url, dest, s))
                    self._zips[name] = z
                    return z
                size = f"{exc.total / 1e9:.1f} GB" if exc.total else "unknown size"
                raise FetchError(
                    f"{self.dataset}: {name}: the server does not support range requests ({exc.why}) and the whole "
                    f"archive ({size}) is over the limit for a whole download ({cap / 1e9:.1f} GB); not "
                    "downloading. Report this to the orchestrator."
                ) from exc
            if s.get("bytes") is not None and rf.size != int(s["bytes"]):
                raise FetchError(f"{self.dataset}: {name}: remote archive is {rf.size} bytes, "
                                 f"manifest pins {s['bytes']}")
            self.lock.check_source(name, {"url": url, "bytes": rf.size, "etag": rf.etag,
                                          "last_modified": rf.last_modified, "access": "range"})
            self._remotes[name] = rf
            # The end-of-archive records (including ZIP64) sit in the last 64 KiB.
            rf.prefetch(rf.size - (1 << 16) - 22, (1 << 16) + 22)
            try:
                z = ZipArchive(rf, rf.size, prefetch=rf.prefetch)
            except ZipError as exc:
                raise FetchError(f"{self.dataset}: {name}: {exc}. Run --diagnose {self.dataset} and report its "
                                 "output to the orchestrator.") from exc
        self._zips[name] = z
        return z

    def _resolve_figshare(self, name: str, s: dict[str, Any]) -> str:
        api = s.get("api") or FIGSHARE_API
        item = get_json(f"{api}/articles/{s['article']}")
        files = item.get("files") or []
        self.figshare_files[name] = files
        pat = re.compile(s["file_regex"])
        hits = [f for f in files if pat.search(str(f.get("name", "")))]
        if len(hits) != 1:
            listing = "; ".join(f"{f.get('name')} ({int(f.get('size') or 0) / 1e9:.2f} GB)" for f in files)
            raise FetchError(
                f"{self.dataset}: {name}: figshare item {s['article']} has {len(hits)} files matching "
                f"{s['file_regex']!r} (need exactly 1). Files: {listing}. Report this to the orchestrator."
            )
        f = hits[0]
        self.lock.check_source(name, {"figshare_article": s["article"], "figshare_version": item.get("version"),
                                      "figshare_file_id": f.get("id"), "file_name": f.get("name"),
                                      "bytes": f.get("size"), "md5": f.get("computed_md5") or f.get("supplied_md5")})
        url: str = f["download_url"]
        return url

    def _members(self, name: str) -> dict[str, str]:
        """Names as planners see them (wrapping folder removed) -> full member names (files only)."""
        if name not in self._full:
            all_names = [e.filename for e in self.zip(name).infolist()]
            top = wrapping_folder(all_names)
            cut = 0
            if top is not None:
                self.prefix[name] = top
                cut = len(top) + 1
                self.log(f"{self.dataset}: {name}: every member is under one folder; planning without it")
            self._full[name] = {n[cut:]: n for n in all_names
                                if not n.endswith("/") and (top is None or n.startswith(top + "/"))}
        return self._full[name]

    def infolist(self, name: str) -> list[ZipEntry]:
        """Files (no folders), named as planners see them (see ``names``)."""
        seen_as = {full: short for short, full in self._members(name).items()}
        return [dataclasses.replace(e, filename=seen_as[e.filename]) for e in self.zip(name).infolist()
                if e.filename in seen_as]

    def names(self, name: str) -> list[str]:
        return list(self._members(name))

    def full_name(self, source: str, member: str) -> str:
        if self.source(source)["kind"] in ARCHIVE_KINDS:
            return self._members(source).get(member, member)
        return member

    def _extract(self, name: str, member: str, path: Path) -> None:
        s = self.source(name)
        z = self.zip(name)
        try:
            info = z.getinfo(member)
        except KeyError as exc:
            raise FetchError(f"{self.dataset}: {member}: not in the archive") from exc
        pw = self.passwords.get(name)
        pwd = pw.encode("utf-8") if pw else None
        if s.get("password_required") and pwd is None:
            raise FetchError(f"{self.dataset}: {name}: archive password not given")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        try:
            with tmp.open("wb") as dst:
                z.extract_to(info, dst, pwd)
        except UnsupportedMethod as exc:
            tmp.unlink(missing_ok=True)
            raise FetchError(f"{self.dataset}: {exc}. Run --diagnose {self.dataset} and report its output to "
                             "the orchestrator.") from exc
        except WrongPassword as exc:
            tmp.unlink(missing_ok=True)
            raise FetchError(f"{self.dataset}: {member}: could not read member ({exc}); check the archive "
                             "password") from exc
        except RangeNotSupported as exc:
            tmp.unlink(missing_ok=True)
            raise FetchError(f"{self.dataset}: {member}: the host stopped answering range requests correctly "
                             f"({exc.why}); nothing from that answer was used. Run --diagnose {self.dataset}.") from exc
        except ZipError as exc:
            tmp.unlink(missing_ok=True)
            raise FetchError(f"{self.dataset}: {member}: could not read member ({exc}). Run --diagnose "
                             f"{self.dataset} and report its output to the orchestrator.") from exc
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(path)
        self.member_bytes += info.compress_size

    # the files a page needs
    def materialise(self, ref: FileRef) -> Path:
        path = as_path(self.raw, ref.rel)
        if self.lock.matches(ref.rel, path):
            self.reused_files += 1
            return path
        if self.dry_run:
            raise DryRun(f"{self.dataset}: {ref.rel} would be fetched (never in --diagnose)")
        s = self.source(ref.source)
        if ref.member is None:
            if s["kind"] != "file":
                raise FetchError(f"{self.dataset}: {ref.rel}: source {ref.source!r} needs a member name")
            return self._whole(ref.source, s["url"], s["dest"], s)
        if s["kind"] == "url-files":
            url = s["base_url"].rstrip("/") + "/" + urllib.parse.quote(safe_relpath(ref.member))
            got = download(url, path)
            self.whole_bytes += got["bytes"]
        else:
            self._extract(ref.source, ref.member, path)
        self.fetched_files += 1
        self.lock.record(ref.rel, path.stat().st_size, sha256_file(path))
        return path

    def member_ref(self, source: str, member: str, role: str) -> FileRef:
        """A file of ``source``; ``member`` as planners see it (or the full member name)."""
        full = self.full_name(source, member)
        return FileRef(source, full, storage_rel(source, full), role)

    def read_member(self, source: str, member: str) -> Path:
        """Fetch an index file kept with the data (e.g. COCO test.json) and return its local path."""
        return self.materialise(self.member_ref(source, member, "index"))


def _pin_problems(got: dict[str, Any], pins: dict[str, Any]) -> list[str]:
    problems = []
    if pins.get("bytes") is not None and got["bytes"] != int(pins["bytes"]):
        problems.append(f"size {got['bytes']} != pinned {pins['bytes']}")
    for algo in ("sha256", "md5"):
        if pins.get(algo) and got[algo] != pins[algo]:
            problems.append(f"{algo} {got[algo]} != pinned {pins[algo]}")
    return problems


def _pins_ok(path: Path, pins: dict[str, Any]) -> bool:
    """True when an existing file matches the manifest's pins (and there is at least one pin)."""
    if not (pins.get("sha256") or pins.get("md5")):
        return False
    got: dict[str, Any] = {"bytes": path.stat().st_size, "sha256": sha256_file(path), "md5": ""}
    if pins.get("md5"):
        h = hashlib.md5()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        got["md5"] = h.hexdigest()
    return not _pin_problems(got, pins)
