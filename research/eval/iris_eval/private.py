"""The private slot: the owner's own photos, outside the repository (docs/DECISIONS.md O7).

One folder the owner keeps adding to, named with ``--private-dir <folder>`` on every command that
uses it, else by ``OCR_PRIVATE_DATA``. From the repository root, without setting anything::

    py eval/private.py status --private-dir D:/IRIS-private
    py eval/private.py mark-seen --private-dir D:/IRIS-private

Two layouts, mixable::

    $OCR_PRIVATE_DATA/
      <category>/<photo>.<png|jpg|jpeg|tif|tiff|webp|heic>   category folders
      <photo>.<ext>                                          photos directly in the folder ("flat")
      <photo stem>.gt.json | <photo file name>.gt.json       optional ground truth, next to its photo
      iris-private.json                                      optional: {"category": "<category>"}
      .iris-split.json                                       frozen split assignment (harness)
      .iris-seen.txt                                         seen list written by ``mark-seen``
      .iris-clean/                                           clean copies of photos (harness)

``<category>`` is one of the IRIS categories (``gt.CATEGORIES``); other folders are reported and
skipped. A photo directly in the folder takes its category from ``--private-category``, else from
``iris-private.json``, else ``receipts``.

**Split rule ``iris-private/1``.** The first time the harness sees a photo it assigns it to dev
or held-out and freezes that in ``.iris-split.json`` (inside the private folder, never in the
repository):

- a photo on the *seen list* (photos agents already saw during SplitLah) is ``dev``;
- otherwise ``dev`` when ``int(sha256("iris-private/1:<sha256 of the photo bytes>")[:8], 16)
  < dev_fraction * 2**32`` (dev fraction 0.6), else ``heldout``.

The rule uses the photo's bytes only through a hash, so it cannot be steered by looking at the
photo, and it does not depend on the order photos arrive. A photo moved or renamed keeps its
assignment (matched by hash). A frozen assignment never changes, with one exception: a held-out
photo that later turns up on the seen list moves to dev (reason ``seen-after-assignment``),
because a seen photo can no longer measure unseen performance. ``mark-seen`` adds every photo
currently in the folder to the seen list, so all of them become development only.

**Seen list.** A text file (``--seen-list``, else ``OCR_PRIVATE_SEEN``, else ``.iris-seen.txt``
in the private folder when it exists), never committed: one entry per line, either the photo's
sha256 or its file name / relative path (``<category>/<file>``); ``#`` starts a comment.

**Location data.** Every photo the harness hands on (to readers in a run, to scoring, into the dev
export) is a clean copy in ``.iris-clean/`` (``imageclean``: orientation applied, EXIF, GPS and
all other metadata removed); the original is never modified. ``status`` counts the originals
that still carry GPS data (count only).

**Ground truth.** ``.gt.json`` holds ``iris-gt/1`` (``id``, ``dataset``, ``category``, ``split``
and ``image`` may be left out: they come from the path and the assignment), or a SplitLah owner
reference (``splitlah-independent-reference-draft-1``, see ``splitlah``), converted to key-value
ground truth.

Results carry only the page ID and numbers, never text. Nothing from these photos is committed.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .gt import CATEGORIES, GT_SCHEMA, SPLITS, parse_gt
from .imageclean import CleanError, clean_copy, has_gps
from .index import IndexEntry
from .paths import PRIVATE_ENV, safe_key
from .splitlah import ReferenceError_, is_reference, money, reference_to_gt

__all__ = ["money", "splitlah_to_gt"]

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".heic")
ASSIGN_FILE = ".iris-split.json"
ASSIGN_SCHEMA = "iris-private-split/1"
PRIVATE_RULE = "iris-private/1"
DEV_FRACTION = 0.6
SEEN_ENV = "OCR_PRIVATE_SEEN"
SEEN_FILE = ".iris-seen.txt"
CLEAN_DIR = ".iris-clean"
FLAT_CONFIG = "iris-private.json"
DEFAULT_FLAT_CATEGORY = "receipts"


class PrivateDataError(RuntimeError):
    pass


def private_root(private_dir: Path | str | None = None) -> Path | None:
    """The private folder: ``private_dir`` (``--private-dir``) when given, else ``OCR_PRIVATE_DATA``,
    else None. A folder given with ``--private-dir`` must exist (it is never created)."""
    if private_dir is not None and str(private_dir).strip():
        p = Path(private_dir).expanduser().resolve()
        if not p.is_dir():
            raise PrivateDataError("--private-dir: that folder does not exist")
        return p
    v = os.environ.get(PRIVATE_ENV)
    return Path(v).resolve() if v else None


def require_private_root(private_dir: Path | str | None = None) -> Path:
    """``private_root`` for a command that needs the folder: a missing one is an error, never an
    empty result."""
    root = private_root(private_dir)
    if root is None:
        raise PrivateDataError(f"no private folder: add --private-dir <folder> (or set {PRIVATE_ENV})")
    return root


PRIVATE_DIR_HELP = f"your private photo folder (default: the {PRIVATE_ENV} variable, if set)"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rule_split(photo_sha256: str, dev_fraction: float = DEV_FRACTION) -> str:
    """``iris-private/1`` for a photo that is not on the seen list."""
    h = hashlib.sha256(f"{PRIVATE_RULE}:{photo_sha256}".encode()).hexdigest()
    return "dev" if int(h[:8], 16) < dev_fraction * 2**32 else "heldout"


@dataclass(frozen=True)
class Photo:
    rel: str  # "<category>/<file name>" or "<file name>" for a photo directly in the folder; "/" always
    path: Path
    category: str


@dataclass
class SeenList:
    hashes: set[str]
    names: set[str]  # lower-case file names and relative paths

    def __contains__(self, item: tuple[str, str]) -> bool:
        rel, sha = item
        return sha in self.hashes or rel.lower() in self.names or rel.rsplit("/", 1)[-1].lower() in self.names

    @classmethod
    def empty(cls) -> SeenList:
        return cls(set(), set())


def seen_path(path: Path | None = None, root: Path | None = None) -> Path | None:
    """The seen list to use: ``path``, else ``OCR_PRIVATE_SEEN``, else ``<root>/.iris-seen.txt``
    when it exists."""
    if path is not None:
        return path
    env = os.environ.get(SEEN_ENV)
    if env:
        return Path(env)
    if root is not None and (root / SEEN_FILE).is_file():
        return root / SEEN_FILE
    return None


def load_seen(path: Path | None, root: Path | None = None) -> SeenList:
    path = seen_path(path, root)
    if path is None:
        return SeenList.empty()
    if not path.is_file():
        raise PrivateDataError(f"seen list {path} not found")
    seen = SeenList.empty()
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        entry = raw.split("#", 1)[0].strip()
        if not entry:
            continue
        low = entry.lower().replace("\\", "/")
        if len(low) == 64 and all(c in "0123456789abcdef" for c in low):
            seen.hashes.add(low)
        else:
            seen.names.add(low)
    return seen


def flat_category(root: Path, override: str | None = None) -> str:
    """Category of photos directly in the folder: ``override``, ``iris-private.json``, ``receipts``."""
    cat = override
    if cat is None:
        cfg = root / FLAT_CONFIG
        if cfg.is_file():
            with cfg.open(encoding="utf-8-sig") as f:
                d = json.load(f)
            cat = d.get("category") if isinstance(d, dict) else None
            if cat is None:
                raise PrivateDataError(f"{FLAT_CONFIG} must be an object with a \"category\"")
    cat = cat or DEFAULT_FLAT_CATEGORY
    if cat not in CATEGORIES:
        raise PrivateDataError(f"unknown private category {cat!r}; use one of {', '.join(CATEGORIES)}")
    return cat


def _is_photo(f: Path) -> bool:
    return f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES and not f.name.startswith(".")


def scan(root: Path, category: str | None = None) -> tuple[list[Photo], list[str]]:
    """Photos under ``root/<category>/`` and directly in ``root`` (category from ``flat_category``),
    and the names of folders that are not categories."""
    if (root / "dev").is_dir() or (root / "heldout").is_dir():
        raise PrivateDataError(
            f"{root} uses the old dev/ and heldout/ layout (WO-001). Move each photo to {root}/<category>/ "
            "or into the folder itself; the split is now assigned by rule and frozen (O7)."
        )
    photos: list[Photo] = []
    skipped: list[str] = []
    flat = [f for f in sorted(root.iterdir()) if _is_photo(f)]
    if flat:
        cat = flat_category(root, category)
        photos += [Photo(f.name, f, cat) for f in flat]
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if d.name not in CATEGORIES:
            skipped.append(d.name)
            continue
        for f in sorted(d.iterdir()):
            if _is_photo(f):
                photos.append(Photo(f"{d.name}/{f.name}", f, d.name))
    return photos, skipped


def _read_assignments(root: Path) -> dict[str, Any]:
    p = root / ASSIGN_FILE
    if not p.is_file():
        return {"schema": ASSIGN_SCHEMA, "rule": PRIVATE_RULE, "dev_fraction": DEV_FRACTION, "photos": {}}
    with p.open(encoding="utf-8") as f:
        d: dict[str, Any] = json.load(f)
    if d.get("schema") != ASSIGN_SCHEMA:
        raise PrivateDataError(f"{p} is not an {ASSIGN_SCHEMA} file")
    return d


def sync_assignments(root: Path, seen: SeenList | None = None, today: str | None = None,
                     category: str | None = None) -> dict[str, Any]:
    """Assign every photo not seen before, apply the seen list, and write the frozen file.

    Returns the assignment record: ``photos[<rel>] = {sha256, split, reason, first_seen}``.
    """
    seen = seen or SeenList.empty()
    today = today or _dt.date.today().isoformat()
    rec = _read_assignments(root)
    frac = float(rec.get("dev_fraction", DEV_FRACTION))
    known: dict[str, dict[str, Any]] = rec["photos"]
    by_hash = {v["sha256"]: v for v in known.values()}
    changed = False
    photos, _ = scan(root, category)
    for ph in photos:
        entry = known.get(ph.rel)
        sha = _sha256(ph.path)
        if entry is None:
            prev = by_hash.get(sha)
            if prev is not None:  # moved or renamed (or a copy): keep the frozen split
                entry = {**prev, "first_seen": prev.get("first_seen", today)}
            elif (ph.rel, sha) in seen:
                entry = {"sha256": sha, "split": "dev", "reason": "seen", "first_seen": today}
            else:
                entry = {"sha256": sha, "split": rule_split(sha, frac), "reason": "rule", "first_seen": today}
            known[ph.rel] = entry
            by_hash.setdefault(sha, entry)
            changed = True
        elif entry["sha256"] != sha and not entry.get("content_changed"):
            entry["content_changed"] = today  # edited in place: the frozen split stays
            changed = True
        if entry["split"] == "heldout" and ((ph.rel, entry["sha256"]) in seen or (ph.rel, sha) in seen):
            entry.update(split="dev", reason="seen-after-assignment", moved=today)
            changed = True
    if changed or not (root / ASSIGN_FILE).is_file():
        rec["photos"] = dict(sorted(known.items()))
        tmp = root / (ASSIGN_FILE + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(rec, f, indent=1)
            f.write("\n")
        tmp.replace(root / ASSIGN_FILE)
    return rec


def _gt_file(ph: Photo) -> Path | None:
    for cand in (ph.path.with_name(ph.path.stem + ".gt.json"), ph.path.with_name(ph.path.name + ".gt.json")):
        if cand.is_file():
            return cand
    return None


def clean_photo(ph: Photo, root: Path) -> Path:
    """The photo's clean copy (``imageclean``), made once per content in ``<root>/.iris-clean/``."""
    return clean_copy(ph.path, root / CLEAN_DIR, _sha256(ph.path))


def load_private(split: str, root: Path | None = None, seen: SeenList | None = None,
                 category: str | None = None) -> list[IndexEntry]:
    """Index the private photos of one split that have ground truth (assigning new photos first).

    ``image`` of each entry is the photo's clean copy (metadata removed), never the original.
    """
    if split not in SPLITS:
        raise ValueError(split)
    root = root or private_root()
    if root is None or not root.is_dir():
        return []
    rec = sync_assignments(root, seen if seen is not None else load_seen(None, root), category=category)
    out: list[IndexEntry] = []
    not_cleaned = 0
    for ph in scan(root, category)[0]:
        a = rec["photos"].get(ph.rel)
        gt = _gt_file(ph)
        if a is None or a["split"] != split or gt is None:
            continue
        try:
            image = clean_photo(ph, root)
        except CleanError:
            not_cleaned += 1
            continue
        stem = ph.path.stem
        out.append(IndexEntry(id=f"private/{ph.category}/{stem}", key=safe_key(f"{ph.category}__{stem}"),
                              dataset="private", category=ph.category, split=split, gt_path=gt,
                              image=str(image), private=True))
    if not_cleaned:
        print(f"private: {not_cleaned} photo(s) left out: their metadata could not be removed "
              "(format not readable; convert them to JPEG or PNG)", file=sys.stderr)
    ids = [e.id for e in out]
    if len(set(ids)) != len(ids):
        raise PrivateDataError("two private photos in one category share a file stem; rename one")
    return out


def status(root: Path, seen: SeenList | None = None, category: str | None = None) -> dict[str, Any]:
    """Counts per category and split, and of originals still carrying GPS (no file names)."""
    rec = sync_assignments(root, seen, category=category)
    photos, skipped = scan(root, category)
    counts: dict[str, dict[str, int]] = {}
    gps = unreadable = 0
    for ph in photos:
        a = rec["photos"][ph.rel]
        c = counts.setdefault(ph.category, {"dev": 0, "heldout": 0, "with_gt": 0, "seen": 0})
        c[a["split"]] += 1
        c["with_gt"] += _gt_file(ph) is not None
        c["seen"] += a["reason"].startswith("seen")
        g = has_gps(ph.path)
        gps += g is True
        unreadable += g is None
    return {"categories": counts, "skipped_folders": len(skipped), "rule": PRIVATE_RULE,
            "photos_with_gps": gps, "photos_not_checked_for_gps": unreadable,
            "flat_photos": sum(1 for ph in photos if "/" not in ph.rel)}


def mark_seen(root: Path, seen_file: Path | None = None, category: str | None = None,
              today: str | None = None) -> dict[str, Any]:
    """Add every photo now in the folder to the seen list (by sha256), so all are dev only (O7)."""
    path = seen_path(seen_file, root) or root / SEEN_FILE
    seen = load_seen(path) if path.is_file() else SeenList.empty()
    photos, _ = scan(root, category)
    new = []
    for ph in photos:
        sha = _sha256(ph.path)
        if (ph.rel, sha) not in seen and sha not in new:
            new.append(sha)
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"# private mark-seen {today or _dt.date.today().isoformat()}: {len(new)} photos\n")
            f.writelines(f"{h}\n" for h in new)
    before = _read_assignments(root)["photos"]
    held_before = {k for k, v in before.items() if v.get("split") == "heldout"}
    rec = sync_assignments(root, load_seen(path), today=today, category=category)
    held_after = {k for k, v in rec["photos"].items() if v["split"] == "heldout" and k in {p.rel for p in photos}}
    return {"photos": len(photos), "added_to_seen_list": len(new),
            "moved_heldout_to_dev": len(held_before - held_after), "heldout_left": len(held_after)}


# ------------------------------------------------------------------ ground truth


def splitlah_to_gt(ref: dict[str, Any]) -> dict[str, Any]:
    """A SplitLah owner reference as ``iris-gt/1`` key-value ground truth (``splitlah.reference_to_gt``)."""
    try:
        return reference_to_gt(ref)
    except ReferenceError_ as exc:
        raise PrivateDataError(str(exc)) from exc


def read_private_gt(entry: IndexEntry) -> dict[str, object]:
    with entry.gt_path.open(encoding="utf-8") as f:
        d = json.load(f)
    if is_reference(d):
        d = splitlah_to_gt(d)
    d.setdefault("schema", GT_SCHEMA)
    d["id"] = entry.id
    d["dataset"] = "private"
    d["category"] = entry.category
    d["split"] = entry.split
    d["image"] = entry.image
    parse_gt(d)
    return dict(d)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Private slot: split status, seen list and SplitLah conversion "
                                             "(counts only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="assign new photos and print counts per category and split")
    ms = sub.add_parser("mark-seen", help="add every photo now in the folder to the seen list (all become dev)")
    for p in (st, ms):
        p.add_argument("--private-dir", type=Path, help=PRIVATE_DIR_HELP)
        p.add_argument("--seen-list", type=Path)
        p.add_argument("--private-category", choices=CATEGORIES,
                       help=f"category of photos directly in the folder (default: {FLAT_CONFIG} or receipts)")
    cv = sub.add_parser("convert-splitlah", help="convert a SplitLah reference JSON to iris-gt/1")
    cv.add_argument("ref", type=Path)
    cv.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd in ("status", "mark-seen"):
            try:
                root = require_private_root(a.private_dir)
            except PrivateDataError as exc:
                print(f"private: {exc}", file=sys.stderr)
                return 2
            if a.cmd == "status":
                out = status(root, load_seen(a.seen_list, root), a.private_category)
            else:
                out = mark_seen(root, a.seen_list, a.private_category)
            print(json.dumps(out, indent=1))
            return 0
        with a.ref.open(encoding="utf-8") as f:
            gt = splitlah_to_gt(json.load(f))
        with a.out.open("w", encoding="utf-8") as f:
            json.dump(gt, f, indent=1, ensure_ascii=False)
        print(f"wrote {len(gt['pairs'])} pairs")
        return 0
    except (PrivateDataError, OSError, ValueError) as exc:
        print(f"private: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
