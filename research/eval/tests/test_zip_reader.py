"""The data-pack archive reader and the fixes of WO-004: ZIP64 and offsets beyond 4 GB (sparse
archives on disk, read over HTTP ranges), archives over 4 GB without ZIP64, hosts that ignore or
garble ranges, local headers with their own name/extra lengths, Deflate64, WinZip AES, one wrapping
folder, and ``--diagnose``. All archives are synthetic."""

from __future__ import annotations

import base64
import binascii
import bz2
import copy
import hashlib
import hmac
import io
import json
import lzma
import random
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
from deflate64_encoder import encode, expand
from fakeserver import FakeServer, serve
from zipbuild import Member, build, deflated, stored

from iris_eval.manifests import load_manifest, validate_manifest
from iris_eval.pack.aes import AES
from iris_eval.pack.diagnose import diagnose
from iris_eval.pack.fetch import fetch_dataset
from iris_eval.pack.inflate64 import InflateError, inflate
from iris_eval.pack.remote import FetchError, RangeNotSupported, RemoteFile, check_range, probe
from iris_eval.pack.sources import wrapping_folder
from iris_eval.pack.zipread import FOUR_GB, UnsupportedMethod, WrongPassword, ZipArchive, ZipError

G = FOUR_GB
PASSWORD = b"synthetic-test-password"  # not any publisher's password


@pytest.fixture
def server() -> Any:
    with serve() as s:
        yield s


def _run(m: dict[str, Any], tmp: Path, **kw: Any) -> Any:
    return fetch_dataset(m, data_root=tmp / "data", lock_dir=tmp / "locks", splits_dir=tmp / "splits",
                         log=lambda s: None, **kw)


def _manifest(dataset: str, source: dict[str, Any], **split: Any) -> dict[str, Any]:
    m = copy.deepcopy(load_manifest(dataset))
    s = m["pack"]["sources"][0]
    for pin in ("sha256", "md5", "bytes"):
        s.pop(pin, None)
    s.update(source)
    m["split"].update(split)
    return validate_manifest(m)


def _smartdoc_members(docs: int = 6, per: int = 4, gaps: dict[int, int] | None = None) -> list[Member]:
    ms = []
    for d in range(docs):
        for k in range(per):
            stem = f"img_{d:02d}_{k:03d}"
            ms.append(stored(f"testDataset/input_test/{stem}.jpg", f"synthetic photo {stem} ".encode() * 40))
            ms.append(stored(f"testDataset/groundtruth/{stem}.txt", f"Synthetic document {d}\nline two\n".encode()))
    for i, off in (gaps or {}).items():
        ms[i].offset = off
    return ms


# ------------------------------------------------------------------ ZIP64 and offsets beyond 4 GB


def test_zip64_members_beyond_4gb_over_http_ranges(server: FakeServer, tmp_path: Path) -> None:
    ms = [stored("top/a.txt", b"alpha"), deflated("top/b/c.jpg", b"x" * 5000),
          stored("top/far.jpg", b"far away " * 100, offset=G + 1000),
          deflated("top/farther.txt", b"y" * 300, offset=2 * G + 5)]
    b = build(tmp_path / "z64.zip", ms, zip64=True)
    assert b.size > 2 * G and (tmp_path / "z64.zip").stat().st_blocks * 512 < 10 * 2**20  # sparse on disk
    rf = RemoteFile(server.add("/z64.zip", b.path))
    rf.prefetch(rf.size - (1 << 16) - 22, (1 << 16) + 22)
    arc = ZipArchive(rf, rf.size, prefetch=rf.prefetch)
    d = arc.describe()
    assert d["zip64_record"] and d["zip64_extra_fields"]["header_offset"] == 2 and d["members_beyond_4gb"] == 2
    assert arc.read("top/far.jpg") == b"far away " * 100 and arc.read("top/farther.txt") == b"y" * 300
    assert arc.locate(arc.getinfo("top/farther.txt"))[0] == 2 * G + 5
    assert rf.bytes_fetched < 400_000  # directory and two members, not gigabytes
    with zipfile.ZipFile(b.path) as z:  # the same names as the standard library
        assert z.namelist() == arc.namelist()


def test_archive_over_4gb_without_zip64_reads_where_zipfile_fails(tmp_path: Path) -> None:
    """The SmartDoc failure: offsets stored modulo 2**32. zipfile shifts every member by the same
    multiple of 4 GB, so members end up past the end ("Truncated file header", as on the owner's run)."""
    ms = [stored("testDataset/input_test/p1.jpg", b"one"),
          stored("testDataset/input_test/p2.jpg", b"two", offset=500_000_000),
          stored("testDataset/gt/p3.txt", b"three", offset=G + 10)]
    b = build(tmp_path / "wrapped.zip", ms, zip64=False)
    with zipfile.ZipFile(b.path) as z:
        with pytest.raises(zipfile.BadZipFile, match="Truncated file header"):
            z.read("testDataset/input_test/p2.jpg")
    with b.path.open("rb") as f:
        arc = ZipArchive(f)
        assert arc.info.offsets_wrapped and not arc.info.zip64_record
        assert [arc.read(e) for e in arc.infolist()] == [b"one", b"two", b"three"]
        assert arc.locate(arc.getinfo("testDataset/gt/p3.txt"))[0] == G + 10


def test_smartdoc_pack_from_a_wrapped_archive_over_http(server: FakeServer, tmp_path: Path) -> None:
    ms = _smartdoc_members(gaps={6: 700_000_000, 20: G + 100, 40: 2 * G + 1000})
    b = build(tmp_path / "sd.zip", ms, zip64=False)
    server.etag = False  # Zenodo sent no ETag
    m = _manifest("smartdoc2015-ch2", {"url": server.add("/sd.zip", b.path)}, sample_per_category=12)
    m["pack"]["expected_groups"] = 6
    r = _run(m, tmp_path)
    assert r.counts["phone-photos-hard"]["available"] == 24
    raw = tmp_path / "data/raw/smartdoc2015-ch2"
    jpgs = sorted(raw.rglob("*.jpg"))
    assert len(jpgs) == 12 and all(p.read_bytes().startswith(b"synthetic photo") for p in jpgs)
    lock = json.loads((tmp_path / "locks/smartdoc2015-ch2.lock.json").read_text())
    assert lock["sources"]["archive"]["etag"] is None
    assert all(k.startswith("archive/testDataset/") for k in lock["files"])
    assert r.downloaded_bytes < 2_000_000


def test_local_header_uses_its_own_name_and_extra_lengths(tmp_path: Path) -> None:
    long_extra = struct.pack("<HH", 0xCAFE, 3000) + bytes(3000)  # longer than the directory's extra + 1024
    ms = [stored("a/x.txt", b"payload-x", extra_local=long_extra), stored("a/y.txt", b"payload-y")]
    b = build(tmp_path / "le.zip", ms)
    with b.path.open("rb") as f:
        arc = ZipArchive(f)
        assert arc.read("a/x.txt") == b"payload-x"
        off, start, _, _ = arc.locate(arc.getinfo("a/x.txt"))
        assert start == off + 30 + len(b"a/x.txt") + len(long_extra)
    # A directory offset that does not point at this member's local header is never read as data.
    bad = build(tmp_path / "bad.zip", [stored("a/x.txt", b"x" * 50), stored("a/y.txt", b"y" * 50)])
    raw = bytearray(bad.path.read_bytes())
    cd = raw.rfind(b"PK\x01\x02")  # last directory entry (a/y.txt): point it at a/x.txt's header
    raw[cd + 42 : cd + 46] = struct.pack("<L", 0)
    (tmp_path / "bad2.zip").write_bytes(bytes(raw))
    with (tmp_path / "bad2.zip").open("rb") as f:
        with pytest.raises(ZipError, match="no local file header with this name"):
            ZipArchive(f).read("a/y.txt")


# ------------------------------------------------------------------ hosts and range answers


def test_check_range_accepts_only_the_exact_answer() -> None:
    assert check_range(206, "bytes 0-0/100", 0, 0, None) == 100
    assert check_range(206, "bytes 90-99/100", 90, 120, 100) == 100  # cut at the end of the file
    for status, cr, why in ((200, None, "200"), (206, None, "without"), (206, "bytes 1-1/100", "got 1-1"),
                            (206, "bytes 0-0/*", "total"), (206, "bytes 0-0/101", "changed")):
        with pytest.raises(RangeNotSupported, match=why):
            check_range(status, cr, 0, 0, 100)


def test_host_ignoring_ranges_is_never_read_as_ranges(server: FakeServer, tmp_path: Path) -> None:
    b = build(tmp_path / "big.zip", _smartdoc_members(gaps={10: G + 5}), zip64=True)
    url = server.add("/big.zip", b.path, ranges=False)
    pr = probe(url)
    assert pr["status"] == 200 and not pr["honoured"] and "200" in pr["why"]
    m = _manifest("smartdoc2015-ch2", {"url": url}, sample_per_category=8)
    with pytest.raises(FetchError, match="does not support range requests .*over the limit"):
        _run(m, tmp_path)
    assert server.sent.get("/big.zip", 0) == 0  # the 4 GB body was never read


@pytest.mark.parametrize("mode,why", [("ignore-after-probe", "answered 200"), ("shifted", "asked for bytes"),
                                      ("no-content-range", "without a usable Content-Range")])
def test_host_that_garbles_ranges_later_stops_the_run(server: FakeServer, tmp_path: Path, mode: str,
                                                     why: str) -> None:
    from test_pack_fetch import fatura_archive, make_zip

    data = make_zip(fatura_archive(templates=4, per=5, size=1000))
    url = server.add("/F.zip", data)
    server.mode["/F.zip"] = mode
    m = _manifest("fatura", {"url": url}, sample_per_category=10)
    if mode == "ignore-after-probe":
        with pytest.raises(FetchError, match=why):
            _run(m, tmp_path)
    else:
        with pytest.raises(RangeNotSupported, match=why):
            RemoteFile(url)
    assert not list(tmp_path.rglob("*.jpg"))  # nothing from a garbled answer was written


# ------------------------------------------------------------------ compression methods and encryption


def _d64_ops() -> list[bytes | tuple[int, int]]:
    r = random.Random(3)
    lit = bytes(r.getrandbits(8) for _ in range(50000))
    return [lit, (1000, 49000), (65000, 50000), b"tail", (258, 3), (259, 7), (3, 1), (65538, 1), (5, 65536)]


def test_inflate64_handles_what_deflate64_adds_and_plain_deflate() -> None:
    ops = _d64_ops()
    data, comp = expand(ops), encode(ops)
    assert inflate(comp) == data  # length code 285 with 16 extra bits, distance codes 30/31
    import zlib

    with pytest.raises(zlib.error):
        zlib.decompressobj(-15).decompress(comp)
    with pytest.raises(InflateError):
        inflate(comp, limit=len(data) - 1)
    with pytest.raises(InflateError):
        inflate(comp[: len(comp) // 2])
    text = b" ".join(hashlib.sha256(str(i % 97).encode()).hexdigest()[: i % 7 + 2].encode() for i in range(30000))
    for level in (0, 1, 9):
        c = zlib.compressobj(level, zlib.DEFLATED, -15)
        z = c.compress(text) + c.flush()
        assert inflate(z, deflate64=False) == text


def test_aes_block_cipher_fips197() -> None:
    pt = bytes.fromhex("00112233445566778899aabbccddeeff")
    for key, ct in (("000102030405060708090a0b0c0d0e0f", "69c4e0d86a7b0430d8cdb78070b4c55a"),
                    ("000102030405060708090a0b0c0d0e0f1011121314151617", "dda97ca4864cdfe06eaf70a0ec0d7191"),
                    ("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
                     "8ea2b7ca516745bfeafc49904b496089")):
        assert AES(bytes.fromhex(key)).encrypt_block(pt).hex() == ct


# Written by pyzipper 0.4.0 (MIT; used once to make this fixture, not a dependency): WinZip AES-256,
# AE-2, deflate, synthetic content, password PASSWORD.
PYZIPPER_AES = (
    "UEsDBBQAAQBjAC+Tg10AAAAAPQAAAAgCAAAeAAsAQkxONjAwL0ltYWdlcy9CQTMyMDAwMDAwMDEudGlmAZkHAAIAQUUDCAABoKfUJpSj"
    "j97L36uCJuUkOxzRwUZ2VoaYznQr4olnBkNKe/Mlda50TGXZyztHV+/0vQy+eMqM7Hy2bbrpUEsDBBQAAQBjAC+Tg10AAAAAPAAAAB4A"
    "AAAkAAsAQkxONjAwL0dyb3VuZCBUcnV0aC9CQTMyMDAwMDAwMDEudHh0AZkHAAIAQUUDCAAEO7gn3u8UhppMGzDBholTROV/fxoGPObz"
    "dkBZd2dVr/Q+OVeZiP3ombqKLDhpFw3bslfaGzk8Bq4vNDdQSwECFAMUAAEAYwAvk4NdAAAAAD0AAAAIAgAAHgALAAAAAAAAAAAAgAEA"
    "AAAAQkxONjAwL0ltYWdlcy9CQTMyMDAwMDAwMDEudGlmAZkHAAIAQUUDCABQSwECFAMUAAEAYwAvk4NdAAAAADwAAAAeAAAAJAALAAAA"
    "AAAAAAAAgAGEAAAAQkxONjAwL0dyb3VuZCBUcnV0aC9CQTMyMDAwMDAwMDEudHh0AZkHAAIAQUUDCABQSwUGAAAAAAIAAgC0AAAADQEA"
    "AAAA"
)


def test_winzip_aes_archive_written_by_another_tool() -> None:
    arc = ZipArchive(io.BytesIO(base64.b64decode(PYZIPPER_AES)))
    assert arc.read("BLN600/Ground Truth/BA3200000001.txt", PASSWORD) == b"Synthetic article\nsecond line\n"
    assert arc.read("BLN600/Images/BA3200000001.tif", PASSWORD) == b"II*\x00 synthetic tiff bytes " * 20
    assert arc.describe()["methods"] == {"99 aes (AES-256 AE-2, inner 8 deflate)": 2}
    with pytest.raises(WrongPassword):
        arc.read("BLN600/Images/BA3200000001.tif", b"not-it")
    with pytest.raises(WrongPassword):
        arc.read("BLN600/Images/BA3200000001.tif")


def aes_member(name: str, data: bytes, inner_method: int, payload: bytes, version: int = 1,
               strength: int = 3, password: bytes = PASSWORD) -> Member:
    """A WinZip AES member (encrypted here with the AES under test; the cipher itself is checked
    against FIPS-197 and the pyzipper fixture above)."""
    kl = {1: 16, 2: 24, 3: 32}[strength]
    salt = hashlib.sha256(name.encode()).digest()[: {1: 8, 2: 12, 3: 16}[strength]]
    dk = hashlib.pbkdf2_hmac("sha1", password, salt, 1000, 2 * kl + 2)
    aes = AES(dk[:kl])
    ks = b"".join(aes.encrypt_block((i + 1).to_bytes(16, "little")) for i in range((len(payload) + 15) // 16))
    ct = bytes(a ^ b for a, b in zip(payload, ks, strict=False))
    mac = hmac.new(dk[kl : 2 * kl], ct, "sha1").digest()[:10]
    extra = struct.pack("<HHH2sBH", 0x9901, 7, version, b"AE", strength, inner_method)
    crc = binascii.crc32(data) if version == 1 else 0
    return Member(name, salt + dk[2 * kl :] + ct + mac, len(data), crc, 99, flags=1, extra_cd=extra, extra_local=extra)


def test_methods_and_encryption_matrix(tmp_path: Path) -> None:
    ops = _d64_ops()
    d64_data = expand(ops)
    text = b"Synthetic line\n" * 500
    lz = lzma.LZMACompressor(lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA1}])
    lzraw = lz.compress(text) + lz.flush()
    props = lzma._encode_filter_properties({"id": lzma.FILTER_LZMA1})  # type: ignore[attr-defined]
    ms = [
        Member("m/d64.bin", encode(ops), len(d64_data), binascii.crc32(d64_data), 9),
        Member("m/bz2.txt", bz2.compress(text), len(text), binascii.crc32(text), 12),
        Member("m/lzma.txt", struct.pack("<BBH", 9, 4, len(props)) + props + lzraw, len(text),
               binascii.crc32(text), 14),
        aes_member("m/aes-d64.tif", d64_data, 9, encode(ops), version=1),
        aes_member("m/aes128.txt", text, 0, text, version=2, strength=1),
        Member("m/ppmd.bin", b"\x00" * 10, 10, 0, 98),
    ]
    b = build(tmp_path / "m.zip", ms)
    with b.path.open("rb") as f:
        arc = ZipArchive(f)
        assert arc.read("m/d64.bin") == d64_data
        assert arc.read("m/bz2.txt") == text and arc.read("m/lzma.txt") == text
        assert arc.read("m/aes-d64.tif", PASSWORD) == d64_data
        assert arc.read("m/aes128.txt", PASSWORD) == text
        with pytest.raises(UnsupportedMethod, match="98 \\(ppmd\\)"):
            arc.read("m/ppmd.bin")
        methods = arc.describe()["methods"]
        assert methods["9 deflate64"] == 1 and methods["99 aes (AES-256 AE-1, inner 9 deflate64)"] == 1
        assert arc.describe()["encryption"] == {"none": 4, "AES": 2}


def test_zstd_member(tmp_path: Path) -> None:
    data = b"synthetic zstd text " * 200
    if sys.version_info >= (3, 14):
        from compression import zstd  # type: ignore[import-not-found,unused-ignore]

        m = Member("z.txt", zstd.compress(data), len(data), binascii.crc32(data), 93)
        with build(tmp_path / "z.zip", [m]).path.open("rb") as f:
            assert ZipArchive(f).read("z.txt") == data
    else:
        m = Member("z.txt", b"\x28\xb5\x2f\xfd", len(data), binascii.crc32(data), 93)
        with build(tmp_path / "z.zip", [m]).path.open("rb") as f:
            with pytest.raises(UnsupportedMethod, match="Python 3.14"):
                ZipArchive(f).read("z.txt")


def test_names_match_the_standard_library(tmp_path: Path) -> None:
    raw = "Ünïcode/naïve.txt".encode()
    up = struct.pack("<HHBL", 0x7075, 5 + len(raw), 1, binascii.crc32(b"cp437name.txt")) + raw
    ms = [stored("plain/a.txt", b"a"), stored("ütf8/ß.txt", b"b"),
          Member("x", b"c", 1, binascii.crc32(b"c"), raw_name="caf\x82/x.txt".encode("latin-1")),
          Member("y", b"d", 1, binascii.crc32(b"d"), raw_name=b"cp437name.txt", extra_cd=up)]
    b = build(tmp_path / "n.zip", ms)
    with b.path.open("rb") as f, zipfile.ZipFile(b.path) as z:
        arc = ZipArchive(f)
        if sys.version_info >= (3, 12):  # 0x7075 is read from Python 3.12 on
            assert arc.namelist() == z.namelist()
        assert arc.read(arc.infolist()[3]) == b"d"


# ------------------------------------------------------------------ BLN600-like pack: AES + Deflate64 over figshare


def test_bln600_pack_with_aes_and_deflate64(server: FakeServer, tmp_path: Path) -> None:
    ms = []
    for i in range(10):
        gid = f"BA{3200000000 + i}"
        ops: list[bytes | tuple[int, int]] = [f"II*\x00 synthetic page {gid} ".encode() * 30, (2000, 700)]
        img = expand(ops)
        txt = f"Synthetic article {i}\nsecond line\n".encode()
        ms.append(aes_member(f"BLN600/Images/{gid}.tif", img, 9, encode(ops)))
        ms.append(aes_member(f"BLN600/Ground Truth/{gid}.txt", txt, 0, txt, version=2))
    b = build(tmp_path / "BLN600.zip", ms)
    url = server.add("/files/9", b.path.read_bytes())
    files = [{"id": 9, "name": "BLN600.zip", "size": b.size, "download_url": url}]
    server.add("/api/articles/25439023", json.dumps({"version": 1, "files": files}).encode())
    m = _manifest("bln600", {"api": server.url("/api")}, sample_per_category=5)
    with pytest.raises(FetchError, match="could not read member .*password"):
        _run(m, tmp_path / "wrong", accept_eval_only=True, passwords={"bln600": "not-it"})
    r = _run(m, tmp_path / "ok", accept_eval_only=True, passwords={"bln600": PASSWORD.decode()})
    assert r.counts["book-or-scanned-pages"] == {"available": 10, "dev": 3, "heldout": 2}
    tifs = list((tmp_path / "ok/data/raw/bln600").rglob("*.tif"))
    assert len(tifs) == 5 and all(t.read_bytes().startswith(b"II*\x00 synthetic page") for t in tifs)
    out: list[str] = []
    diagnose(m, data_root=tmp_path / "ok/data", lock_dir=tmp_path / "ok/locks", accept_eval_only=True, log=out.append)
    text = "\n".join(out)
    assert "99 aes (AES-256 AE-1, inner 9 deflate64): 10" in text and "AES: 20" in text
    assert "figshare file: 'BLN600.zip'" in text and "OK: 10 pages" in text


# ------------------------------------------------------------------ one wrapping folder, for every planner


def test_wrapping_folder_detection() -> None:
    assert wrapping_folder(["W/a/b.jpg", "W/c.txt", "W/", "__MACOSX/W/._c.txt"]) == "W"
    assert wrapping_folder(["W/a.jpg", "X/b.jpg"]) is None
    assert wrapping_folder(["a.jpg", "W/b.jpg"]) is None
    assert wrapping_folder(["W/"]) is None


def _wrap(members: dict[str, bytes], top: str) -> dict[str, bytes]:
    return {f"{top}/{k}": v for k, v in members.items()}


def test_every_planner_accepts_one_wrapping_folder(server: FakeServer, tmp_path: Path) -> None:
    """Each archive planner lists the same pages when its archive gains one more wrapping folder."""
    from test_pack_fetch import fake_bytes, fatura_archive, make_zip, smartdoc_archive

    def pages(m: dict[str, Any], tmp: Path, **kw: Any) -> list[str]:
        _run(m, tmp, **kw)
        pack = json.loads((tmp / "data/raw" / m["id"] / "pack.json").read_text())
        return sorted(p["id"] for p in pack["population"])

    funsd = {}
    for i in range(6):
        funsd[f"dataset/training_data/images/f{i}.png"] = fake_bytes(str(i), 100)
        funsd[f"dataset/training_data/annotations/f{i}.json"] = b'{"form": []}'
    bln = {}
    for i in range(4):
        bln[f"Images/BA{i}.jpg"] = b"img"
        bln[f"Ground Truth/BA{i}.txt"] = b"line\n"
    cases = [("fatura", fatura_archive(templates=3, per=4, size=200), {}, {}),
             ("smartdoc2015-ch2", smartdoc_archive(5, 4), {}, {"expected_groups": 5}),
             ("funsd", funsd, {"accept_eval_only": True}, {}),
             ("bln600", bln, {"accept_eval_only": True, "passwords": {"bln600": "x"}}, {})]
    for ds, members, kw, packkw in cases:
        got = []
        for k, top in enumerate((None, "Wrapper (v2)")):
            data = make_zip(members if top is None else _wrap(members, top))
            if ds == "bln600":
                files = [{"id": k, "name": "BLN600.zip", "size": len(data),
                          "download_url": server.add(f"/b{k}.zip", data)}]
                server.add(f"/api{k}/articles/25439023", json.dumps({"files": files}).encode())
                m = _manifest(ds, {"api": server.url(f"/api{k}"), "password_required": False}, sample_per_category=4)
            else:
                m = _manifest(ds, {"url": server.add(f"/{ds}{k}.zip", data)}, sample_per_category=4)
            m["pack"].update(packkw)
            got.append(pages(m, tmp_path / f"{ds}{k}", **kw))
        assert got[0] == got[1] and got[0], ds


def test_tabrecset_images_next_to_their_annotations_inside_a_wrapper(server: FakeServer, tmp_path: Path) -> None:
    from test_pack_fetch import fake_bytes, make_zip

    members = {}
    ann = {"shapes": [{"label": "1-1-1-1-A", "group_id": 0}]}
    for i in range(8):
        for sub in ("TSR_TCR_annotation", "TD_annotation"):
            members[f"TabRecSet (CurveTabSet)/{sub}/English/all-line/e{i}.jpg"] = fake_bytes(f"{sub}{i}", 300)
            members[f"TabRecSet (CurveTabSet)/{sub}/English/all-line/e{i}.json"] = json.dumps(ann).encode()
        members[f"TabRecSet (CurveTabSet)/TSR_TCR_annotation/English/three-line/e{i}.jpg"] = b"generated"
        members[f"TabRecSet (CurveTabSet)/TSR_TCR_annotation/Chinese/all-line/c{i}.jpg"] = b"zh"
    data = make_zip(members)
    files = [{"id": 7, "name": "TabRecSet (CurveTabSet).zip", "size": len(data),
              "download_url": server.add("/files/7", data)}]
    server.add("/api/articles/20647788", json.dumps({"files": files}).encode())
    m = _manifest("tabrecset", {"api": server.url("/api")}, sample_per_category=5)
    r = _run(m, tmp_path)
    assert r.counts == {"tables": {"available": 8, "dev": 3, "heldout": 2}}
    pack = json.loads((tmp_path / "data/raw/tabrecset/pack.json").read_text())
    for f in pack["files"].values():
        assert "/TSR_TCR_annotation/English/all-line/" in f["image"]  # the image beside its annotation


def test_tabrecset_unknown_layout_prints_what_it_found(server: FakeServer, tmp_path: Path) -> None:
    from test_pack_fetch import make_zip

    members = {f"TabRecSet (CurveTabSet)/somewhere/else/t{i}.png": b"x" for i in range(3)}
    members |= {f"TabRecSet (CurveTabSet)/labels/t{i}.json": b"{}" for i in range(3)}
    data = make_zip(members)
    files = [{"id": 7, "name": "TabRecSet (CurveTabSet).zip", "size": len(data),
              "download_url": server.add("/files/7", data)}]
    server.add("/api/articles/20647788", json.dumps({"files": files}).encode())
    m = _manifest("tabrecset", {"api": server.url("/api")})
    out: list[str] = []
    with pytest.raises(FetchError, match="report this to the orchestrator"):
        fetch_dataset(m, data_root=tmp_path / "d", lock_dir=tmp_path / "l", splits_dir=tmp_path / "s", log=out.append)
    text = "\n".join(out)
    assert "somewhere/else/: .png 3; e.g. t0.png" in text and "labels/: .json 3" in text


# ------------------------------------------------------------------ --diagnose


def test_diagnose_reports_the_archive_without_content(server: FakeServer, tmp_path: Path) -> None:
    ms = _smartdoc_members(gaps={6: 700_000_000, 20: G + 100, 40: 2 * G + 1000})
    ms[0] = deflated(ms[0].name, b"synthetic photo img_00_000 " * 40)
    b = build(tmp_path / "sd.zip", ms, zip64=False)
    m = _manifest("smartdoc2015-ch2", {"url": server.add("/sd.zip", b.path)})
    m["pack"]["expected_groups"] = 6
    out: list[str] = []
    assert diagnose(m, data_root=tmp_path / "data", lock_dir=tmp_path / "locks", log=out.append) == 0
    text = "\n".join(out)
    for want in ("range request bytes=0-0 -> 206", "range requests: honoured", "0 stored: 47", "8 deflate: 1",
                 "WITHOUT ZIP64", "local header ok", "(beyond 4 GB)", "wrapping folder: 'testDataset'",
                 "input_test/: .jpg 24", "OK: 24 pages (phone-photos-hard 24), 6 groups"):
        assert want in text, want
    assert "synthetic photo" not in text and "Synthetic document" not in text  # no content
    assert not (tmp_path / "data").exists() and not (tmp_path / "locks").exists()  # writes nothing
    server.no_range.add("/sd.zip")
    out.clear()
    assert diagnose(m, data_root=tmp_path / "data", lock_dir=tmp_path / "locks", log=out.append) >= 1
    assert any("NOT honoured (answered 200 instead of 206)" in line for line in out)


def test_fetch_pack_diagnose_command(server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util

    from test_pack_fetch import REPO

    spec = importlib.util.spec_from_file_location("fetch_pack_cli", REPO / "eval" / "fetch_pack.py")
    assert spec and spec.loader
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli.main(["--diagnose", "nope"]) == 2
    assert cli.main(["--diagnose", "funsd"]) == 2  # licence gate: evaluation-only needs the flag
    assert "accept-eval-only" in capsys.readouterr().err
