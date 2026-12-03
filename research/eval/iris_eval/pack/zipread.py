"""A small read-only zip reader for data packs (standard library only).

Why not ``zipfile``: it cannot read Deflate64 or WinZip AES members, and it trusts the directory's
32-bit offsets. An archive over 4 GB written without ZIP64 records stores every member offset
modulo 2**32; ``zipfile`` then adds the same correction to every member and points most of them
past the end of the file ("Truncated file header"). This reader:

- finds the end-of-central-directory record and, when present, the ZIP64 locator and ZIP64 record
  (wherever the locator says it is, or just before the locator), and reads 64-bit entry counts,
  directory size and offset from it;
- reads ZIP64 extra fields (0x0001) for sizes and local-header offsets above 4 GB, in the order
  the specification gives (only the fields whose 32-bit value is 0xFFFFFFFF), and the Info-ZIP
  Unicode path field (0x7075) and WinZip AES field (0x9901);
- decodes names exactly as ``zipfile`` does on Python 3.12+ (UTF-8 flag, else cp437; 0x7075;
  cut at NUL; ``os.sep`` to ``/``), so lock files written by earlier runs still match;
- before reading a member, reads its **local** file header with its own name and extra lengths,
  checks the signature and that the name equals the directory's, and only then reads the data. An
  offset that fails the check is never read as data. For archives over 4 GB without ZIP64, the
  candidate offsets ``stored + k * 2**32`` are tried in order (directory order first), and the one
  whose local header carries the member's name is used;
- decrypts ZipCrypto and WinZip AES (``aes``) and decompresses stored, deflate, Deflate64
  (``inflate64``), bzip2, LZMA, xz, and zstd (Python 3.14+); checks CRC-32 and size.

``describe`` gives the facts ``--diagnose`` prints (methods, ZIP64 use, offsets, encryption).
"""

from __future__ import annotations

import binascii
import bz2
import lzma
import os
import struct
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Protocol

from .aes import AUTH_BYTES, KEY_BYTES, SALT_BYTES, AesError, WinZipAesDecryptor
from .inflate64 import Inflate64Decompressor, InflateError

METHODS = {0: "stored", 1: "shrunk", 2: "reduced-1", 3: "reduced-2", 4: "reduced-3", 5: "reduced-4",
           6: "imploded", 8: "deflate", 9: "deflate64", 10: "pkware-implode", 12: "bzip2", 14: "lzma",
           16: "ibm-cmpsc", 18: "ibm-terse", 19: "ibm-lz77", 20: "zstd (old id)", 93: "zstd", 94: "mp3",
           95: "xz", 96: "jpeg", 97: "wavpack", 98: "ppmd", 99: "aes"}
FOUR_GB = 1 << 32
_EOCD = b"PK\x05\x06"
_EOCD64 = b"PK\x06\x06"
_LOC64 = b"PK\x06\x07"
_CEN = b"PK\x01\x02"
_LOC = b"PK\x03\x04"
_EOCD_LEN, _LOC64_LEN, _EOCD64_LEN, _CEN_LEN, _LOC_LEN = 22, 20, 56, 46, 30
CHUNK = 1 << 20


class ZipError(ValueError):
    """The archive or a member cannot be read; the message says why (never shows content)."""


class UnsupportedMethod(ZipError):
    pass


class WrongPassword(ZipError):
    pass


def method_name(m: int) -> str:
    return METHODS.get(m, "unknown")


@dataclass
class ZipEntry:
    filename: str
    raw_name: bytes
    method: int
    flags: int
    CRC: int  # noqa: N815 - same attribute name as zipfile.ZipInfo
    compress_size: int
    file_size: int
    header_offset: int  # best estimate of the local header position (see ZipArchive.locate)
    extra: bytes
    index: int
    zip64: tuple[str, ...] = ()  # fields read from the ZIP64 extra field
    aes: tuple[int, int, int] | None = None  # (vendor version, strength, real method)
    candidates: tuple[tuple[int, int, int], ...] = ()  # (offset, compressed, uncompressed size) to try
    mod_time: int = 0

    def is_dir(self) -> bool:
        return self.filename.endswith("/")

    @property
    def compress_type(self) -> int:
        return self.method

    @property
    def encrypted(self) -> bool:
        return bool(self.flags & 1)

    @property
    def real_method(self) -> int:
        return self.aes[2] if self.aes else self.method


@dataclass
class DirInfo:
    size: int
    eocd_offset: int
    entries_declared: int
    cd_offset: int  # as recorded
    cd_size: int
    cd_start: int  # where the directory really is
    zip64_record: bool
    zip64_locator: bool
    prepended: int  # bytes before the archive (self-extractor or concatenation)
    offsets_wrapped: bool  # > 4 GB without ZIP64: offsets stored modulo 2**32
    comment_bytes: int
    notes: list[str] = field(default_factory=list)


class _Seekable(Protocol):
    def seek(self, offset: int, whence: int = 0, /) -> int: ...
    def read(self, size: int = -1, /) -> bytes: ...


def _sanitize(name: str) -> str:
    nul = name.find("\x00")
    if nul >= 0:
        name = name[:nul]
    if os.sep != "/" and os.sep in name:
        name = name.replace(os.sep, "/")
    if os.altsep and os.altsep != "/" and os.altsep in name:
        name = name.replace(os.altsep, "/")
    return name


class ZipArchive:
    """Read-only view of a zip archive in ``fp`` (a local file or ``remote.RemoteFile``)."""

    def __init__(self, fp: _Seekable, size: int | None = None,
                 prefetch: Callable[[int, int], None] | None = None) -> None:
        self.fp = fp
        if size is None:
            size = fp.seek(0, 2)
        self.size = size
        self._prefetch = prefetch
        self.info = self._read_end()
        self.entries = self._read_directory()
        self._by_name: dict[str, ZipEntry] = {}
        for e in self.entries:
            self._by_name.setdefault(e.filename, e)  # zipfile keeps the last; names are unique in practice
        self.located: dict[int, tuple[int, int, int, int]] = {}  # index -> (header, data start, csize, usize)

    # ------------------------------------------------------------------ directory

    def _read_at(self, offset: int, n: int) -> bytes:
        self.fp.seek(offset)
        return self.fp.read(n)

    def _read_end(self) -> DirInfo:
        tail_len = min(self.size, _EOCD_LEN + 0xFFFF)
        tail = self._read_at(self.size - tail_len, tail_len)
        pos = tail.rfind(_EOCD)
        while pos >= 0 and pos + _EOCD_LEN > len(tail):
            pos = tail.rfind(_EOCD, 0, pos)
        if pos < 0:
            raise ZipError("not a zip archive (no end-of-central-directory record)")
        eocd = self.size - tail_len + pos
        (_, disk, disk_cd, n_disk, n_total, cd_size, cd_offset, clen) = struct.unpack(
            "<4s4H2LH", tail[pos : pos + _EOCD_LEN])
        notes: list[str] = []
        z64_rec = z64_loc = False
        cd_end = eocd
        if eocd >= _LOC64_LEN:
            loc = self._read_at(eocd - _LOC64_LEN, _LOC64_LEN)
            if loc[:4] == _LOC64:
                z64_loc = True
                _, loc_disk, rec_off, disks = struct.unpack("<4sLQL", loc)
                if loc_disk != 0 or disks > 1:
                    raise ZipError("archive spans several disks (not supported)")
                adjacent = eocd - _LOC64_LEN - _EOCD64_LEN
                rec_pos = None
                for cand in (rec_off, adjacent):
                    if 0 <= cand <= self.size - _EOCD64_LEN and self._read_at(cand, 4) == _EOCD64:
                        rec_pos = cand
                        break
                if rec_pos is None:
                    raise ZipError("ZIP64 locator found but no ZIP64 end-of-central-directory record")
                rec = self._read_at(rec_pos, _EOCD64_LEN)
                (_, _sz, _vm, _vn, disk, disk_cd, n_disk, n_total, cd_size, cd_offset) = struct.unpack(
                    "<4sQ2H2L4Q", rec)
                z64_rec = True
                cd_end = rec_pos
                if rec_pos != rec_off:
                    notes.append(f"ZIP64 record at {rec_pos}, locator says {rec_off}")
        if disk != 0 or disk_cd != 0:
            raise ZipError("archive spans several disks (not supported)")
        cd_start = cd_end - cd_size
        if cd_start < 0:
            raise ZipError("central directory size is larger than the archive")
        delta = cd_start - cd_offset
        wrapped = False
        prepended = 0
        if delta:
            if not z64_rec and delta > 0 and delta % FOUR_GB == 0 and self.size > FOUR_GB:
                wrapped = True
                notes.append("archive is over 4 GB without ZIP64 records: offsets are stored modulo 2**32")
            elif delta > 0:
                prepended = delta
                notes.append(f"{delta} bytes before the archive (offsets shifted)")
            else:
                raise ZipError("central directory offset points past its real position")
        return DirInfo(self.size, eocd, n_total, cd_offset, cd_size, cd_start, z64_rec, z64_loc, prepended,
                       wrapped, clen, notes)

    def _read_directory(self) -> list[ZipEntry]:
        info = self.info
        if self._prefetch is not None:
            self._prefetch(info.cd_start, info.cd_size)
        cd = self._read_at(info.cd_start, info.cd_size)
        if len(cd) != info.cd_size:
            raise ZipError("central directory truncated")
        entries: list[ZipEntry] = []
        p = 0
        high = 0
        prev = -1
        while p + _CEN_LEN <= len(cd):
            if cd[p : p + 4] != _CEN:
                raise ZipError(f"bad central directory entry {len(entries)} (signature)")
            (_, _vm, _vn, flags, method, mtime, mdate, crc, csize, usize, nlen, xlen, clen, _disk, _ia, _ea,
             off) = struct.unpack("<4s6H3L5HLL", cd[p : p + _CEN_LEN])
            raw = cd[p + _CEN_LEN : p + _CEN_LEN + nlen]
            extra = cd[p + _CEN_LEN + nlen : p + _CEN_LEN + nlen + xlen]
            p += _CEN_LEN + nlen + xlen + clen
            if p > len(cd):
                raise ZipError(f"central directory entry {len(entries)} runs past the directory")
            if flags & 0x800:
                try:
                    name = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ZipError(f"entry {len(entries)}: name is not valid UTF-8") from exc
            else:
                name = raw.decode("cp437")
            name = _sanitize(name)
            z64: list[str] = []
            aes: tuple[int, int, int] | None = None
            alt: list[tuple[int, int, int]] = []
            x = extra
            while len(x) >= 4:
                tp, ln = struct.unpack("<HH", x[:4])
                if ln + 4 > len(x):
                    raise ZipError(f"entry {len(entries)}: corrupt extra field {tp:04x}")
                data = x[4 : 4 + ln]
                if tp == 0x0001:
                    full = data
                    try:
                        if usize == 0xFFFFFFFF:
                            (usize,) = struct.unpack("<Q", data[:8])
                            data = data[8:]
                            z64.append("file_size")
                        if csize == 0xFFFFFFFF:
                            (csize,) = struct.unpack("<Q", data[:8])
                            data = data[8:]
                            z64.append("compress_size")
                        if off == 0xFFFFFFFF:
                            (off,) = struct.unpack("<Q", data[:8])
                            z64.append("header_offset")
                    except struct.error as exc:
                        raise ZipError(f"entry {len(entries)}: corrupt ZIP64 extra field") from exc
                    if len(full) >= 24 and z64 != ["file_size", "compress_size", "header_offset"]:
                        # Some writers always store all three; kept as a fallback candidate.
                        u2, c2, o2 = struct.unpack("<3Q", full[:24])
                        alt.append((o2 + info.prepended, c2, u2))
                elif tp == 0x7075 and len(data) >= 5:
                    ver, ncrc = struct.unpack("<BL", data[:5])
                    if ver == 1 and ncrc == binascii.crc32(raw):
                        try:
                            uname = data[5:].decode("utf-8")
                        except UnicodeDecodeError as exc:
                            raise ZipError(f"entry {len(entries)}: corrupt Unicode path field") from exc
                        if uname:
                            name = _sanitize(uname)
                elif tp == 0x9901 and len(data) >= 7:
                    ver, _vendor, strength, real = struct.unpack("<H2sBH", data[:7])
                    aes = (ver, strength, real)
                x = x[4 + ln :]
            if info.offsets_wrapped:
                if off < prev:
                    high += 1
                prev = off
                offs = [off + high * FOUR_GB] + [off + k * FOUR_GB for k in range(self.size // FOUR_GB + 1)]
                offs = [o for o in dict.fromkeys(offs) if o < self.size] or [off + high * FOUR_GB]
            else:
                offs = [off + info.prepended]
            cands = [(o, csize, usize) for o in offs]
            cands += [c for c in alt if c[0] not in offs]
            entries.append(ZipEntry(name, raw, method, flags, crc, csize, usize, offs[0], extra, len(entries),
                                    tuple(z64), aes, tuple(cands), mtime << 16 | mdate))
        if info.entries_declared not in (len(entries), len(entries) % 65536) and not info.offsets_wrapped:
            info.notes.append(f"directory declares {info.entries_declared} entries, holds {len(entries)}")
        return entries

    # ------------------------------------------------------------------ members

    def infolist(self) -> list[ZipEntry]:
        return list(self.entries)

    def namelist(self) -> list[str]:
        return [e.filename for e in self.entries]

    def getinfo(self, name: str) -> ZipEntry:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"no member {name!r} in the archive") from None

    def _local_header(self, offset: int, entry: ZipEntry) -> tuple[int, int] | None:
        """(data start, local method) when a valid local header for ``entry`` is at ``offset``."""
        if offset < 0 or offset + _LOC_LEN > self.size:
            return None
        hdr = self._read_at(offset, _LOC_LEN)
        if len(hdr) != _LOC_LEN or hdr[:4] != _LOC:
            return None
        (_, _v, _flags, method, _t, _d, _crc, _cs, _us, nlen, xlen) = struct.unpack("<4s5H3L2H", hdr)
        name = self._read_at(offset + _LOC_LEN, nlen)
        if name != entry.raw_name:
            return None
        return offset + _LOC_LEN + nlen + xlen, method

    def locate(self, entry: ZipEntry, prefetch_member: bool = True) -> tuple[int, int, int, int]:
        """(local header offset, data start, compressed size, size), checked against the local header."""
        if entry.index in self.located:
            return self.located[entry.index]
        tried = []
        cands = entry.candidates or ((entry.header_offset, entry.compress_size, entry.file_size),)
        for i, (off, csize, usize) in enumerate(cands):
            if self._prefetch is not None:
                if i == 0 and prefetch_member:
                    self._prefetch(off, _LOC_LEN + len(entry.raw_name) + len(entry.extra) + 1024 + csize)
                else:
                    self._prefetch(off, _LOC_LEN + len(entry.raw_name) + 1024)
            got = self._local_header(off, entry)
            tried.append(off)
            if got is not None:
                data_start, _ = got
                if data_start + csize > self.size:
                    raise ZipError(f"{entry.filename}: member runs past the end of the archive")
                if i and self._prefetch is not None and prefetch_member:
                    self._prefetch(off, data_start - off + csize)
                self.located[entry.index] = (off, data_start, csize, usize)
                return off, data_start, csize, usize
        where = ", ".join(str(t) for t in tried[:8])
        raise ZipError(f"{entry.filename}: no local file header with this name at offset(s) {where} "
                       f"(archive {self.size} bytes; zip64 record: {self.info.zip64_record}; "
                       f"offsets wrapped: {self.info.offsets_wrapped})")

    def _chunks(self, start: int, length: int) -> Iterable[bytes]:
        pos, end = start, start + length
        while pos < end:
            n = min(CHUNK, end - pos)
            data = self._read_at(pos, n)
            if len(data) != n:
                raise ZipError("archive ended inside a member")
            yield data
            pos += n

    def extract_to(self, entry: ZipEntry, dst: BinaryIO, pwd: bytes | None = None) -> int:
        """Decode ``entry`` into ``dst``; returns the bytes written. CRC-32 and size are checked."""
        method = entry.real_method
        _, data_start, csize, usize = self.locate(entry)
        dec = _decompressor(method, entry, usize)
        stream: Iterable[bytes] = self._chunks(data_start, csize)
        finish: Callable[[], bytes] = lambda: b""  # noqa: E731
        check_crc = True
        if entry.method == 99:
            if entry.aes is None:
                raise ZipError(f"{entry.filename}: method 99 without the AES extra field")
            ver, strength, _ = entry.aes
            if strength not in KEY_BYTES:
                raise ZipError(f"{entry.filename}: unknown AES strength {strength}")
            if pwd is None:
                raise WrongPassword(f"{entry.filename}: member is AES-encrypted and no password was given")
            stream, finish = _aes_stream(self, entry, data_start, csize, strength, pwd)
            check_crc = ver != 2  # AE-2 stores no CRC; the authentication code covers the data
        elif entry.encrypted:
            if entry.flags & 0x40:
                raise UnsupportedMethod(f"{entry.filename}: strong encryption (PKWARE) is not supported")
            if pwd is None:
                raise WrongPassword(f"{entry.filename}: member is encrypted and no password was given")
            stream = _zipcrypto_stream(stream, pwd, entry)
        crc = 0
        written = 0
        room = usize
        try:
            for chunk in stream:
                out = dec(chunk, room - written)
                crc = binascii.crc32(out, crc)
                written += len(out)
                dst.write(out)
            out = finish()
            if out:
                out = dec(out, room - written)
                crc = binascii.crc32(out, crc)
                written += len(out)
                dst.write(out)
            out = dec(None, room - written)
            crc = binascii.crc32(out, crc)
            written += len(out)
            dst.write(out)
        except AesError as exc:
            raise WrongPassword(f"{entry.filename}: {exc}") from exc
        except (zlib.error, lzma.LZMAError, OSError, EOFError, InflateError) as exc:
            raise ZipError(f"{entry.filename}: {method_name(method)} data is damaged ({exc})") from exc
        if written != usize:
            raise ZipError(f"{entry.filename}: {written} bytes decoded, directory says {usize}")
        if check_crc and crc != entry.CRC:
            raise ZipError(f"{entry.filename}: CRC-32 mismatch (damaged data or wrong password)")
        return written

    def read(self, entry: ZipEntry | str, pwd: bytes | None = None) -> bytes:
        import io

        e = self.getinfo(entry) if isinstance(entry, str) else entry
        buf = io.BytesIO()
        self.extract_to(e, buf, pwd)
        return buf.getvalue()

    # ------------------------------------------------------------------ facts for --diagnose

    def describe(self) -> dict[str, Any]:
        files = [e for e in self.entries if not e.is_dir()]
        methods: dict[str, int] = {}
        enc: dict[str, int] = {}
        for e in files:
            label = f"{e.method} {method_name(e.method)}"
            if e.aes:
                label += f" (AES-{KEY_BYTES.get(e.aes[1], 0) * 8} AE-{e.aes[0]}, inner {e.aes[2]} " \
                         f"{method_name(e.aes[2])})"
            methods[label] = methods.get(label, 0) + 1
            kind = "AES" if e.method == 99 else ("ZipCrypto" if e.encrypted else "none")
            enc[kind] = enc.get(kind, 0) + 1
        z64 = {f: sum(1 for e in files if f in e.zip64) for f in ("file_size", "compress_size", "header_offset")}
        return {
            "archive_bytes": self.size,
            "entries": len(self.entries),
            "files": len(files),
            "folders": len(self.entries) - len(files),
            "methods": dict(sorted(methods.items(), key=lambda kv: -kv[1])),
            "encryption": enc,
            "zip64_record": self.info.zip64_record,
            "zip64_locator": self.info.zip64_locator,
            "zip64_extra_fields": z64,
            "members_beyond_4gb": sum(1 for e in files if e.header_offset >= FOUR_GB),
            "offsets_wrapped": self.info.offsets_wrapped,
            "prepended_bytes": self.info.prepended,
            "utf8_names": sum(1 for e in self.entries if e.flags & 0x800),
            "data_descriptors": sum(1 for e in files if e.flags & 0x08),
            "notes": list(self.info.notes),
        }


# ---------------------------------------------------------------------- decoding helpers


def _decompressor(method: int, entry: ZipEntry, usize: int) -> Callable[[bytes | None, int], bytes]:
    """A function ``(chunk or None at the end, room) -> output``; refuses output beyond ``room``."""
    if method == 0:
        def stored(chunk: bytes | None, room: int) -> bytes:
            out = chunk or b""
            if len(out) > room:
                raise ZipError(f"{entry.filename}: member larger than the directory says")
            return out
        return stored
    if method == 8:
        z = zlib.decompressobj(-15)

        def deflate(chunk: bytes | None, room: int) -> bytes:
            if chunk is None:
                out = z.flush()
            else:
                out = z.decompress(chunk, room + 1)
                while z.unconsumed_tail and len(out) <= room:
                    out += z.decompress(z.unconsumed_tail, room + 1 - len(out))
            if len(out) > room:
                raise ZipError(f"{entry.filename}: member larger than the directory says")
            return out
        return deflate
    if method == 9:
        d64 = Inflate64Decompressor(limit=usize)

        def deflate64(chunk: bytes | None, room: int) -> bytes:
            return d64.flush() if chunk is None else d64.decompress(chunk)
        return deflate64
    obj: Any
    if method == 12:
        obj = bz2.BZ2Decompressor()
    elif method == 14:
        obj = _LzmaZip()
    elif method == 95:
        obj = lzma.LZMADecompressor(lzma.FORMAT_XZ)
    elif method == 93:
        try:
            from compression import zstd  # type: ignore[import-not-found,unused-ignore]
        except ImportError:
            raise UnsupportedMethod(f"{entry.filename}: archive uses zstd (method 93), which the standard "
                                    "library reads from Python 3.14 on; run the fetch with Python 3.14") from None
        obj = zstd.ZstdDecompressor()
    else:
        raise UnsupportedMethod(f"{entry.filename}: archive uses compression method {method} "
                                f"({method_name(method)}), which this reader does not decode")

    def generic(chunk: bytes | None, room: int) -> bytes:
        if chunk is None:
            return b""
        if obj.eof:
            if chunk:
                raise ZipError(f"{entry.filename}: data after the end of the compressed stream")
            return b""
        out: bytes = obj.decompress(chunk, room + 1)
        while not obj.eof and not obj.needs_input and len(out) <= room:
            out += obj.decompress(b"", room + 1 - len(out))
        if len(out) > room:
            raise ZipError(f"{entry.filename}: member larger than the directory says")
        return out
    return generic


class _LzmaZip:
    """LZMA as stored in zip (APPNOTE 5.8.8): 2-byte version, 2-byte properties size, properties,
    then raw LZMA1 data."""

    def __init__(self) -> None:
        self._head = b""
        self._dec: Any = None
        self.eof = False
        self.needs_input = True

    def decompress(self, data: bytes, max_length: int = -1) -> bytes:
        if self._dec is None:
            self._head += data
            if len(self._head) < 4:
                return b""
            psize = struct.unpack("<H", self._head[2:4])[0]
            if len(self._head) < 4 + psize:
                return b""
            props = self._head[4 : 4 + psize]
            filt = lzma._decode_filter_properties(lzma.FILTER_LZMA1, props)  # type: ignore[attr-defined]
            self._dec = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[filt])
            data = self._head[4 + psize :]
            self._head = b""
        out: bytes = self._dec.decompress(data, max_length)
        self.eof = self._dec.eof
        self.needs_input = self._dec.needs_input
        return out


_CRCTAB = [0] * 256
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0xEDB88320 if _c & 1 else _c >> 1
    _CRCTAB[_i] = _c


def _zipcrypto_stream(chunks: Iterable[bytes], pwd: bytes, entry: ZipEntry) -> Iterable[bytes]:
    tab = _CRCTAB
    k0, k1, k2 = 305419896, 591751049, 878082192

    def upd(b: int) -> None:
        nonlocal k0, k1, k2
        k0 = (k0 >> 8) ^ tab[(k0 ^ b) & 0xFF]
        k1 = ((k1 + (k0 & 0xFF)) * 134775813 + 1) & 0xFFFFFFFF
        k2 = (k2 >> 8) ^ tab[(k2 ^ (k1 >> 24)) & 0xFF]

    for ch in pwd:
        upd(ch)
    header = b""
    first = True
    for chunk in chunks:
        out = bytearray(len(chunk))
        for i, c in enumerate(chunk):
            t = k2 | 2
            b = c ^ (((t * (t ^ 1)) >> 8) & 0xFF)
            k0 = (k0 >> 8) ^ tab[(k0 ^ b) & 0xFF]
            k1 = ((k1 + (k0 & 0xFF)) * 134775813 + 1) & 0xFFFFFFFF
            k2 = (k2 >> 8) ^ tab[(k2 ^ (k1 >> 24)) & 0xFF]
            out[i] = b
        if first:
            header += bytes(out[:12])
            out = out[12:]
            if len(header) < 12:
                continue
            first = False
            check = (entry.mod_time >> 24) & 0xFF if entry.flags & 0x08 else (entry.CRC >> 24) & 0xFF
            if header[11] != check:
                raise WrongPassword(f"{entry.filename}: wrong password (ZipCrypto check byte)")
        yield bytes(out)
    if first:
        raise ZipError(f"{entry.filename}: encrypted member shorter than its header")


def _aes_stream(arc: ZipArchive, entry: ZipEntry, start: int, csize: int, strength: int,
                pwd: bytes) -> tuple[Iterable[bytes], Callable[[], bytes]]:
    salt_n = SALT_BYTES[strength]
    if csize < salt_n + 2 + AUTH_BYTES:
        raise ZipError(f"{entry.filename}: AES member too short")
    head = arc._read_at(start, salt_n + 2)
    try:
        dec = WinZipAesDecryptor(pwd, strength, head[:salt_n], head[salt_n:])
    except AesError as exc:
        raise WrongPassword(f"{entry.filename}: {exc}") from exc
    body_start = start + salt_n + 2
    body_len = csize - salt_n - 2 - AUTH_BYTES

    def chunks() -> Iterable[bytes]:
        for c in arc._chunks(body_start, body_len):
            yield dec.update(c)

    def finish() -> bytes:
        return dec.finish(arc._read_at(body_start + body_len, AUTH_BYTES))

    return chunks(), finish
