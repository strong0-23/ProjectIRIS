"""Build synthetic zip archives byte by byte for reader tests: members at chosen offsets (so a
sparse file can hold members beyond 4 GB without using the disk, on NTFS too), ZIP64 records and extra fields,
or a > 4 GB archive *without* ZIP64 (offsets stored modulo 2**32), any method number, extra
fields such as 0x7075 or 0x9901. Content is synthetic."""

from __future__ import annotations

import binascii
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO


@dataclass
class Member:
    name: str
    data: bytes  # stored payload as written (already compressed / encrypted)
    size: int  # uncompressed size
    crc: int
    method: int = 0
    offset: int | None = None  # where the local header goes (None: right after the previous member)
    flags: int = 0
    extra_cd: bytes = b""
    extra_local: bytes = b""
    raw_name: bytes | None = None
    mod_time: int = 0


def stored(name: str, data: bytes, **kw: object) -> Member:
    return Member(name, data, len(data), binascii.crc32(data), 0, **kw)  # type: ignore[arg-type]


def deflated(name: str, data: bytes, **kw: object) -> Member:
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    return Member(name, c.compress(data) + c.flush(), len(data), binascii.crc32(data), 8, **kw)  # type: ignore[arg-type]


def make_sparse(f: IO[bytes]) -> None:
    """Let the gaps of ``f`` take no disk space. Linux and macOS file systems do this by themselves;
    NTFS fills a gap with real zeros unless the file is marked sparse first."""
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        fsctl_set_sparse = 0x000900C4
        control = ctypes.WinDLL("kernel32", use_last_error=True).DeviceIoControl
        control.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID,
                            wintypes.DWORD, wintypes.LPDWORD, wintypes.LPVOID]
        done = wintypes.DWORD()
        if not control(msvcrt.get_osfhandle(f.fileno()), fsctl_set_sparse, None, 0, None, 0, ctypes.byref(done), None):
            raise ctypes.WinError(ctypes.get_last_error())


def bytes_on_disk(path: Path) -> int:
    """Disk space the file takes, which for a sparse file is far less than its size."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        size = ctypes.WinDLL("kernel32", use_last_error=True).GetCompressedFileSizeW
        size.argtypes, size.restype = [wintypes.LPCWSTR, wintypes.LPDWORD], wintypes.DWORD
        high = wintypes.DWORD()
        low = size(str(path), ctypes.byref(high))
        if low == 0xFFFFFFFF and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        return int(high.value << 32 | low)
    return path.stat().st_blocks * 512


@dataclass
class Built:
    path: Path
    size: int
    offsets: dict[str, int] = field(default_factory=dict)


def build(path: Path, members: list[Member], *, zip64: bool = False, comment: bytes = b"",
          prefix: bytes = b"") -> Built:
    """Write the archive to ``path`` (sparse where offsets jump). ``zip64``: write ZIP64 records
    and extra fields for every value over 32 bits; without it, values over 32 bits are stored
    modulo 2**32 (as some writers do)."""
    offsets: dict[str, int] = {}
    cd = bytearray()
    with path.open("wb") as f:
        make_sparse(f)
        f.write(prefix)
        pos = len(prefix)
        for m in members:
            if m.offset is not None:
                pos = m.offset + len(prefix)
            f.seek(pos)
            offsets[m.name] = pos
            raw = m.raw_name if m.raw_name is not None else m.name.encode("utf-8")
            flags = m.flags | (0x800 if m.raw_name is None and not m.name.isascii() else 0)
            big = zip64 and (len(m.data) >= 0xFFFFFFFF or m.size >= 0xFFFFFFFF)
            lextra = m.extra_local + (struct.pack("<HHQQ", 1, 16, m.size, len(m.data)) if big else b"")
            f.write(struct.pack("<4s5H3L2H", b"PK\x03\x04", 45 if zip64 else 20, flags, m.method,
                                m.mod_time >> 16, m.mod_time & 0xFFFF, m.crc,
                                0xFFFFFFFF if big else len(m.data) & 0xFFFFFFFF,
                                0xFFFFFFFF if big else m.size & 0xFFFFFFFF, len(raw), len(lextra)))
            f.write(raw + lextra + m.data)
            rel = pos - len(prefix)
            z = b""
            usize, csize, off = m.size, len(m.data), rel
            if zip64:
                vals = []
                if usize >= 0xFFFFFFFF:
                    vals.append(usize)
                    usize = 0xFFFFFFFF
                if csize >= 0xFFFFFFFF:
                    vals.append(csize)
                    csize = 0xFFFFFFFF
                if off >= 0xFFFFFFFF:
                    vals.append(off)
                    off = 0xFFFFFFFF
                if vals:
                    z = struct.pack("<HH", 1, 8 * len(vals)) + b"".join(struct.pack("<Q", v) for v in vals)
            cextra = z + m.extra_cd
            cd += struct.pack("<4s6H3L5HLL", b"PK\x01\x02", 45 if zip64 else 20, 45 if zip64 else 20, flags,
                              m.method, m.mod_time >> 16, m.mod_time & 0xFFFF, m.crc, csize & 0xFFFFFFFF,
                              usize & 0xFFFFFFFF, len(raw), len(cextra), 0, 0, 0, 0, off & 0xFFFFFFFF)
            cd += raw + cextra
            pos = pos + 30 + len(raw) + len(lextra) + len(m.data)
        f.seek(pos)
        cd_off = pos - len(prefix)
        f.write(cd)
        end = pos + len(cd)
        n = len(members)
        if zip64:
            rec_off = end - len(prefix)
            f.write(struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, n, n, len(cd), cd_off))
            f.write(struct.pack("<4sLQL", b"PK\x06\x07", 0, rec_off, 1))
            f.write(struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, min(n, 0xFFFF), min(n, 0xFFFF),
                                min(len(cd), 0xFFFFFFFF), 0xFFFFFFFF if cd_off >= 0xFFFFFFFF else cd_off,
                                len(comment)) + comment)
        else:
            f.write(struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, n & 0xFFFF, n & 0xFFFF, len(cd),
                                cd_off & 0xFFFFFFFF, len(comment)) + comment)
        size = f.tell()
    return Built(path, size, offsets)
