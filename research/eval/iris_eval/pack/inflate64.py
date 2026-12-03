"""Inflate for Deflate64 (zip method 9), and plain Deflate, in pure Python (standard library only).

Deflate64 ("Enhanced Deflate", PKWARE APPNOTE 4.4.5) is Deflate with three changes: a 64 KiB
window, length code 285 meaning "3 + 16 extra bits" instead of 258, and distance codes 30 and 31
(32769 and 49153, 14 extra bits each). Windows Explorer writes it for large files; the standard
library cannot read it. The only maintained decoder on PyPI with wheels for current Pythons that we
found is LGPL (inflate64), which O4 does not cover, so this small decoder is written here.

It is slow next to zlib (pure Python, a few MB per second), which is fine for the few page images a
data pack takes from an archive. The caller checks the CRC-32 and size of the output.
"""

from __future__ import annotations

_LBASE = (3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163,
          195, 227, 258)
_LEXT = (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0)
_DBASE = (1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073,
          4097, 6145, 8193, 12289, 16385, 24577, 32769, 49153)
_DEXT = (0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14)
_CLORDER = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)


class InflateError(ValueError):
    pass


def _table(lengths: list[int] | tuple[int, ...]) -> tuple[list[int], int]:
    """Lookup table for a canonical Huffman code, indexed by the next ``bits`` input bits
    (least significant first). Entry = symbol << 4 | code length; 0 = no such code."""
    bits = max(lengths) if lengths else 0
    if bits == 0:
        return [0], 0
    count = [0] * 16
    for ln in lengths:
        count[ln] += 1
    count[0] = 0
    nxt = [0] * 16
    code = 0
    for ln in range(1, 16):
        code = (code + count[ln - 1]) << 1
        nxt[ln] = code
    for ln in range(1, 16):
        if nxt[ln] + count[ln] > (1 << ln):
            raise InflateError("over-subscribed Huffman code")
    size = 1 << bits
    tab = [0] * size
    for sym, ln in enumerate(lengths):
        if not ln:
            continue
        c = nxt[ln]
        nxt[ln] += 1
        rev = int(f"{c:0{ln}b}"[::-1], 2)
        entry = sym << 4 | ln
        for j in range(rev, size, 1 << ln):
            tab[j] = entry
    return tab, bits


_FIXED_LIT = _table([8] * 144 + [9] * 112 + [7] * 24 + [8] * 8)
_FIXED_DIST = _table([5] * 32)


def inflate(data: bytes, *, deflate64: bool = True, limit: int | None = None) -> bytes:
    """Decode a raw Deflate64 (or, with ``deflate64=False``, Deflate) stream.

    ``limit``: refuse to produce more than this many bytes (the size the directory declares).
    """
    lbase = _LBASE[:-1] + (3,) if deflate64 else _LBASE
    lext = _LEXT[:-1] + (16,) if deflate64 else _LEXT
    max_dist = 65536 if deflate64 else 32768
    src = data
    n = len(src)
    ip = 0
    buf = 0
    cnt = 0
    out = bytearray()
    final = 0
    while not final:
        if cnt < 64:
            if ip > n + 16:
                raise InflateError("truncated stream")
            chunk = src[ip : ip + 8]
            buf |= int.from_bytes(chunk, "little") << cnt
            cnt += 64
            ip += 8
        final = buf & 1
        btype = (buf >> 1) & 3
        buf >>= 3
        cnt -= 3
        if btype == 0:
            drop = cnt & 7
            buf >>= drop
            cnt -= drop
            ip -= cnt >> 3  # give back whole bytes read ahead
            buf = 0
            cnt = 0
            if ip + 4 > n:
                raise InflateError("truncated stored block")
            ln = src[ip] | src[ip + 1] << 8
            nln = src[ip + 2] | src[ip + 3] << 8
            if ln != (~nln & 0xFFFF):
                raise InflateError("stored block length check failed")
            ip += 4
            if ip + ln > n:
                raise InflateError("truncated stored block")
            out += src[ip : ip + ln]
            ip += ln
        elif btype == 3:
            raise InflateError("invalid block type")
        else:
            if btype == 1:
                (ltab, lbits), (dtab, dbits) = _FIXED_LIT, _FIXED_DIST
            else:
                if cnt < 64:
                    buf |= int.from_bytes(src[ip : ip + 8], "little") << cnt
                    cnt += 64
                    ip += 8
                hlit = (buf & 31) + 257
                hdist = ((buf >> 5) & 31) + 1
                hclen = ((buf >> 10) & 15) + 4
                buf >>= 14
                cnt -= 14
                cl = [0] * 19
                for i in range(hclen):
                    if cnt < 3:
                        buf |= int.from_bytes(src[ip : ip + 8], "little") << cnt
                        cnt += 64
                        ip += 8
                    cl[_CLORDER[i]] = buf & 7
                    buf >>= 3
                    cnt -= 3
                ctab, cbits = _table(cl)
                if not cbits:
                    raise InflateError("empty code-length code")
                cmask = (1 << cbits) - 1
                lens: list[int] = []
                while len(lens) < hlit + hdist:
                    if cnt < 32:
                        if ip > n + 16:
                            raise InflateError("truncated stream")
                        buf |= int.from_bytes(src[ip : ip + 8], "little") << cnt
                        cnt += 64
                        ip += 8
                    e = ctab[buf & cmask]
                    ln = e & 15
                    if not ln:
                        raise InflateError("invalid code-length code")
                    buf >>= ln
                    cnt -= ln
                    sym = e >> 4
                    if sym < 16:
                        lens.append(sym)
                    elif sym == 16:
                        if not lens:
                            raise InflateError("repeat with no previous length")
                        rep = 3 + (buf & 3)
                        buf >>= 2
                        cnt -= 2
                        lens += [lens[-1]] * rep
                    elif sym == 17:
                        rep = 3 + (buf & 7)
                        buf >>= 3
                        cnt -= 3
                        lens += [0] * rep
                    else:
                        rep = 11 + (buf & 127)
                        buf >>= 7
                        cnt -= 7
                        lens += [0] * rep
                if len(lens) > hlit + hdist:
                    raise InflateError("code lengths overrun")
                if not lens[256]:
                    raise InflateError("no end-of-block code")
                ltab, lbits = _table(lens[:hlit])
                dtab, dbits = _table(lens[hlit:])
            lmask = (1 << lbits) - 1
            dmask = (1 << dbits) - 1
            append = out.append
            while True:
                if cnt < 64:
                    if ip > n + 16:
                        raise InflateError("truncated stream")
                    buf |= int.from_bytes(src[ip : ip + 8], "little") << cnt
                    cnt += 64
                    ip += 8
                e = ltab[buf & lmask]
                ln = e & 15
                if not ln:
                    raise InflateError("invalid literal/length code")
                buf >>= ln
                cnt -= ln
                sym = e >> 4
                if sym < 256:
                    append(sym)
                    continue
                if sym == 256:
                    break
                i = sym - 257
                if i >= 29:
                    raise InflateError("invalid length symbol")
                length = lbase[i]
                ex = lext[i]
                if ex:
                    length += buf & ((1 << ex) - 1)
                    buf >>= ex
                    cnt -= ex
                if cnt < 32:
                    buf |= int.from_bytes(src[ip : ip + 8], "little") << cnt
                    cnt += 64
                    ip += 8
                e = dtab[buf & dmask] if dbits else 0
                ln = e & 15
                if not ln:
                    raise InflateError("invalid distance code")
                buf >>= ln
                cnt -= ln
                ds = e >> 4
                if ds >= (32 if deflate64 else 30):
                    raise InflateError("invalid distance symbol")
                dist = _DBASE[ds]
                ex = _DEXT[ds]
                if ex:
                    dist += buf & ((1 << ex) - 1)
                    buf >>= ex
                    cnt -= ex
                start = len(out) - dist
                if start < 0 or dist > max_dist:
                    raise InflateError("distance too far back")
                if length <= dist:
                    out += out[start : start + length]
                else:
                    pattern = out[start:]
                    reps, rem = divmod(length, dist)
                    out += pattern * reps + pattern[:rem]
                if limit is not None and len(out) > limit:
                    raise InflateError("output larger than the declared size")
        if (ip - n) * 8 - cnt > 0:  # consumed bits past the end of the input
            raise InflateError("truncated stream")
        if limit is not None and len(out) > limit:
            raise InflateError("output larger than the declared size")
    return bytes(out)


class Inflate64Decompressor:
    """Decompressor-like wrapper: buffers the member and inflates it at ``flush``."""

    def __init__(self, limit: int | None = None) -> None:
        self._parts: list[bytes] = []
        self._limit = limit

    def decompress(self, data: bytes) -> bytes:
        self._parts.append(bytes(data))
        return b""

    def flush(self) -> bytes:
        return inflate(b"".join(self._parts), deflate64=True, limit=self._limit)
