"""A tiny Deflate64 *encoder* for tests: one fixed-Huffman block from a list of literals and
(length, distance) matches. It exists only to build synthetic archives that use what Deflate64 adds
to Deflate (length code 285 with 16 extra bits, distance codes 30 and 31)."""

from __future__ import annotations

_LBASE = (3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163,
          195, 227, 3)
_LEXT = (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 16)
_DBASE = (1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073,
          4097, 6145, 8193, 12289, 16385, 24577, 32769, 49153)
_DEXT = (0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14)


class _Bits:
    def __init__(self) -> None:
        self.acc = 0
        self.n = 0
        self.out = bytearray()

    def put(self, value: int, nbits: int) -> None:  # LSB first
        self.acc |= value << self.n
        self.n += nbits
        while self.n >= 8:
            self.out.append(self.acc & 255)
            self.acc >>= 8
            self.n -= 8

    def huff(self, code: int, nbits: int) -> None:  # Huffman codes go MSB first
        self.put(int(f"{code:0{nbits}b}"[::-1], 2), nbits)

    def done(self) -> bytes:
        if self.n:
            self.out.append(self.acc & 255)
        return bytes(self.out)


def _lit(b: _Bits, sym: int) -> None:
    if sym < 144:
        b.huff(0x30 + sym, 8)
    elif sym < 256:
        b.huff(0x190 + sym - 144, 9)
    elif sym < 280:
        b.huff(sym - 256, 7)
    else:
        b.huff(0xC0 + sym - 280, 8)


def _code(value: int, base: tuple[int, ...], ext: tuple[int, ...]) -> tuple[int, int, int]:
    for i in range(len(base) - 1, -1, -1):
        if base[i] <= value < base[i] + (1 << ext[i]):
            return i, value - base[i], ext[i]
    raise ValueError(value)


def encode(ops: list[bytes | tuple[int, int]]) -> bytes:
    """``ops``: literal byte strings and (length, distance) copies."""
    b = _Bits()
    b.put(1, 1)  # final block
    b.put(1, 2)  # fixed Huffman
    for op in ops:
        if isinstance(op, bytes):
            for ch in op:
                _lit(b, ch)
            continue
        length, dist = op
        if not 3 <= length <= 65538 or not 1 <= dist <= 65536:
            raise ValueError(op)
        if length > 258:
            i, extra, ne = 28, length - 3, 16
        else:
            i, extra, ne = _code(length, _LBASE[:-1], _LEXT[:-1])
        _lit(b, 257 + i)
        if ne:
            b.put(extra, ne)
        di, dextra, dne = _code(dist, _DBASE, _DEXT)
        b.huff(di, 5)
        if dne:
            b.put(dextra, dne)
    _lit(b, 256)
    return b.done()


def expand(ops: list[bytes | tuple[int, int]]) -> bytes:
    out = bytearray()
    for op in ops:
        if isinstance(op, bytes):
            out += op
        else:
            length, dist = op
            for _ in range(length):
                out.append(out[-dist])
    return bytes(out)
