"""WinZip AES decryption (zip method 99, "AE-1"/"AE-2"), in pure Python (standard library only).

A zip archive protected with a password by WinRAR, 7-Zip (AES-256 option) or WinZip stores each
member with method 99 and an extra field 0x9901 naming the key size and the real compression
method. The standard library opens only the older ZipCrypto scheme. The format (WinZip, "AES
Encryption Information"): per member, ``salt (8/12/16 bytes) | password verifier (2) | data |
authentication code (10)``; keys from PBKDF2-HMAC-SHA1 (1000 iterations); AES in CTR mode with a
little-endian counter starting at 1; HMAC-SHA1 over the encrypted data (first 10 bytes kept).

Only the AES forward cipher is needed (CTR mode). It is checked against the FIPS-197 test vectors
in the tests. Speed is about 1 MB/s, enough for the few pages a data pack takes from an archive.
This decrypts data the person running the fetch has the password for; it protects no secret, so
timing side channels do not matter here.
"""

from __future__ import annotations

import hashlib
import hmac


def _xtime(a: int) -> int:
    a <<= 1
    return (a ^ 0x1B) & 0xFF if a & 0x100 else a


def _sbox() -> list[int]:
    sbox = [0] * 256
    p = q = 1
    while True:
        p = p ^ _xtime(p)  # p * 3
        q ^= q << 1  # q / 3
        q ^= q << 2
        q ^= q << 4
        q &= 0xFF
        if q & 0x80:
            q ^= 0x09
        x = q
        for s in (1, 2, 3, 4):
            x ^= ((q << s) | (q >> (8 - s))) & 0xFF
        sbox[p] = x ^ 0x63
        if p == 1:
            break
    sbox[0] = 0x63
    return sbox


_S = _sbox()
_T0 = [(_xtime(s) << 24) | (s << 16) | (s << 8) | (_xtime(s) ^ s) for s in _S]
_T1 = [((t >> 8) | (t << 24)) & 0xFFFFFFFF for t in _T0]
_T2 = [((t >> 16) | (t << 16)) & 0xFFFFFFFF for t in _T0]
_T3 = [((t >> 24) | (t << 8)) & 0xFFFFFFFF for t in _T0]


class AES:
    """The AES forward cipher (encryption of single 16-byte blocks), 128/192/256-bit keys."""

    def __init__(self, key: bytes) -> None:
        nk = len(key) // 4
        if len(key) not in (16, 24, 32):
            raise ValueError("AES key must be 16, 24 or 32 bytes")
        self.rounds = nk + 6
        w = [int.from_bytes(key[4 * i : 4 * i + 4], "big") for i in range(nk)]
        rcon = 1
        s = _S
        for i in range(nk, 4 * (self.rounds + 1)):
            t = w[i - 1]
            if i % nk == 0:
                t = ((t << 8) | (t >> 24)) & 0xFFFFFFFF
                t = (s[t >> 24] << 24) | (s[(t >> 16) & 255] << 16) | (s[(t >> 8) & 255] << 8) | s[t & 255]
                t ^= rcon << 24
                rcon = _xtime(rcon)
            elif nk > 6 and i % nk == 4:
                t = (s[t >> 24] << 24) | (s[(t >> 16) & 255] << 16) | (s[(t >> 8) & 255] << 8) | s[t & 255]
            w.append(w[i - nk] ^ t)
        self._w = w

    def encrypt_block(self, block: bytes) -> bytes:
        w = self._w
        t0, t1, t2, t3, s = _T0, _T1, _T2, _T3, _S
        a0 = int.from_bytes(block[0:4], "big") ^ w[0]
        a1 = int.from_bytes(block[4:8], "big") ^ w[1]
        a2 = int.from_bytes(block[8:12], "big") ^ w[2]
        a3 = int.from_bytes(block[12:16], "big") ^ w[3]
        k = 4
        for _ in range(self.rounds - 1):
            b0 = t0[a0 >> 24] ^ t1[(a1 >> 16) & 255] ^ t2[(a2 >> 8) & 255] ^ t3[a3 & 255] ^ w[k]
            b1 = t0[a1 >> 24] ^ t1[(a2 >> 16) & 255] ^ t2[(a3 >> 8) & 255] ^ t3[a0 & 255] ^ w[k + 1]
            b2 = t0[a2 >> 24] ^ t1[(a3 >> 16) & 255] ^ t2[(a0 >> 8) & 255] ^ t3[a1 & 255] ^ w[k + 2]
            b3 = t0[a3 >> 24] ^ t1[(a0 >> 16) & 255] ^ t2[(a1 >> 8) & 255] ^ t3[a2 & 255] ^ w[k + 3]
            a0, a1, a2, a3 = b0, b1, b2, b3
            k += 4
        out = bytearray(16)
        for col, (x0, x1, x2, x3) in enumerate(((a0, a1, a2, a3), (a1, a2, a3, a0), (a2, a3, a0, a1),
                                                 (a3, a0, a1, a2))):
            v = ((s[x0 >> 24] << 24) | (s[(x1 >> 16) & 255] << 16) | (s[(x2 >> 8) & 255] << 8)
                 | s[x3 & 255]) ^ w[k + col]
            out[4 * col : 4 * col + 4] = v.to_bytes(4, "big")
        return bytes(out)


SALT_BYTES = {1: 8, 2: 12, 3: 16}
KEY_BYTES = {1: 16, 2: 24, 3: 32}
AUTH_BYTES = 10


class AesError(ValueError):
    pass


class WinZipAesDecryptor:
    """Streaming decryption of one member. Feed the member's bytes after salt and verifier with
    ``update`` (all but the last 10), then ``finish(auth_code)``."""

    def __init__(self, password: bytes, strength: int, salt: bytes, verifier: bytes) -> None:
        if strength not in KEY_BYTES:
            raise AesError(f"unknown AES strength {strength}")
        kl = KEY_BYTES[strength]
        dk = hashlib.pbkdf2_hmac("sha1", password, salt, 1000, 2 * kl + 2)
        if not hmac.compare_digest(dk[2 * kl :], verifier):
            raise AesError("wrong password (AES password verifier does not match)")
        self._aes = AES(dk[:kl])
        self._mac = hmac.new(dk[kl : 2 * kl], digestmod="sha1")
        self._counter = 1
        self._pending = b""

    def _keystream(self, nblocks: int) -> bytes:
        enc = self._aes.encrypt_block
        c = self._counter
        ks = b"".join(enc((c + i).to_bytes(16, "little")) for i in range(nblocks))
        self._counter = c + nblocks
        return ks

    def update(self, data: bytes) -> bytes:
        self._mac.update(data)
        buf = self._pending + data
        whole = len(buf) // 16 * 16
        self._pending = buf[whole:]
        return _xor(buf[:whole], self._keystream(whole // 16))

    def finish(self, auth_code: bytes) -> bytes:
        tail = b""
        if self._pending:
            tail = _xor(self._pending, self._keystream(1)[: len(self._pending)])
            self._pending = b""
        if not hmac.compare_digest(self._mac.digest()[:AUTH_BYTES], auth_code):
            raise AesError("AES authentication code does not match (damaged data or wrong password)")
        return tail


def _xor(a: bytes, b: bytes) -> bytes:
    if not a:
        return b""
    return (int.from_bytes(a, "big") ^ int.from_bytes(b[: len(a)], "big")).to_bytes(len(a), "big")
