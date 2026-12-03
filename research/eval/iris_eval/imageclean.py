"""Clean copies of private photos: orientation applied, EXIF and every other metadata removed.

Rule ``iris-clean/1``. The original photo is only read, never modified. The copy carries the
pixels and nothing else:

- **JPEG, upright** (no EXIF orientation, or orientation 1): copied losslessly at byte level,
  keeping only the segments a decoder needs (quantisation and Huffman tables, frame and scan
  headers, restart interval, a JFIF ``APP0`` and an Adobe ``APP14`` colour-transform marker) and
  the compressed image data up to the end-of-image marker. Dropped: ``APP1`` (EXIF with GPS, XMP),
  ``APP2`` (ICC profile, multi-picture index), ``APP3``-``APP13``, ``APP15``, comments, and
  anything after the end-of-image marker (appended previews, depth maps, vendor trailers).
  The copy is then decoded and compared with the original: the pixels must be identical.
- **JPEG with an orientation**: rotated/flipped as EXIF says, re-encoded with the original's
  quantisation tables and chroma subsampling, no metadata.
- **Other formats** (PNG, TIFF, WebP): orientation applied, saved as PNG (lossless) with no
  metadata chunks.
- Formats Pillow cannot open (e.g. HEIC without a plug-in) are refused, never copied as they are.

Every copy is re-opened and checked: no EXIF, no ICC profile, no XMP, no text chunks.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageOps, JpegImagePlugin, UnidentifiedImageError

CLEAN_RULE = "iris-clean/1"
GPS_IFD = 0x8825
ORIENTATION = 0x0112
# Markers kept in an upright JPEG: SOF0-SOF15 (incl. DHT C4, DAC CC), DQT, DRI, SOS.
_KEEP = set(range(0xC0, 0xD0)) | {0xDB, 0xDD}


class CleanError(ValueError):
    pass


def has_gps(path: Path) -> bool | None:
    """True when the photo's EXIF holds GPS data; None when the file cannot be opened."""
    try:
        with Image.open(path) as im:
            gps = im.getexif().get_ifd(GPS_IFD)
            return bool(gps)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return None


def strip_jpeg(data: bytes) -> bytes:
    """An upright JPEG without metadata segments or trailing data (see the module text)."""
    if data[:2] != b"\xff\xd8":
        raise CleanError("not a JPEG")
    out = bytearray(b"\xff\xd8")
    i = 2
    n = len(data)
    while True:
        while i < n and data[i] == 0xFF and i + 1 < n and data[i + 1] == 0xFF:
            i += 1  # fill bytes
        if i + 4 > n or data[i] != 0xFF:
            raise CleanError("damaged JPEG (marker expected)")
        marker = data[i + 1]
        seg_len = int.from_bytes(data[i + 2 : i + 4], "big")
        seg = data[i : i + 2 + seg_len]
        if len(seg) != 2 + seg_len:
            raise CleanError("damaged JPEG (segment runs past the end)")
        if marker == 0xDA:  # start of scan: copy image data up to the end-of-image marker
            j = i + 2 + seg_len
            while True:
                k = data.find(b"\xff", j)
                if k < 0 or k + 1 >= n:
                    raise CleanError("damaged JPEG (no end-of-image marker)")
                nxt = data[k + 1]
                if nxt == 0xD9:
                    out += data[i : k + 2]
                    return bytes(out)
                if nxt == 0x00 or 0xD0 <= nxt <= 0xD7 or nxt == 0xFF:
                    j = k + 1
                    continue
                # another marker between scans (progressive JPEG): keep only what decoders need
                m_len = int.from_bytes(data[k + 2 : k + 4], "big")
                if nxt == 0xDA or nxt in _KEEP:
                    j = k + 2 + m_len
                    continue
                out += data[i:k]  # keep what came before, drop this segment, go on after it
                i = k + 2 + m_len
                j = i
                if data[i : i + 1] != b"\xff":
                    raise CleanError("damaged JPEG (marker expected between scans)")
        keep = marker in _KEEP
        if marker == 0xE0 and seg[4:9] == b"JFIF\x00":
            keep = True
        elif marker == 0xEE and seg[4:9] == b"Adobe":
            keep = True
        if keep:
            out += seg
        i += 2 + seg_len


def _check_clean(data: bytes) -> None:
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        if len(im.getexif()):
            raise CleanError("metadata still present after cleaning (EXIF)")
        for key in ("icc_profile", "exif", "xmp", "XML:com.adobe.xmp", "comment", "photoshop"):
            if im.info.get(key):
                raise CleanError(f"metadata still present after cleaning ({key})")
        if getattr(im, "text", None):
            raise CleanError("metadata still present after cleaning (text chunks)")


def clean_bytes(src: Path) -> tuple[bytes, str]:
    """The clean copy of ``src`` and its file suffix (``.jpg`` or ``.png``)."""
    try:
        im = Image.open(src)
    except (UnidentifiedImageError, OSError) as exc:
        raise CleanError(f"cannot open {src.suffix or 'this'} photos to remove their metadata "
                         f"({exc.__class__.__name__}); convert them to JPEG or PNG") from exc
    with im:
        fmt = im.format
        orientation = im.getexif().get(ORIENTATION, 1)
        if fmt == "JPEG" and orientation in (1, 0, None):
            data = strip_jpeg(src.read_bytes())
            with Image.open(io.BytesIO(data)) as copy:
                if copy.size != im.size or copy.tobytes() != im.tobytes():
                    raise CleanError("JPEG pixels changed while removing metadata")
            suffix = ".jpg"
        elif fmt == "JPEG":
            upright = ImageOps.exif_transpose(im)
            upright.info = {}
            buf = io.BytesIO()
            kw: dict[str, object] = {"quality": 95}
            q = getattr(im, "quantization", None)
            if q:
                kw = {"qtables": q}
                sampling = JpegImagePlugin.get_sampling(im)
                if sampling != -1:
                    kw["subsampling"] = sampling
            upright.save(buf, "JPEG", **kw)
            data = buf.getvalue()
            suffix = ".jpg"
        else:
            upright = ImageOps.exif_transpose(im)
            if upright.mode not in ("1", "L", "LA", "I", "I;16", "P", "RGB", "RGBA"):
                upright = upright.convert("RGB")
            upright.info = {}
            buf = io.BytesIO()
            upright.save(buf, "PNG")
            data = buf.getvalue()
            suffix = ".png"
    _check_clean(data)
    return data, suffix


def clean_copy(src: Path, dest_dir: Path, key: str) -> Path:
    """Write (once) and return the clean copy of ``src`` as ``dest_dir/<key>.<jpg|png>``.

    ``key`` should identify the photo's content (its sha256), so an edited photo gets a new copy.
    """
    for suffix in (".jpg", ".png"):
        cached = dest_dir / f"{key}{suffix}"
        if cached.is_file():
            return cached
    data, suffix = clean_bytes(src)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"{key}{suffix}"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out
