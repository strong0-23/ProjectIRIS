"""PaddlePaddle's official ONNX models run with ONNX Runtime directly (research only; DECISIONS E23).

No paddleocr, paddlex or paddlepaddle is installed or imported: this module downloads the official
``PaddlePaddle/<name>_onnx`` files from Hugging Face (Apache-2.0, pinned below by commit, size and
SHA-256), feeds them with ONNX Runtime, and does the pre- and post-processing itself with NumPy,
OpenCV and pyclipper. The processing follows PaddleX 3.8.0 (Apache-2.0, tag ``v3.8.0``, commit
3ea596013bb90ae001ee4aa706814559a3432e3e; read, not installed) and each model's own
``inference.yml``; where this module does something simpler than PaddleX, the reader that uses it
says so.

- ``fetch(names, models_dir)``: licence tag checked against O4, pinned commit, SHA-256 verified on
  every load; a file that differs is refused. With ``HF_HUB_OFFLINE=1`` nothing is downloaded.
- ``TextDetector`` (DB), ``TextRecognizer`` (CTC) and ``read_lines`` (the text pipeline: detect, sort,
  crop, turn upside-down lines, recognise).
- ``Classifier`` (line, table and table-type labels), ``BoxDetector`` (layout, regions, table cells),
  ``TableStructure`` (SLANet / SLANeXt).

Images are OpenCV BGR arrays, boxes ``[x0, y0, x1, y1]`` in pixels of the image passed in.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import irisdoc

O4_LICENCES = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause"}
HUB = "https://huggingface.co"
PADDLEX_REFERENCE = "PaddleX v3.8.0 (3ea596013bb90ae001ee4aa706814559a3432e3e)"


@dataclass(frozen=True)
class Pin:
    """One official ONNX repository: commit, SHA-256 and size of ``inference.onnx``, SHA-256 of
    ``inference.yml``."""

    revision: str
    onnx_sha256: str
    onnx_size: int
    yml_sha256: str

    def repo(self, name: str) -> str:
        return f"PaddlePaddle/{name}_onnx"


# Read from the Hugging Face API on 15 Dec 2026; every repository's licence tag is apache-2.0.
PINS: dict[str, Pin] = {
    "PP-OCRv6_tiny_det": Pin(
        "2ba1506c0380b8f0b03dd142459aac66d4421f6c",
        "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8", 1780590,
        "3ac018be6f97499a08faa3bbdeb33640968d9307f6736d152902747a9f259593"),
    "PP-OCRv6_tiny_rec": Pin(
        "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30",
        "9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6", 4462639,
        "66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1"),
    "PP-OCRv6_small_det": Pin(
        "28fe5895c24fd108c19eb3e8479f4ab385fbfc62",
        "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e", 9880512,
        "193f435274bf9f0b5f71a929bbfbcf148282df7e633b34e7c373e8f44741b516"),
    "PP-OCRv6_small_rec": Pin(
        "b8f84f0b80c529de40b4fbb3544b84fa7233a513",
        "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634", 21159378,
        "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1"),
    "PP-OCRv6_medium_det": Pin(
        "61323801669c338b7891481ec7bac61ce31b576a",
        "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1", 62032837,
        "7298d5ead546584af2504d03355f881ac7a7bc0eb1e282d3e159277c1d0af871"),
    "PP-OCRv6_medium_rec": Pin(
        "50c7eacafc52fa7bcf4194e8cd08e46f8558504b",
        "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba", 76554979,
        "991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129"),
    "PP-LCNet_x1_0_textline_ori": Pin(
        "7fdcf3cf7061163eda7183b224aa334bd33068f7",
        "38aa97cd4be591e0ad304e659f07ba30d946f27a63315433f6659c69c8778345", 6777816,
        "8d5120d0e1a30a9df7ed46aa9119da3796ed066777089d1c1d705f132d5e90f9"),
    "PP-DocLayout_plus-L": Pin(
        "feb74619326f634e0e883218598096a3733ad9f7",
        "77afb2caa74dd13240d087d2eced91d7fcd2caebd16006a0a66162fc8707ff0e", 129736329,
        "d60f782a16f96afb27e8280399899a94c3e9ffc694ffb2f913ea00af1c522f1e"),
    "PP-DocBlockLayout": Pin(
        "bcbfaadf1a9b7197def8c01337cd5bbbef261fbd",
        "faeca9767c960700376a3dfc3cad1d2cdce3bb035b06287a69806e7430938288", 129353461,
        "3d3d5035825b1a2de3348c646e463798d85b9f8c7c5155a81757172261036e1b"),
    "PP-LCNet_x1_0_table_cls": Pin(
        "605f623b09f67a562bae77e781d5d5266f14905a",
        "f8e4cb1b58a29bebd36852edcb238b53e0acefa75116a8a4db443f13dbc72b0b", 6777817,
        "891b1f4b0ccddaf6aca0fce8c8a38e5ab5da9f62fb9adaa7c75e161ee03bb787"),
    "PP-LCNet_x1_0_doc_ori": Pin(
        "7330ab7039123e46af2dc03154b9969aa412c61d",
        "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92", 6788069,
        "9e195eb729a8173588cd0e8a852c8b373aa606e79e77b4ac7d8346f5426caf26"),
    "SLANeXt_wired": Pin(
        "04356de883011f433f83e5098793f3a501a9af6e",
        "0a6e063b56e35a434eb6669eb2342113c6bd76a6ce5acaa0331f370c9e00732f", 367743373,
        "abbbd1b4dc6b1a2e9cd34c035514da53a1a6b1ec267292b0b8802025650a33bf"),
    "SLANet_plus": Pin(
        "7dbe640e127602bf506815e822c09758de73c482",
        "7790c0c13ce064782c9d22ebeb16b4da8216f83d3ba576da962c106ef58386da", 7782138,
        "8a6372d3269a6f112fe13a2da7952a84da6e112c10a3146cbb43de5bd01d19fa"),
    "RT-DETR-L_wired_table_cell_det": Pin(
        "b2c0720b5fe6f1c0dd40f8a7993a3f28e04252f8",
        "bf5490020512a31f43813d90feadae9526a2c3474ffe807571f2c23594f5958f", 129353461,
        "edf6d6180f2b9e3e666c744ee5ded38a72c6ef9056cd193250e3e55ba268acef"),
}


# --------------------------------------------------------------------------- download


def _get(url: str) -> Any:
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=120)


def _licence(repo: str, revision: str) -> str:
    with _get(f"{HUB}/api/models/{repo}/revision/{revision}") as r:
        info = json.load(r)
    return str((info.get("cardData") or {}).get("license") or "").lower()


def _download(url: str, dst: Path, sha256: str) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    with _get(url) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    got = irisdoc.sha256_file(tmp)
    if got != sha256:
        tmp.unlink()
        raise SystemExit(f"{dst.parent.name}/{dst.name}: sha256 {got} differs from the pinned {sha256}")
    os.replace(tmp, dst)


def fetch(names: Sequence[str], models_dir: Path) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    """Download what is missing, verify every file, return the folder of each model and its record."""
    paths: dict[str, Path] = {}
    records: list[dict[str, Any]] = []
    for name in names:
        pin = PINS[name]
        repo = pin.repo(name)
        folder = models_dir / f"{name}_onnx"
        wanted = {"inference.onnx": pin.onnx_sha256, "inference.yml": pin.yml_sha256}
        missing = [f for f in wanted if not (folder / f).is_file()]
        if missing:
            if os.environ.get("HF_HUB_OFFLINE") == "1":
                raise SystemExit(f"{repo}: not downloaded yet and HF_HUB_OFFLINE=1 (run --fetch-only first)")
            lic = _licence(repo, pin.revision)
            if lic not in O4_LICENCES:
                raise SystemExit(f"{repo}: licence tag {lic!r} is not on the O4 list; not downloaded (Decision needed)")
            folder.mkdir(parents=True, exist_ok=True)
            for f in missing:
                _download(f"{HUB}/{repo}/resolve/{pin.revision}/{f}", folder / f, wanted[f])
        for f, sha in wanted.items():
            got = irisdoc.sha256_file(folder / f)
            if got != sha:
                raise SystemExit(f"{repo}/{f}: sha256 {got} differs from the pinned {sha}")
        paths[name] = folder
        records.append({"name": repo, "version": pin.revision, "licence": "Apache-2.0",
                        "sizeBytes": sum((folder / f).stat().st_size for f in wanted),
                        "files": [{"path": f, "size": (folder / f).stat().st_size, "sha256": s}
                                  for f, s in wanted.items()]})
    return paths, records


def session(folder: Path) -> Any:
    """ONNX Runtime session on the CPU (the only provider in the MIT ``onnxruntime`` wheel)."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(folder / "inference.onnx"), opts, providers=["CPUExecutionProvider"])


def config(folder: Path) -> dict[str, Any]:
    import yaml

    with (folder / "inference.yml").open(encoding="utf-8") as f:
        return dict(yaml.safe_load(f))


# --------------------------------------------------------------------------- images


def read_image(path: Path) -> Any:
    """BGR array; decoded with Pillow so the size matches ``irisdoc.image_size`` (no EXIF turn)."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"))[:, :, ::-1])


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _chw(img: Any, mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD) -> Any:
    import numpy as np

    x = (img.astype(np.float32) / 255.0 - np.array(mean, np.float32)) / np.array(std, np.float32)
    return x.transpose(2, 0, 1).astype(np.float32)


# --------------------------------------------------------------------------- text detection (DB)


def det_size(h: int, w: int, limit_side: int, limit_type: str, max_side: int = 4000) -> tuple[int, int]:
    """Network input size (h, w): multiples of 32 after the side limit (PaddleX ``DetResizeForTest``)."""
    ratio = 1.0
    if limit_type == "min" and min(h, w) < limit_side:
        ratio = limit_side / min(h, w)
    elif limit_type == "max" and max(h, w) > limit_side:
        ratio = limit_side / max(h, w)
    rh, rw = int(h * ratio), int(w * ratio)
    if max(rh, rw) > max_side:
        k = max_side / max(rh, rw)
        rh, rw = int(rh * k), int(rw * k)
    return max(int(round(rh / 32) * 32), 32), max(int(round(rw / 32) * 32), 32)


def quad_order(points: Any) -> Any:
    """Four corners -> top-left, top-right, bottom-right, bottom-left."""
    import numpy as np

    p = sorted((list(map(float, q)) for q in points), key=lambda q: q[0])
    tl, bl = (p[0], p[1]) if p[1][1] > p[0][1] else (p[1], p[0])
    tr, br = (p[2], p[3]) if p[3][1] > p[2][1] else (p[3], p[2])
    return np.array([tl, tr, br, bl], dtype=np.float32)


class TextDetector:
    def __init__(self, folder: Path, limit_side: int, limit_type: str, thresh: float, box_thresh: float,
                 unclip_ratio: float, max_candidates: int = 3000) -> None:
        self.s = session(folder)
        self.limit_side, self.limit_type = limit_side, limit_type
        self.thresh, self.box_thresh, self.unclip_ratio = thresh, box_thresh, unclip_ratio
        self.max_candidates = max_candidates

    def __call__(self, img: Any) -> list[Any]:
        import cv2
        import numpy as np

        h, w = img.shape[:2]
        src = img
        if h + w < 64:  # tiny crops are padded to at least 32 x 32, as PaddleX does
            src = np.zeros((max(32, h), max(32, w), 3), np.uint8)
            src[:h, :w] = img
        rh, rw = det_size(src.shape[0], src.shape[1], self.limit_side, self.limit_type)
        x = _chw(cv2.resize(src, (rw, rh)))[None]
        prob = self.s.run(None, {self.s.get_inputs()[0].name: x})[0][0, 0]
        return self.boxes(prob, src.shape[1], src.shape[0])

    def boxes(self, prob: Any, width: int, height: int) -> list[Any]:
        """Probability map -> quads (top-left first) in image pixels."""
        import cv2
        import numpy as np

        ph, pw = prob.shape
        contours = cv2.findContours((prob > self.thresh).astype(np.uint8) * 255, cv2.RETR_LIST,
                                    cv2.CHAIN_APPROX_SIMPLE)[-2]
        out = []
        for contour in contours[: self.max_candidates]:
            rect = cv2.minAreaRect(contour)
            if min(rect[1]) < 3:
                continue
            quad = quad_order(cv2.boxPoints(rect))
            if self._score(prob, quad) < self.box_thresh:
                continue
            grown = self._unclip(quad)
            if grown is None:
                continue
            rect = cv2.minAreaRect(grown)
            if min(rect[1]) < 5:
                continue
            quad = quad_order(cv2.boxPoints(rect))
            quad[:, 0] = np.clip(np.round(quad[:, 0] * width / pw), 0, width)
            quad[:, 1] = np.clip(np.round(quad[:, 1] * height / ph), 0, height)
            out.append(quad)
        return out

    @staticmethod
    def _score(prob: Any, quad: Any) -> float:
        import cv2
        import numpy as np

        h, w = prob.shape
        x0, x1 = (int(np.clip(v, 0, w - 1)) for v in (math.floor(quad[:, 0].min()), math.ceil(quad[:, 0].max())))
        y0, y1 = (int(np.clip(v, 0, h - 1)) for v in (math.floor(quad[:, 1].min()), math.ceil(quad[:, 1].max())))
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(mask, [(quad - [x0, y0]).astype(np.int32)], 1)
        return float(cv2.mean(prob[y0: y1 + 1, x0: x1 + 1].astype(np.float32), mask)[0])

    def _unclip(self, quad: Any) -> Any:
        import cv2
        import numpy as np
        import pyclipper

        length = cv2.arcLength(quad, True)
        if length <= 0:
            return None
        off = pyclipper.PyclipperOffset()
        off.AddPath(quad.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        paths = off.Execute(cv2.contourArea(quad) * self.unclip_ratio / length)
        return np.array(paths[0], dtype=np.float32) if paths else None


def sort_quads(quads: list[Any]) -> list[Any]:
    """Top to bottom, then left to right within 10 pixels of height (PaddleX ``SortQuadBoxes``)."""
    q = sorted(quads, key=lambda b: (b[0][1], b[0][0]))
    for i in range(len(q) - 1):
        for j in range(i, -1, -1):
            if abs(q[j + 1][0][1] - q[j][0][1]) < 10 and q[j + 1][0][0] < q[j][0][0]:
                q[j], q[j + 1] = q[j + 1], q[j]
            else:
                break
    return q


def crop_quad(img: Any, quad: Any) -> Any:
    """Perspective crop of one text line; a crop 1.5x taller than wide is turned upright. None if empty."""
    import cv2
    import numpy as np

    p = quad_order(cv2.boxPoints(cv2.minAreaRect(np.array(quad).astype(np.int32))))
    w = int(max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[2] - p[3])))
    h = int(max(np.linalg.norm(p[0] - p[3]), np.linalg.norm(p[1] - p[2])))
    if w < 1 or h < 1:
        return None
    m = cv2.getPerspectiveTransform(p, np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32))
    out = cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.ascontiguousarray(np.rot90(out)) if h / w >= 1.5 else out


# --------------------------------------------------------------------------- classification


class Classifier:
    """PP-LCNet classifiers: resize (fixed size, or shortest side 256 + centre crop 224), top label."""

    def __init__(self, folder: Path) -> None:
        self.s = session(folder)
        cfg = config(folder)
        ops = {k: v for op in cfg["PreProcess"]["transform_ops"] for k, v in op.items()}
        self.size: list[int] | None = ops["ResizeImage"].get("size")
        self.short: int | None = ops["ResizeImage"].get("resize_short")
        self.crop: int | None = (ops.get("CropImage") or {}).get("size")
        self.labels = [str(v) for v in cfg["PostProcess"]["Topk"]["label_list"]]

    def prepare(self, img: Any) -> Any:
        import cv2

        rgb = img[:, :, ::-1]
        if self.size:
            return _chw(cv2.resize(rgb, (self.size[0], self.size[1])))
        h, w = rgb.shape[:2]
        k = (self.short or 256) / min(h, w)
        rgb = cv2.resize(rgb, (round(w * k), round(h * k)))
        if self.crop:
            h, w = rgb.shape[:2]
            x, y = max(0, (w - self.crop) // 2), max(0, (h - self.crop) // 2)
            rgb = rgb[y: y + self.crop, x: x + self.crop]
        return _chw(rgb)

    def __call__(self, imgs: Sequence[Any], batch: int = 8) -> list[tuple[str, float]]:
        import numpy as np

        out: list[tuple[str, float]] = []
        for i in range(0, len(imgs), batch):
            x = np.stack([self.prepare(im) for im in imgs[i: i + batch]])
            for p in self.s.run(None, {self.s.get_inputs()[0].name: x})[0]:
                k = int(np.argmax(p))
                out.append((self.labels[k], float(p[k])))
        return out


# --------------------------------------------------------------------------- text recognition (CTC)


def ctc_decode(probs: Any, chars: Sequence[str]) -> tuple[str, list[float]]:
    """(T, C) probabilities -> text and one probability per character; ``chars[0]`` is the blank."""
    idx = probs.argmax(axis=-1)
    text: list[str] = []
    conf: list[float] = []
    prev = 0
    for t, i in enumerate(int(v) for v in idx):
        if i != 0 and i != prev and i < len(chars):
            text.append(chars[i])
            conf.extend([float(probs[t, i])] * len(chars[i]))
        prev = i
    return "".join(text), conf


class TextRecognizer:
    def __init__(self, folder: Path) -> None:
        self.s = session(folder)
        self.chars = ["", *(str(c) for c in config(folder)["PostProcess"]["character_dict"]), " "]

    @staticmethod
    def prepare(img: Any, max_width: int = 3200) -> Any:
        import cv2
        import numpy as np

        h, w = img.shape[:2]
        tw = min(max_width, max(1, math.ceil(48 * w / h)))
        x = cv2.resize(img, (tw, 48)).astype(np.float32).transpose(2, 0, 1) / 127.5 - 1.0
        out = np.zeros((3, 48, max(320, tw)), np.float32)  # at least 320 wide, padded with zeros
        out[:, :, :tw] = x
        return out

    def __call__(self, imgs: Sequence[Any], batch: int = 8) -> list[tuple[str, float, list[float]]]:
        """(text, mean probability, probability per character) of each crop, in the order given."""
        import numpy as np

        order = sorted(range(len(imgs)), key=lambda i: imgs[i].shape[1] / imgs[i].shape[0])
        out: list[tuple[str, float, list[float]]] = [("", 0.0, [])] * len(imgs)
        for k in range(0, len(order), batch):
            part = order[k: k + batch]
            xs = [self.prepare(imgs[i]) for i in part]
            x = np.zeros((len(xs), 3, 48, max(v.shape[2] for v in xs)), np.float32)
            for n, v in enumerate(xs):
                x[n, :, :, : v.shape[2]] = v
            for i, p in zip(part, self.s.run(None, {self.s.get_inputs()[0].name: x})[0], strict=True):
                text, conf = ctc_decode(p, self.chars)
                out[i] = (text, float(np.mean(conf)) if conf else 0.0, conf)
        return out


@dataclass
class Line:
    text: str
    score: float                # mean character probability (PaddleOCR's recognition score)
    char_conf: list[float]      # one probability per character of ``text``
    box: list[float]


def read_lines(img: Any, det: TextDetector, ori: Classifier, rec: TextRecognizer) -> list[Line]:
    """PaddleOCR's text pipeline: detect, sort, crop, turn 180-degree lines, recognise."""
    import cv2

    quads, crops = [], []
    for q in sort_quads(det(img)):
        c = crop_quad(img, q)
        if c is not None:
            quads.append(q)
            crops.append(c)
    if not crops:
        return []
    crops = [cv2.rotate(c, cv2.ROTATE_180) if label == "180_degree" else c
             for c, (label, _) in zip(crops, ori(crops), strict=True)]
    return [Line(t, s, conf, irisdoc.points_to_box(q))
            for q, (t, s, conf) in zip(quads, rec(crops), strict=True) if t.strip()]


# --------------------------------------------------------------------------- boxes (layout, regions, cells)


@dataclass
class Box:
    label: str
    score: float
    box: list[float]


def area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a: Sequence[float], b: Sequence[float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def overlap_small(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over the smaller of the two areas."""
    m = min(area(a), area(b))
    return inter(a, b) / m if m > 0 else 0.0


def nms(boxes: list[Box], same: float = 0.6, diff: float = 0.98) -> list[Box]:
    """Keep the best box of every overlap; boxes of different labels only when nearly identical."""
    keep: list[Box] = []
    for b in sorted(boxes, key=lambda v: -v.score):
        if all(iou(b.box, k.box) < (same if b.label == k.label else diff) for k in keep):
            keep.append(b)
    return keep


def drop_contained(boxes: list[Box], mode: str, labels: Sequence[str] | None = None) -> list[Box]:
    """PaddleX's box merge: ``large`` drops a box 90% inside another (of ``labels``, when given);
    ``small`` drops a box that contains others unless it is itself contained. A formula inside
    something that is not a formula does not count."""
    contains = [False] * len(boxes)
    contained = [False] * len(boxes)
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes):
            if i == j or (a.label == "formula" and b.label != "formula"):
                continue
            if labels is not None and b.label not in labels:
                continue
            if area(a.box) > 0 and inter(a.box, b.box) / area(a.box) >= 0.9:
                contained[i] = contains[j] = True
    if mode == "large":
        return [b for b, inside in zip(boxes, contained, strict=True) if not inside]
    return [b for b, c, inside in zip(boxes, contains, contained, strict=True) if not c or inside]


class BoxDetector:
    """RT-DETR style detectors (PP-DocLayout_plus-L, PP-DocBlockLayout, table cell detection)."""

    def __init__(self, folder: Path) -> None:
        self.s = session(folder)
        cfg = config(folder)
        self.labels = [str(v) for v in cfg["label_list"]]
        size = next(op for op in cfg["Preprocess"] if op["type"] == "Resize")["target_size"]
        self.h, self.w = int(size[0]), int(size[1])

    def __call__(self, img: Any, threshold: float | dict[str, float] = 0.5) -> list[Box]:
        import cv2
        import numpy as np

        h, w = img.shape[:2]
        x = cv2.resize(img[:, :, ::-1], (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        feeds = {"image": (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None],
                 "im_shape": np.array([[self.h, self.w]], np.float32),
                 "scale_factor": np.array([[self.h / h, self.w / w]], np.float32)}
        rows = self.s.run(None, {i.name: feeds[i.name] for i in self.s.get_inputs()})[0]
        out = []
        for r in rows:
            k = int(r[0])
            if not 0 <= k < len(self.labels):
                continue
            label = self.labels[k]
            t = threshold.get(label, 0.5) if isinstance(threshold, dict) else threshold
            b = [max(0.0, float(r[2])), max(0.0, float(r[3])), min(float(w), float(r[4])), min(float(h), float(r[5]))]
            if float(r[1]) > t and b[2] > b[0] and b[3] > b[1]:
                out.append(Box(label, float(r[1]), b))
        return out


# --------------------------------------------------------------------------- table structure


@dataclass
class Structure:
    tokens: list[str]           # HTML tokens between <table> and </table>
    boxes: list[list[float]]    # one box per cell token, in crop pixels
    score: float


class TableStructure:
    def __init__(self, folder: Path) -> None:
        self.s = session(folder)
        cfg = config(folder)
        ops = {k: v for op in cfg["PreProcess"]["transform_ops"] for k, v in op.items()}
        self.size = int(ops["ResizeTableImage"]["max_len"])
        chars = [str(c) for c in cfg["PostProcess"]["character_dict"]]
        if "<td></td>" not in chars:
            chars.append("<td></td>")
        if "<td>" in chars:
            chars.remove("<td>")
        self.chars = ["sos", *chars, "eos"]

    def __call__(self, img: Any) -> Structure:
        import cv2
        import numpy as np

        h, w = img.shape[:2]
        k = self.size / max(h, w)
        small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))))
        x = np.zeros((1, 3, self.size, self.size), np.float32)
        x[0, :, : small.shape[0], : small.shape[1]] = _chw(small)
        outs = self.s.run(None, {self.s.get_inputs()[0].name: x})
        # Two outputs: cell corner points (8 numbers) and token probabilities, in either order.
        points, probs = (outs[0], outs[1]) if outs[0].shape[-1] == 8 else (outs[1], outs[0])
        return self.decode(points[0], probs[0], max(h, w))

    def decode(self, points: Any, probs: Any, long_side: int) -> Structure:
        import numpy as np

        tokens: list[str] = []
        boxes: list[list[float]] = []
        scores: list[float] = []
        end = len(self.chars) - 1
        for t, i in enumerate(int(v) for v in probs.argmax(axis=-1)):
            if t > 0 and i == end:
                break
            if i in (0, end):
                continue
            token = self.chars[i]
            if token in ("<td", "<td></td>"):
                # Points are relative to the padded square, i.e. to the crop's longer side.
                p = np.asarray(points[t], dtype=np.float64) * long_side
                boxes.append([float(p[0::2].min()), float(p[1::2].min()), float(p[0::2].max()),
                              float(p[1::2].max())])
            tokens.append(token)
            scores.append(float(probs[t, i]))
        return Structure(tokens, boxes, float(np.mean(scores)) if scores else 0.0)


# --------------------------------------------------------------------------- lines -> document model


def iris_line(line: Line, width: int, height: int) -> dict[str, Any]:
    """An IRIS line; each word's confidence is the mean of its characters' probabilities (as
    RapidOCR reports it, so the two PP-OCRv6 runtimes are scored alike)."""
    words = irisdoc.words_with_confidence(line.text, None)
    pos = 0
    for w in words:
        start = line.text.index(w["text"], pos)
        pos = start + len(w["text"])
        w["confidence"] = irisdoc.mean(line.char_conf[start:pos])
    return irisdoc.make_line(" ".join(line.text.split()), irisdoc.clamp_box(line.box, width, height),
                             line.score, words)
