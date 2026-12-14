"""Compare RapidOCR's PP-OCRv6 ONNX files with Paddle's official ones (decision D2, DECISIONS E24).

The two sets have different SHA-256. This script asks whether they compute the same thing: it feeds
the same tensors, made from one image, to both exports and compares the raw outputs and the
character lists. It does not compare the two pipelines (their settings differ); the bake-off does
that, by scoring ``ppocrv6-*-rapidocr`` and ``ppocrv6-*-paddle`` on the same pages.

Run after ``bakeoff.py --smoke`` (it needs the installed readers and the downloaded models), from the
repository folder, with the Python of the environment that has ONNX Runtime:

    <work>/venvs/env-.../Scripts/python.exe research/bakeoff/compare_ppocrv6.py --work eval/.data/bakeoff --image <page>

Both sets are verified against their pinned SHA-256 first. Prints one JSON object per variant.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "research" / "readers" / "_common"))

import irisdoc  # noqa: E402
import paddle_onnx as px  # noqa: E402


def rapid_pins() -> dict[str, dict[str, str]]:
    path = REPO / "research" / "readers" / "rapidocr_ppocrv6" / "reader.py"
    spec = importlib.util.spec_from_file_location("rapid_reader", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.PINNED)


def rapid_file(work: Path, part: str, variant: str, sha256: str) -> Path:
    """RapidOCR's file, from its downloads or (small) from inside the installed wheel."""
    name = f"PP-OCRv6_{part}_{variant}.onnx"
    for root in (work / "models", work / "venvs"):
        for p in root.rglob(name):
            if irisdoc.sha256_file(p) == sha256:
                return p
    raise SystemExit(f"{name} with the pinned SHA-256 not found under {work}; run bakeoff.py --smoke first")


def open_session(path: Path) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def difference(a: Any, b: Any) -> dict[str, Any]:
    import numpy as np

    if a.shape != b.shape:
        return {"shapes": [list(a.shape), list(b.shape)]}
    return {"shape": list(a.shape), "max_abs_difference": float(np.abs(a - b).max())}


def compare(work: Path, variant: str, image: Path, pins: dict[str, str]) -> dict[str, Any]:
    import numpy as np

    names = [f"PP-OCRv6_{variant}_det", f"PP-OCRv6_{variant}_rec"]
    paths, _ = px.fetch(names, work / "models" / "paddle-onnx")
    det = px.TextDetector(paths[names[0]], 64, "min", 0.3, 0.6, 1.5)
    rec = px.TextRecognizer(paths[names[1]])
    rdet = open_session(rapid_file(work, "det", variant, pins["det"]))
    rrec = open_session(rapid_file(work, "rec", variant, pins["rec"]))

    img = px.read_image(image)
    h, w = px.det_size(img.shape[0], img.shape[1], 64, "min")
    import cv2

    x = px._chw(cv2.resize(img, (w, h)))[None]
    d_off = det.s.run(None, {det.s.get_inputs()[0].name: x})[0]
    d_rap = rdet.run(None, {rdet.get_inputs()[0].name: x})[0]
    out: dict[str, Any] = {"variant": variant, "detection": difference(d_off, d_rap)}
    if d_off.shape == d_rap.shape:
        out["detection"]["pixels_on_the_other_side_of_0.3"] = int(((d_off > 0.3) != (d_rap > 0.3)).sum())

    crops = [c for c in (px.crop_quad(img, q) for q in px.sort_quads(det(img))) if c is not None]
    worst, same_text, steps_differ = 0.0, 0, 0
    for c in crops:
        y = rec.prepare(c)[None]
        r_off = rec.s.run(None, {rec.s.get_inputs()[0].name: y})[0]
        r_rap = rrec.run(None, {rrec.get_inputs()[0].name: y})[0]
        if r_off.shape != r_rap.shape:
            out["recognition"] = difference(r_off, r_rap)
            break
        worst = max(worst, float(np.abs(r_off - r_rap).max()))
        steps_differ += int((r_off.argmax(-1) != r_rap.argmax(-1)).sum())
        same_text += px.ctc_decode(r_off[0], rec.chars)[0] == px.ctc_decode(r_rap[0], rec.chars)[0]
    else:
        out["recognition"] = {"lines": len(crops), "same_text": same_text, "time_steps_with_another_character":
                              steps_differ, "max_abs_difference": worst, "classes": int(r_off.shape[-1])}
    meta = rrec.get_modelmeta().custom_metadata_map.get("character")
    listed = [] if meta is None else meta.splitlines()
    official = rec.chars[1:-1]
    out["characters"] = {"official": len(official), "rapidocr": len(listed), "same": listed == official}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=REPO / "eval" / ".data" / "bakeoff")
    ap.add_argument("--image", type=Path, required=True, help="a public development page")
    ap.add_argument("--variant", action="append", choices=("tiny", "small", "medium"))
    a = ap.parse_args(argv)
    pins = rapid_pins()
    for v in a.variant or ("tiny", "small", "medium"):
        print(json.dumps(compare(a.work, v, a.image, pins[v])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
