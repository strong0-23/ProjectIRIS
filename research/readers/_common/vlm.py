"""Generation with per-token probabilities for the vision-language readers (research only).

Imported only inside the virtual environments of Granite-Docling, GLM-OCR, PaddleOCR-VL and
Florence-2 (torch + transformers). Greedy decoding; the probability of each chosen token is
recorded by a logits processor (the softmax maximum at each step, which is the chosen token's
probability under greedy search), so no full score tensors are kept (they would need gigabytes
for long pages). Tokens are decoded incrementally with a few tokens of context, as streaming
detokenisers do, so word-initial spaces and multi-byte characters come out as in a normal decode;
each decoded piece carries the lowest probability of the tokens that produced it.

Weights come from Hugging Face at a pinned revision (``snapshot_download(revision=...)``) into
``--models-dir``; the licence tag of the repository is checked against O4 before any download, and
the size and SHA-256 of every file are recorded after it. Nothing else is sent anywhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import irisdoc

O4_LICENCES = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cdla-permissive-2.0"}
END_MARKERS = ("<|end_of_text|>", "<end_of_utterance>", "<|endoftext|>", "<|im_end|>", "</s>", "<|user|>",
               "<|end|>")


def fetch(repo: str, revision: str, models_dir: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Check the repository's licence tag (O4), download the pinned revision, record the files."""
    from huggingface_hub import model_info, snapshot_download

    info = model_info(repo, revision=revision)
    lic = str((info.card_data or {}).get("license", "") if info.card_data else "").lower()
    if lic not in O4_LICENCES:
        raise SystemExit(f"{repo}@{revision}: licence tag {lic!r} is not on the O4 list {sorted(O4_LICENCES)}; "
                         "not downloaded (Decision needed)")
    path = Path(snapshot_download(repo, revision=revision, cache_dir=str(models_dir / "hf")))
    files = irisdoc.tree_files(path)
    # The snapshot folder is named after the commit actually downloaded (pins "main" by record).
    return path, [{"name": repo, "version": path.name, "requestedRevision": revision, "licence": lic,
                   "sizeBytes": sum(f["size"] for f in files), "files": files}]


def device_dtype(device: str) -> tuple[str, Any]:
    import torch

    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda but torch sees no CUDA device")
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cpu", torch.float32


def _recorder() -> Any:
    import torch
    from transformers import LogitsProcessor

    class MaxProb(LogitsProcessor):  # type: ignore[misc]
        def __init__(self) -> None:
            self.probs: list[float] = []

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            self.probs.append(float(torch.softmax(scores[0].float(), dim=-1).max().item()))
            return scores

    return MaxProb()


def generate(model: Any, inputs: dict[str, Any], tokenizer: Any, max_new_tokens: int) -> tuple[str, list[float], int]:
    """Greedy generation; returns (text, one probability per character, new token count)."""
    import torch
    from transformers import LogitsProcessorList

    rec = _recorder()
    input_len = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                             logits_processor=LogitsProcessorList([rec]))
    ids = [int(t) for t in out[0, input_len:].tolist()]
    probs = rec.probs[: len(ids)] + [1.0] * max(0, len(ids) - len(rec.probs))
    text, conf = decode_with_probs(tokenizer, ids, probs)
    for marker in END_MARKERS:
        k = text.find(marker)
        if k >= 0:
            text, conf = text[:k], conf[:k]
    return text, conf, len(ids)


def decode_with_probs(tokenizer: Any, ids: list[int], probs: list[float], context: int = 4) -> tuple[str, list[float]]:
    """Incremental detokenisation: each piece is ``decode(ids[ctx:i+1])`` minus
    ``decode(ids[ctx:start])``, emitted once it does not end in a replacement character."""
    pieces: list[str] = []
    piece_probs: list[float] = []
    start = 0
    for i in range(len(ids)):
        ctx = max(0, start - context)
        prefix = tokenizer.decode(ids[ctx:start], skip_special_tokens=False)
        full = tokenizer.decode(ids[ctx: i + 1], skip_special_tokens=False)
        if full.endswith("�") and i + 1 < len(ids):
            continue
        piece = full[len(prefix):] if full.startswith(prefix) else tokenizer.decode(ids[start: i + 1],
                                                                                    skip_special_tokens=False)
        pieces.append(piece)
        piece_probs.append(min(probs[start: i + 1]))
        start = i + 1
    return irisdoc.char_confidences(pieces, piece_probs)


def gpu_extra() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            return {"peakGpuMemoryBytes": int(torch.cuda.max_memory_allocated())}
    except ImportError:
        pass
    return {}


def to_device(inputs: Any, device: str, dtype: Any) -> dict[str, Any]:
    """Move processor outputs to the device; floating tensors (pixel values) take the model dtype."""
    out = {}
    for k, v in dict(inputs).items():
        if hasattr(v, "to"):
            v = v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device)
        out[k] = v
    out.pop("token_type_ids", None)
    return out


def rgb(image: Path) -> Any:
    from PIL import Image

    with Image.open(image) as im:
        return im.convert("RGB")
