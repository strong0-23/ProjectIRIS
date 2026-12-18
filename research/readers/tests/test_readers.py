"""Tests for the WO-002 reader helpers and output mappers (synthetic input only; no models)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "_common"))

import irisdoc  # noqa: E402
import paddle_onnx  # noqa: E402
import vlm  # noqa: E402

sys.path.insert(0, str(ROOT.parents[1] / "research" / "eval"))
from iris_eval.docmodel import parse_document  # noqa: E402


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"reader_{name}", ROOT / name / "reader.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


def page_text(blocks: list[dict[str, Any]]) -> list[str]:
    doc = irisdoc.document(100, 100, blocks)
    return [ln.text for ln in parse_document(doc).lines]


# ----------------------------------------------------------------- tables and markup


def test_html_table_spans_and_grid() -> None:
    html = ("<table><tr><td rowspan=2>A</td><td colspan=2>B<br>C</td></tr>"
            "<tr><td>D</td><td>E</td></tr><tr><td><table><tr><td>x</td></tr></table>F</td></tr></table>")
    (cells,) = irisdoc.html_tables(html)
    by_pos = {(c["row"], c["col"]): c for c in cells}
    assert by_pos[(0, 0)]["rowSpan"] == 2 and by_pos[(0, 1)]["colSpan"] == 2
    assert by_pos[(0, 1)]["text"] == "B C"
    assert by_pos[(1, 1)]["text"] == "D" and by_pos[(1, 2)]["text"] == "E"
    assert by_pos[(2, 0)]["text"] == "F"  # nested table text is not merged into the outer cell


def test_markup_blocks_text_tables_and_confidence() -> None:
    s = "# Title\n\nSome **bold** text\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n<table><tr><td>z</td></tr></table>\nend"
    conf = [0.9] * len(s)
    k = s.index("bold")
    for i in range(k, k + 4):
        conf[i] = 0.2
    blocks = irisdoc.markup_blocks(s, conf)
    kinds = [b["type"] for b in blocks]
    assert kinds == ["paragraph", "table", "table", "paragraph"]
    words = blocks[0]["lines"][1]["words"]
    assert [w["text"] for w in words] == ["Some", "bold", "text"]
    assert words[1]["confidence"] == 0.2 and words[0]["confidence"] == 0.9
    assert blocks[0]["lines"][0]["text"] == "Title"
    assert [c["text"] for c in blocks[1]["table"]["cells"]] == ["a", "b", "1", "2"]
    assert blocks[2]["table"]["cells"][0]["text"] == "z"
    assert page_text(blocks)[-1] == "end"


def test_markdown_stripping_keeps_printed_text() -> None:
    """The first run on a real page lost every currency sign: "$" was taken for a formula mark."""
    for line, text in (("TOTAL : 599.39 $", "TOTAL : 599.39 $"), ("$15.94", "$15.94"), ("$5 to $6", "$5 to $6"),
                       (r"Fee \$12.50", "Fee $12.50"), ("SUB_TOTAL $5.00 or $6.00", "SUB_TOTAL $5.00 or $6.00"),
                       ("1. Scope", "1. Scope"), ("2) Terms", "2) Terms"), ("- 12.50", "- 12.50"),
                       ("- bullet", "bullet"), ("## **Head**", "Head"), (r"area $x^2$ here", "area x^2 here"),
                       (r"$$\frac{a}{b}$$", r"\frac{a}{b}")):
        assert irisdoc.strip_markdown_line(line)[0] == text
    s = "Fee \\$5 $7"
    words = irisdoc.markup_blocks(s, [0.9] * 8 + [0.3] * 2)[0]["lines"][0]["words"]
    assert [(w["text"], w["confidence"]) for w in words] == [("Fee", 0.9), ("$5", 0.9), ("$7", 0.3)]


def test_markup_without_confidence_is_none() -> None:
    blocks = irisdoc.markup_blocks("hello world")
    assert blocks[0]["lines"][0]["words"][0]["confidence"] is None


# ----------------------------------------------------------------- DocTags


DOCTAGS = ("<doctag><title><loc_10><loc_20><loc_490><loc_40>Annual Report</title>"
           "<text><loc_10><loc_50><loc_490><loc_90>First line\nsecond line</text>"
           "<unordered_list><list_item><loc_10><loc_100><loc_200><loc_110>- item one</list_item></unordered_list>"
           "<otsl><loc_10><loc_200><loc_490><loc_300><ched>Name<lcel><ched>Qty<nl>"
           "<fcel>Apple<fcel>3<ecel><nl><fcel>Pear<ucel><fcel>4<nl></otsl>"
           "<page_footer><loc_0><loc_490><loc_50><loc_500>7</page_footer></doctag>")


def test_doctags_leaves_boxes_and_tables() -> None:
    els = irisdoc.parse_doctags(DOCTAGS)
    assert [e.kind for e in els] == ["heading", "paragraph", "list", "table", "other"]
    assert els[0].text == "Annual Report" and els[0].box == [10, 20, 490, 40]
    assert els[1].text == "First line\nsecond line"
    t = {(c["row"], c["col"]): c for c in els[3].cells}
    assert t[(0, 0)]["text"] == "Name" and t[(0, 0)]["colSpan"] == 2
    assert t[(0, 2)]["text"] == "Qty"
    assert t[(1, 0)]["text"] == "Apple" and t[(1, 0)]["rowSpan"] == 1
    assert t[(2, 0)]["text"] == "Pear" and t[(2, 0)]["rowSpan"] == 1
    assert t[(1, 1)]["text"] == "3" and t[(1, 1)]["rowSpan"] == 2  # ucel below it


def test_doctags_blocks_scale_and_confidence() -> None:
    conf = [1.0] * len(DOCTAGS)
    k = DOCTAGS.index("Annual")
    conf[k + 2] = 0.1
    blocks = irisdoc.doctags_blocks(DOCTAGS, 1000, 2000, conf)
    assert blocks[0]["box"] == [20.0, 80.0, 980.0, 160.0]
    w = blocks[0]["lines"][0]["words"]
    assert w[0]["text"] == "Annual" and w[0]["confidence"] == 0.1 and w[1]["confidence"] == 1.0
    assert [ln["text"] for ln in blocks[1]["lines"]] == ["First line", "second line"]
    table = blocks[3]["table"]
    assert table["rows"] == 3 and table["cols"] == 3


def test_doctags_unclosed_leaf_at_end() -> None:
    els = irisdoc.parse_doctags("<doctag><text><loc_1><loc_2><loc_3><loc_4>cut off here")
    assert len(els) == 1 and els[0].text == "cut off here"


# ----------------------------------------------------------------- Florence-2


def test_florence_regions_to_lines() -> None:
    fl = load("florence2")
    raw = "</s><s>TOTAL<loc_100><loc_200><loc_300><loc_200><loc_300><loc_250><loc_100><loc_250>12.50<loc_400>" \
          "<loc_200><loc_500><loc_200><loc_500><loc_250><loc_400><loc_250></s>"
    regs = irisdoc.florence_regions(raw)
    assert [r[0] for r in regs] == ["TOTAL", "12.50"]
    conf = [0.95] * len(raw)
    blocks = fl.regions_to_blocks(raw, conf, 1000, 1000)
    texts = [b["lines"][0]["text"] for b in blocks]
    assert "12.50" in texts
    b = blocks[texts.index("12.50")]
    assert b["box"] == pytest.approx([400.5, 200.5, 500.5, 250.5])


# ----------------------------------------------------------------- token confidences


class FakeTok:
    """Byte-level style: token 9 and 10 are the two halves of one multi-byte character; tokens
    that start a word carry a leading space that a lone decode would keep."""

    vocab = {1: "He", 2: "llo", 3: " world", 9: b"\xe2\x82", 10: b"\xac", 4: " 5"}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        data = b""
        for i in ids:
            v = self.vocab[i]
            data += v if isinstance(v, bytes) else v.encode()
        return data.decode("utf-8", errors="replace")


def test_decode_with_probs_handles_split_characters() -> None:
    text, conf = vlm.decode_with_probs(FakeTok(), [1, 2, 3, 4, 9, 10], [0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert text == "Hello world 5€"
    assert len(conf) == len(text)
    assert conf[0] == 0.9 and conf[2] == 0.8 and conf[-1] == 0.4  # the euro sign takes min(0.5, 0.4)
    words = irisdoc.words_with_confidence(text, conf)
    assert [(w["text"], w["confidence"]) for w in words] == [("Hello", 0.8), ("world", 0.7), ("5€", 0.4)]


def test_prompt_length_of_encoder_decoder_models() -> None:
    """Florence-2's whole answer was cut off as if it were the prompt."""
    class Ids:
        shape = (1, 600)

    class Model:
        def __init__(self, encoder_decoder: bool) -> None:
            self.config = type("C", (), {"is_encoder_decoder": encoder_decoder})()

    assert vlm.prompt_length(Model(True), {"input_ids": Ids()}) == 1
    assert vlm.prompt_length(Model(False), {"input_ids": Ids()}) == 600


def test_vlm_fetch_reads_offline_from_its_own_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The kit reads with HF_HUB_OFFLINE=1: loading must not ask the Hub, and must notice changed files."""
    snap = tmp_path / "hf" / "abc123"
    asked: list[str] = []

    class Info:
        card_data = {"license": "MIT"}

    def model_info(repo: str, revision: str) -> Info:
        asked.append(repo)
        return Info()

    def snapshot_download(repo: str, revision: str, cache_dir: str, local_files_only: bool) -> str:
        if not local_files_only:
            snap.mkdir(parents=True)
            (snap / "model.safetensors").write_bytes(b"weights")
        return str(snap)

    hub = ModuleType("huggingface_hub")
    hub.model_info, hub.snapshot_download = model_info, snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(SystemExit, match="not fetched yet"):
        vlm.fetch("org/m", "abc123", tmp_path)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    _, online = vlm.fetch("org/m", "abc123", tmp_path)
    assert asked == ["org/m"] and online[0]["licence"] == "mit"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert vlm.fetch("org/m", "abc123", tmp_path) == (snap, online)
    assert asked == ["org/m"]
    with pytest.raises(SystemExit, match="not fetched yet"):  # another commit is not this one
        vlm.fetch("org/m", "def456", tmp_path)
    (snap / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="differ from those recorded"):
        vlm.fetch("org/m", "abc123", tmp_path)


# ----------------------------------------------------------------- pipeline mappers


def _line(text: str, score: float, box: list[float]) -> paddle_onnx.Line:
    return paddle_onnx.Line(text, score, [score] * len(text), box)


def test_ppstructure_mapping_assigns_lines_and_tables() -> None:
    ps = load("ppstructurev3")
    box = paddle_onnx.Box
    layout = [box("table", 0.9, [0, 100, 100, 200]), box("doc_title", 0.9, [0, 0, 100, 20]),
              box("footer", 0.9, [0, 380, 100, 400])]
    lines = [_line("Title", 0.99, [0, 0, 50, 10]), _line("Item", 0.9, [0, 110, 40, 120]),
             _line("3", 0.4, [60, 110, 70, 120]), _line("page 1", 0.7, [0, 385, 20, 395]),
             _line("in table, in no cell", 0.6, [0, 190, 40, 199]), _line("stray", 0.8, [0, 300, 10, 310])]
    table = ps.Table(ps.build_cells([[(1, 1), (1, 1), (1, 1)]], {0: [lines[1]], 1: [lines[2]]}), {1, 2})
    blocks = ps.assemble(layout, [], lines, {0: table}, 100, 400)
    assert [b["type"] for b in blocks] == ["heading", "table", "paragraph", "paragraph", "other"]
    cells = blocks[1]["table"]["cells"]
    assert [(c["text"], c["confidence"]) for c in cells] == [("Item", 0.9), ("3", 0.4), ("", None)]
    assert "lines" not in blocks[1] and blocks[1]["confidence"] == 0.4
    # Nothing is lost: a line no block and no cell claims comes out as a paragraph of its own.
    assert page_text(blocks) == ["Title", "Item", "3", "", "in table, in no cell", "stray", "page 1"]


def test_ppstructure_table_without_structure_keeps_its_text() -> None:
    ps = load("ppstructurev3")
    blocks = ps.assemble([paddle_onnx.Box("table", 0.9, [0, 0, 100, 50])], [], [_line("a b", 0.9, [0, 0, 30, 10])], {},
                         100, 100)
    assert [(b["type"], page_text([b])) for b in blocks] == [("paragraph", ["a b"])]


def test_ppstructure_layout_cleaning() -> None:
    ps = load("ppstructurev3")
    box = paddle_onnx.Box
    page = box("image", 0.9, [0, 0, 100, 100])
    text = box("text", 0.8, [10, 10, 90, 40])
    assert ps.clean_layout([page, text], 100, 100) == [text]  # an image over the whole page goes
    half = box("text", 0.7, [10, 12, 90, 25])  # mostly inside the larger text block
    assert ps.clean_layout([text, half], 100, 100) == [text]
    assert ps.clean_layout([box("image", 0.9, [10, 10, 95, 60]), text], 100, 100)[0].label == "image"  # text inside
    image = box("image", 0.9, [10, 20, 95, 60])
    assert ps.clean_layout([image, text], 100, 100) == [text]  # partial overlap: text wins over the image


def test_ppstructure_reading_order() -> None:
    ps = load("ppstructurev3")
    two_columns = [[55, 10, 100, 90], [0, 50, 45, 90], [0, 10, 45, 40], [0, 0, 100, 8], [0, 95, 100, 100]]
    labels = ["text", "text", "text", "header", "footer"]
    assert ps.reading_order(two_columns, labels, [5] * 5, []) == [3, 2, 1, 0, 4]
    # Single-line blocks side by side (labels and values) are read row by row.
    grid = [[0, 0, 20, 10], [50, 0, 70, 10], [0, 20, 20, 30], [50, 20, 70, 30]]
    assert ps.reading_order(grid, ["text"] * 4, [1] * 4, []) == [0, 1, 2, 3]
    # Regions keep an article together: without them the cut would go column by column over both.
    boxes = [[0, 0, 40, 30], [60, 0, 100, 30], [0, 50, 40, 90], [60, 50, 100, 90]]
    assert ps.reading_order(boxes, ["text"] * 4, [5] * 4, []) == [0, 2, 1, 3]
    assert ps.reading_order(boxes, ["text"] * 4, [5] * 4, [[0, 0, 100, 35], [0, 45, 100, 95]]) == [0, 1, 2, 3]


def test_ppstructure_every_block_is_ordered_once() -> None:
    ps = load("ppstructurev3")
    boxes = [[i * 7 % 50, i * 13 % 60, i * 7 % 50 + 30, i * 13 % 60 + 25] for i in range(20)]
    labels = ["text", "header", "number", "table"] * 5
    regions = [[0, 0, 50, 50], [20, 20, 90, 90]]
    assert sorted(ps.reading_order(boxes, labels, [2] * 20, regions)) == list(range(20))


def test_table_structure_tokens_to_rows() -> None:
    ps = load("ppstructurev3")
    tokens = ["<thead>", "<tr>", "<td", ' rowspan="2"', ">", "</td>", "<td", ' colspan="3"', ">", "</td>", "</tr>",
              "</thead>", "<tbody>", "<tr>", "<td></td>", "<td></td>", "<td></td>", "</tr>", "</tbody>"]
    rows = ps.token_rows(tokens)
    assert rows == [[(2, 1), (1, 3)], [(1, 1), (1, 1), (1, 1)]]
    cells = ps.build_cells(rows, {1: [_line("b", 0.5, [0, 0, 1, 1])]})
    assert [(c["row"], c["col"]) for c in cells] == [(0, 0), (0, 1), (1, 1), (1, 2), (1, 3)]
    assert [c["text"] for c in cells] == ["", "b", "", "", ""]
    assert ps.token_rows([]) == []


def test_table_cell_matching() -> None:
    ps = load("ppstructurev3")
    cells = [[50, 1, 100, 20], [0, 0, 50, 20], [0, 20, 50, 40], [50, 21, 100, 40]]  # unsorted, rows uneven by 1 px
    lines = [_line("a", 1, [5, 5, 20, 15]), _line("b", 1, [55, 5, 70, 15]), _line("d", 1, [60, 25, 80, 35]),
             _line("between", 1, [40, 25, 60, 35])]  # half in each cell: belongs to neither
    rows = [[(1, 1), (1, 1)], [(1, 1), (1, 1)]]
    assert ps.match_rows(rows, cells, lines) == {0: [0], 1: [1], 3: [2]}
    assert ps.match_nearest([cells[1], cells[0], cells[2], cells[3]], lines) == {0: [0], 1: [1], 3: [2, 3]}
    assert ps.split_line([10, 22, 90, 38], cells) == [[10, 22, 50, 38], [50, 22, 90, 38]]
    assert ps.split_line([10, 22, 45, 38], cells) == [[10, 22, 45, 38]]


def test_fit_cells_drops_surplus_and_keeps_exact() -> None:
    ps = load("ppstructurev3")
    det = [paddle_onnx.Box("cell", s, b) for s, b in ((0.5, [0, 0, 10, 10]), (0.9, [10, 0, 20, 10]),
                                                      (0.2, [1, 1, 9, 9]))]
    assert ps.fit_cells(det[:2], [], 2) == [[10, 0, 20, 10], [0, 0, 10, 10]]
    assert ps.fit_cells(det, [[2, 2, 8, 8]], 2) == [[10, 0, 20, 10], [0, 0, 10, 10]]  # the weakest one goes


# ----------------------------------------------------------------- Paddle ONNX helpers


def test_paddle_fetch_checks_licence_and_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = {"inference.onnx": b"model", "inference.yml": b"cfg"}
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in good.items()}
    monkeypatch.setitem(paddle_onnx.PINS, "fake", paddle_onnx.Pin("c0ffee", sha["inference.onnx"], 5,
                                                                  sha["inference.yml"]))
    served = dict(good)
    licence = ["apache-2.0"]
    urls: list[str] = []

    def get(url: str) -> io.BytesIO:
        urls.append(url)
        if "/api/" in url:
            return io.BytesIO(json.dumps({"cardData": {"license": licence[0]}}).encode())
        return io.BytesIO(served[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(paddle_onnx, "_get", get)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(SystemExit, match="HF_HUB_OFFLINE"):
        paddle_onnx.fetch(["fake"], tmp_path)
    assert urls == []
    monkeypatch.delenv("HF_HUB_OFFLINE")
    licence[0] = "cc-by-nc-4.0"
    with pytest.raises(SystemExit, match="O4"):
        paddle_onnx.fetch(["fake"], tmp_path)
    assert len(urls) == 1  # the licence is read first and nothing else is
    licence[0] = "apache-2.0"
    served["inference.onnx"] = b"other"
    with pytest.raises(SystemExit, match="differs from the pinned"):
        paddle_onnx.fetch(["fake"], tmp_path)
    assert not (tmp_path / "fake_onnx" / "inference.onnx").exists()
    served.update(good)
    paths, records = paddle_onnx.fetch(["fake"], tmp_path)
    assert (paths["fake"] / "inference.onnx").read_bytes() == b"model"
    assert all("/resolve/c0ffee/" in u for u in urls if "/resolve/" in u)
    assert records[0]["sizeBytes"] == 8 and [f["sha256"] for f in records[0]["files"]] == list(sha.values())
    (tmp_path / "fake_onnx" / "inference.onnx").write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="differs from the pinned"):  # checked on every load
        paddle_onnx.fetch(["fake"], tmp_path)


def test_paddle_pins_are_complete() -> None:
    ps = load("ppstructurev3")
    for v in ps.VARIANTS:
        assert f"PP-OCRv6_{v}_det" in paddle_onnx.PINS and f"PP-OCRv6_{v}_rec" in paddle_onnx.PINS
    assert set(ps.SHARED.values()) <= set(paddle_onnx.PINS)
    for pin in paddle_onnx.PINS.values():
        assert len(pin.revision) == 40 and len(pin.onnx_sha256) == len(pin.yml_sha256) == 64


def test_readers_with_the_same_stack_share_one_environment() -> None:
    # One requirements text means one virtual environment (bakeoff.ensure_env).
    for readers in (("ppocrv6_onnx", "ppstructurev3"),
                    ("florence2", "glm_ocr", "granite_docling", "paddleocr_vl")):
        assert len({(ROOT / r / "requirements.txt").read_text(encoding="utf-8") for r in readers}) == 1


def test_det_size_and_line_order() -> None:
    assert paddle_onnx.det_size(841, 595, 64, "min") == (832, 608)
    assert paddle_onnx.det_size(841, 595, 736, "min") == (1024, 736)  # 1040 / 32 = 32.5, rounded to even as in PaddleX
    assert paddle_onnx.det_size(8000, 2000, 64, "min") == (4000, 992)
    quads = [[[50, 12]], [[0, 100]], [[0, 15]], [[90, 10]]]
    assert paddle_onnx.sort_quads(quads) == [[[0, 15]], [[50, 12]], [[90, 10]], [[0, 100]]]


def test_word_confidence_is_the_mean_of_its_characters() -> None:
    line = paddle_onnx.Line("ab  ab c", 0.7, [1.0, 0.5, 0, 0, 0.25, 0.75, 0, 0.9], [0, 0, 10, 10])
    ln = paddle_onnx.iris_line(line, 10, 10)
    assert ln["text"] == "ab ab c" and ln["confidence"] == 0.7
    assert [w["confidence"] for w in ln["words"]] == [0.75, 0.5, 0.9]


def test_paddle_boxes() -> None:
    box = paddle_onnx.Box
    a, b, c = box("text", 0.9, [0, 0, 10, 10]), box("text", 0.5, [0, 0, 10, 9]), box("table", 0.8, [0, 0, 10, 9])
    assert paddle_onnx.nms([b, c, a]) == [a, c]  # same label: one kept; different labels: both
    inner = box("text", 0.5, [1, 1, 5, 5])
    assert paddle_onnx.drop_contained([a, inner], "large") == [a]
    assert paddle_onnx.drop_contained([a, inner], "small") == [inner]
    assert paddle_onnx.drop_contained([a, inner], "large", ("image",)) == [a, inner]


def test_ctc_and_table_structure_decoding() -> None:
    np = pytest.importorskip("numpy")  # not a harness package; runs where NumPy is installed
    probs = np.zeros((6, 4))
    for t, (i, p) in enumerate(((0, 0.9), (1, 0.8), (1, 0.7), (0, 0.9), (1, 0.6), (3, 0.5))):
        probs[t, i] = p
    assert paddle_onnx.ctc_decode(probs, ["", "a", "b", " "]) == ("aa ", [0.8, 0.6, 0.5])
    ts = paddle_onnx.TableStructure.__new__(paddle_onnx.TableStructure)
    ts.chars = ["sos", "<tr>", "</tr>", "<td></td>", "eos"]
    probs = np.eye(5)[[1, 3, 2, 4, 3]]
    points = np.tile(np.array([0.1, 0.2, 0.3, 0.2, 0.3, 0.4, 0.1, 0.4]), (5, 1))
    st = ts.decode(points, probs, 100)
    assert st.tokens == ["<tr>", "<td></td>", "</tr>"] and st.score == 1.0
    assert st.boxes[0] == pytest.approx([10, 20, 30, 40]) and len(st.boxes) == 1


def test_doctr_export_mapping() -> None:
    dt = load("doctr")
    page = {"blocks": [{"geometry": [[0, 0], [1, 0.1]], "lines": [{"geometry": [[0, 0], [1, 0.1]], "words": [
        {"value": "Hello", "confidence": 0.9, "geometry": [[0, 0], [0.5, 0.1]]},
        {"value": "there", "confidence": 0.3, "geometry": [[0.5, 0], [1, 0.1]]}]}]}],
        "tables": [{"geometry": [[0, 0.5], [1, 1]], "cells": [
            {"value": "A", "confidence": 0.8, "row_start": 0, "row_end": 1, "col_start": 0, "col_end": 0,
             "geometry": [[0, 0.5], [0.5, 1]]}]}]}
    blocks = dt.export_to_blocks(page, 200, 100)
    assert blocks[0]["lines"][0]["text"] == "Hello there" and blocks[0]["lines"][0]["confidence"] == 0.3
    assert blocks[0]["lines"][0]["words"][1]["box"] == [100.0, 0.0, 200.0, 10.0]
    assert blocks[1]["table"]["cells"][0]["rowSpan"] == 2


def test_image_steps_with_opencv() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")  # like NumPy: only in the reader environments
    pytest.importorskip("pyclipper")
    ps = load("ppstructurev3")
    prob = np.zeros((100, 200), np.float32)
    prob[40:50, 20:120] = 0.9  # one text line; the map is half the page's size
    prob[80:90, 20:60] = 0.4  # over the pixel threshold, under the box threshold
    det = paddle_onnx.TextDetector.__new__(paddle_onnx.TextDetector)
    det.thresh, det.box_thresh, det.unclip_ratio, det.max_candidates = 0.3, 0.6, 1.5, 3000
    (quad,) = det.boxes(prob, 400, 200)
    x0, y0, x1, y1 = irisdoc.points_to_box(quad)
    assert 20 < x0 < 40 < 238 < x1 < 260 and 60 < y0 < 80 < 98 < y1 < 120  # grown on every side
    img = np.zeros((200, 400, 3), np.uint8)
    assert paddle_onnx.crop_quad(img, quad).shape[:2] == (int(y1 - y0), int(x1 - x0))
    tall = np.array([[10, 10], [30, 10], [30, 110], [10, 110]], np.float32)
    assert paddle_onnx.crop_quad(img, tall).shape[:2] == (20, 100)  # a vertical line is laid flat
    rects = [[0, 0, 10, 10], [1, 1, 11, 11], [100, 0, 110, 10]]
    assert sorted(ps.merge_to(rects, 2)) == [[0, 0, 11, 11], [100, 0, 110, 10]]


# ----------------------------------------------------------------- page loop and documents


def test_run_pages_resume_and_failures(tmp_path: Path) -> None:
    pages = tmp_path / "pages.jsonl"
    pages.write_text("\n".join(json.dumps({"dataset": "d", "key": k, "image": str(tmp_path / k)})
                               for k in ("a", "b", "c")) + "\n", encoding="utf-8")
    calls: list[str] = []

    def read(image: Path) -> tuple[int, int, list[dict[str, Any]]]:
        calls.append(image.name)
        if image.name == "b":
            raise ValueError("boom /some/private/path")
        return 10, 10, [irisdoc.make_block("paragraph", [irisdoc.make_line("x", None, 0.9)])]

    def info() -> irisdoc.ReaderInfo:
        return irisdoc.ReaderInfo("fake", "1", [], 0.5)

    ap = irisdoc.common_args("t")
    args = ap.parse_args(["--pages", str(pages), "--out", str(tmp_path / "out")])
    assert irisdoc.run_pages(info, lambda: None, read, args) == 3
    assert (tmp_path / "out" / "d" / "a.json").is_file() and not (tmp_path / "out" / "d" / "b.json").exists()
    fail = (tmp_path / "out" / "failures.jsonl").read_text(encoding="utf-8")
    assert "private" not in fail and '"error": "ValueError"' in fail
    doc = json.loads((tmp_path / "out" / "d" / "a.json").read_text(encoding="utf-8"))
    assert doc["source"]["confidenceThreshold"] == 0.5 and doc["source"]["timings"]["totalSeconds"] >= 0
    assert parse_document(doc).declared_threshold == 0.5
    calls.clear()
    irisdoc.run_pages(info, lambda: None, read, args)
    assert calls == ["b"]  # resume: only the failed page is tried again
    lines = (tmp_path / "out" / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1  # one record per page that is still missing
    meta = (tmp_path / "out" / "reader.json").read_text(encoding="utf-8")
    (tmp_path / "out" / "d" / "b.json").write_text("{}", encoding="utf-8")
    assert irisdoc.run_pages(info, lambda: None, read, args) == 0  # nothing left to read
    assert (tmp_path / "out" / "reader.json").read_text(encoding="utf-8") == meta


def test_generation_stops_after_the_stop_text() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class Tok:
        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            return "".join(chr(int(i)) for i in ids)

    (stop,) = vlm._stop_after("</d>", Tok(), 4)
    assert not stop(torch.tensor([[ord(c) for c in "</d>ab"]]), None).item()  # in the prompt: not counted
    assert not stop(torch.tensor([[ord(c) for c in "<d>ab</d"]]), None).item()
    assert stop(torch.tensor([[ord(c) for c in "<d>ab</d>"]]), None).item()


def test_peak_rss_is_reported() -> None:
    v = irisdoc.peak_rss_bytes()
    assert v is not None and v > 1_000_000  # None on Windows hid a broken call until the first run there
