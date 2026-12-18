import pytest

from iris_eval.mathtext import plain_math
from iris_eval.normalize import normalize_text


@pytest.mark.parametrize(("latex", "plain"), [
    (r"vectors $\mathbf{a}_{(1)}, \dots, \mathbf{a}_{(m)}$ (with", "vectors a(1), ..., a(m) (with"),
    (r"where $c _ { 1 } , c _ { 2 }$ are any scalars.", "where c1, c2 are any scalars."),
    ("$m$ rows and $y = x$", "m rows and y = x"),
    ("A$_{μ}$ d$^{4}$x", "Aμ d4x"),
    (r"10.9$\pm$0.3 33.0$\pm$0.1", "10.9±0.3 33.0±0.1"),
    (r"($\mu mol\ kg^{-1}$)", "(μmol kg-1)"),
    (r"$ \Delta P \,=\, 0. 1 \, \mathrm{~ M P a ~}. $", "ΔP = 0.1 MPa."),
    (r"25$^{\circ}$C", "25°C"),
    (r"\(a=\frac{x^{3}}{3}+C\)", "a = x3/3 + C"),
    (r"\int ax \partial x", "∫ax ∂x"),  # a line of its own, without marks
    (r"$x_{i+1} - y^{2} \times 10^{-3}$", "xi+1 - y2 × 10-3"),  # spaces around operators, not in an index
    (r"$a = -b \pm 5$", "a = -b ± 5"),  # nor after a sign
    (r"$\text{t-test} \leq 5$", "t-test ≤ 5"),
    (r"2.67 \pm 1.15 (3)", "2.67 ± 1.15 (3)"),  # a table cell
    (r"1997-98 (\pm 3)", "1997-98 (±3)"),
    (r"\begin{bmatrix} 1 & 4 \\ 0 & 3 \end{bmatrix}", "1 4 0 3"),
    (r"$\text{if } x$", "if x"),
])
def test_markup_becomes_what_is_printed(latex: str, plain: str) -> None:
    assert plain_math(latex) == plain


@pytest.mark.parametrize("text", [
    "It cost $5.00 and then $6.00", "$ 1,290.00 1997-98 $", "from $a million to $b million", r"C:\temp\new\files",
    r"\\server\share", "f(x) = {a, b}", "snake_case_name", "50% & more", "",
])
def test_ordinary_text_is_unchanged(text: str) -> None:
    assert plain_math(text) == text


def test_readers_and_ground_truth_agree_after_normalisation() -> None:
    latex = normalize_text(r"The area is $2\,\mathrm{m}^{2}$ at 25$^{\circ}$C")
    assert latex == normalize_text("The area is 2 m² at 25°C")
