"""Formula markup written out as the characters it prints (part of ``iris-norm/2``).

Some ground truth (OmniDocBench, DocLayNet) and some readers (GLM-OCR, PaddleOCR-VL,
Granite-Docling) write formulas as LaTeX: ``$\\mathbf{a}_{(1)}$`` for a printed "a(1)". Both sides go
through ``plain_math`` so that neither is charged for the markup:

- ``$...$``, ``\\(...\\)`` and ``\\[...\\]`` marks go when there is a formula between them; any other
  ``$`` is a currency sign and stays;
- a command that prints a symbol becomes that symbol (``\\times`` -> ``×``), ``\\frac{a}{b}`` becomes
  ``a/b``, any other command (font, size, spacing) is dropped and its argument kept;
- ``^``, ``_`` and braces go, and so do plain spaces inside a formula, which LaTeX does not print;
  spaces it does print (``~``, ``\\,``, ``\\quad``) stay, and one is put after a comma, around
  relations (``=``, ``<``, ``>`` ...) and around an operator between two operands (``+``, ``±``, ``×``
  ...; not in an index or exponent, nor for a sign), as they are typeset;
- text with only symbol commands and no marks (a table cell ``2.67 \\pm 1.15 (3)``) keeps its spaces.

Text without LaTeX comes back unchanged. The layout of a displayed formula (fractions, limits,
matrices) has no plain-text form, so pages with displayed formulas are marked incomplete instead
(``gt.PageGT.complete``).
"""

from __future__ import annotations

import re

_SYMBOLS = {
    "times": "×", "cdot": "·", "pm": "±", "mp": "∓", "div": "÷", "ast": "*", "star": "⋆", "circ": "∘",
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠", "approx": "≈", "sim": "~", "simeq": "≃",
    "equiv": "≡", "cong": "≅", "propto": "∝", "ll": "≪", "gg": "≫", "to": "→", "rightarrow": "→",
    "longrightarrow": "→", "leftarrow": "←", "leftrightarrow": "↔", "Rightarrow": "⇒", "Leftrightarrow": "⇔",
    "mapsto": "↦", "uparrow": "↑", "downarrow": "↓", "infty": "∞", "partial": "∂", "nabla": "∇", "int": "∫",
    "oint": "∮", "sum": "∑", "prod": "∏", "sqrt": "√", "in": "∈", "notin": "∉", "ni": "∋", "subset": "⊂",
    "subseteq": "⊆", "supset": "⊃", "supseteq": "⊇", "cup": "∪", "cap": "∩", "emptyset": "∅", "forall": "∀",
    "exists": "∃", "neg": "¬", "wedge": "∧", "vee": "∨", "oplus": "⊕", "otimes": "⊗", "perp": "⊥", "parallel": "∥",
    "angle": "∠", "degree": "°", "prime": "'", "dots": "...", "ldots": "...", "cdots": "...", "dotsc": "...",
    "dotsb": "...", "vdots": "...", "ddots": "...", "bullet": "•", "dagger": "†", "ddagger": "‡", "ell": "ℓ",
    "hbar": "ℏ", "Re": "ℜ", "Im": "ℑ", "aleph": "ℵ", "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋",
    "lceil": "⌈", "rceil": "⌉", "mid": "|", "vert": "|", "Vert": "‖", "colon": ":", "S": "§", "P": "¶",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
    "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "pi": "π", "varpi": "ϖ", "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς", "tau": "τ",
    "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ",
    "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ",
    "Omega": "Ω",
}
# Functions are printed by name.
_NAMES = ("sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "log",
          "ln", "exp", "lim", "max", "min", "sup", "inf", "det", "dim", "ker", "gcd", "mod", "deg", "arg")
_SYMBOLS.update({n: n for n in _NAMES})

# Commands that only set the layout or font: dropped, their argument kept.
_LAYOUT = ("frac", "dfrac", "tfrac", "begin", "end", "mathbf", "mathrm", "mathit", "mathcal", "mathbb", "mathsf",
           "mathfrak", "boldsymbol", "bm", "bf", "rm", "it", "text", "textrm", "textbf", "textit", "mbox",
           "operatorname", "overline", "underline", "bar", "hat", "tilde", "vec", "dot", "ddot", "mathring", "left",
           "right", "big", "Big", "bigl", "bigr", "limits", "nolimits", "displaystyle", "textstyle", "quad", "qquad",
           "overset", "underset", "stackrel", "binom", "tag", "label")
_KNOWN = "|".join(sorted([*_SYMBOLS, *_LAYOUT], key=len, reverse=True))
# What makes a piece of text LaTeX. Only known commands count, so a path such as C:\\new stays.
_LATEX = r"\\(?:" + _KNOWN + r")(?![A-Za-z])|[_^]\s*\{"
_IS_LATEX = re.compile(_LATEX)
_INLINE = re.compile(r"\$\$?([^$]*?(?:" + _LATEX + r")[^$]*?)\$\$?|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
# $m$ or $y = mx + b$: starts with a letter, short and without ordinary words, so not two prices.
_PLAIN_INLINE = re.compile(r"\$([A-Za-z](?:(?![A-Za-z]{3})[A-Za-z0-9\s=+*/<>(),.'|-]){0,40})\$")
_FRAC = re.compile(r"\\[dt]?frac\s*\{((?:[^{}]|\{[^{}]*\})*)\}\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
_TEXT = re.compile(r"\\(?:text|textrm|textbf|textit|mbox)\*?\s*\{([^{}]*)\}")
_ENVIRONMENT = re.compile(r"\\(?:begin|end)\s*\{[^{}]*\}(?:\s*\{[lcr|\s]*\})?")
_FUNCTION = re.compile(r"\\(" + "|".join(sorted(_NAMES, key=len, reverse=True)) + r")(?![A-Za-z])")
_DEGREE = re.compile(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ(?![A-Za-z]))")
_COMMAND = re.compile(r"\\([A-Za-z]+)\*?")
_PRINTED_SPACE = re.compile(r"\\[,;: ]|\\q?quad(?![A-Za-z])|~")
_RELATIONS = "=<>≤≥≠≈≃≡≅∝→←↔⇒⇔∈∉⊂⊆⊃⊇"
_OPERATORS = "+±∓×÷·*⋆∘∪∩∧∨⊕⊗-"  # the minus last: they are used inside [...]
_NO_OPERAND = rf"\s\x00(\[⟨,;{_RELATIONS}{_OPERATORS}"  # before an operator: it is a sign then
_OPERATOR = re.compile(rf"(?<=[^{_NO_OPERAND}])[\s\x00]*([{_OPERATORS}])(?!\x01)[\s\x00]*(?=[^\s\x00)\]])")
_RELATION = re.compile(rf"\s*([{_RELATIONS}])\s*")
_SCRIPT = re.compile(rf"[_^]\s*(?:\{{([^{{}}]*)\}}|([{_OPERATORS}]))")
_SYMBOL = re.compile(r"\\(" + "|".join(sorted(_SYMBOLS, key=len, reverse=True)) + r")(?![A-Za-z])\s*")
_SPACE = "\x00"  # a space that is printed, so it survives the removal of the others
_TIGHT = "\x01"  # after an operator that is printed without spaces


def _formula(s: str) -> str:
    s = _ENVIRONMENT.sub(" ", s)
    s = _TEXT.sub(lambda m: _tight(re.sub(r"\s+", "" if _letter_spaced(m[1]) else _SPACE, m[1])), s)
    for _ in range(4):  # nested fractions, innermost first
        s, n = _FRAC.subn(r"{\1}/{\2}", s)
        if not n:
            break
    s = s.replace(r"\\", _SPACE).replace("&", _SPACE)  # matrix rows and columns
    s = _DEGREE.sub("°", s)
    s = _PRINTED_SPACE.sub(_SPACE, s)
    s = _FUNCTION.sub(rf"{_SPACE}\1{_SPACE}", s)
    s = _COMMAND.sub(lambda m: _SYMBOLS.get(m[1], ""), s)
    s = re.sub(r"\\([%$#&_{}])", r"\1", s)
    for _ in range(4):  # nested indices, innermost first
        s, n = _SCRIPT.subn(lambda m: _tight(m[1] if m[1] is not None else m[2]), s)
        if not n:
            break
    s = re.sub(r"[\\^_{}]", "", s)
    s = _OPERATOR.sub(rf"{_SPACE}\1{_SPACE}", s).replace(_TIGHT, "")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r",(?=[^\s\d])", ", ", s)
    s = _RELATION.sub(r" \1 ", s)
    s = re.sub(_SPACE + r"+(?=[.,;:)\]]|$)", "", s)
    return re.sub(r" {2,}", " ", s.replace(_SPACE, " ")).strip()


def _tight(s: str) -> str:
    return re.sub(rf"([{_OPERATORS}])(?!{_TIGHT})", rf"\1{_TIGHT}", s)


def _symbols(s: str) -> str:
    """Text whose only markup is symbol commands: they become their symbols, other spaces stay."""
    def symbol(m: re.Match[str]) -> str:
        c = _SYMBOLS[m[1]]
        before = s[: m.start()].rstrip()
        sign = not before or re.match(rf"[{_NO_OPERAND}]", before[-1]) is not None
        spaced = c in _RELATIONS or (c in _OPERATORS and not sign)
        return f" {c} " if spaced else c

    return re.sub(r" {2,}", " ", _SYMBOL.sub(symbol, s)).strip()


def _letter_spaced(s: str) -> bool:
    """``m g`` for a printed "mg": some ground truth puts a space between all letters."""
    parts = s.replace("~", " ").split()
    return len(parts) > 1 and all(len(p) == 1 for p in parts)


def plain_math(text: str) -> str:
    """``text`` with its LaTeX formulas written as plain characters (see the module text)."""
    if "$" in text:
        text = _PLAIN_INLINE.sub(lambda m: _formula(m[1]), text)
    if "\\" not in text and "{" not in text:
        return text
    out = _INLINE.sub(lambda m: _formula(m[1] or m[2] or m[3] or ""), text)
    # A reader may give a formula without marks around it (a line of its own).
    if not _IS_LATEX.search(out) or not _mostly_formula(out):
        return out
    return _formula(out) if re.search(r"[\\{}]", _SYMBOL.sub("", out)) else _symbols(out)


def _mostly_formula(s: str) -> bool:
    """True for an unmarked formula: it has no run of two ordinary words."""
    bare = _COMMAND.sub(" ", _TEXT.sub(" ", s))
    return re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}", bare) is None
