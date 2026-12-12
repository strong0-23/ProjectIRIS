"""The eval/*.py wrappers start in the Python that runs them (no ``#!`` line for the Windows ``py``
launcher to follow) and, when that Python lacks a package, say which Python it is and how to
install the requirements into it, without a traceback (WO-006, DECISIONS E19)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from iris_eval import preflight

REPO = Path(__file__).resolve().parents[3]
EVAL = REPO / "eval"
THIRD_PARTY = ("rapidfuzz", "apted", "PIL", "pyarrow")  # research/eval/requirements.txt, runtime part
# What each wrapper checks at start-up; the rest of THIRD_PARTY must not stop it from starting.
NEEDS = {
    "prepare": {"rapidfuzz", "apted", "pyarrow"},  # pyarrow: the CORD v2 converter (E12, E19)
    "private": {"rapidfuzz", "apted", "PIL"},
    "run_reader": {"rapidfuzz", "apted", "PIL"},
    "score": {"rapidfuzz", "apted", "PIL"},
    "export_dev": {"rapidfuzz", "apted", "PIL", "pyarrow"},  # prepares every fetched dataset
    "fetch_pack": set(),  # standard library only
    "download": set(),  # standard library only
}

# Runs a wrapper as ``python eval/<script>.py`` would, with some modules made unimportable
# (``sys.modules[name] = None``: ``import`` raises ModuleNotFoundError and find_spec finds nothing).
SHIM = ("import runpy, sys\n"
        "blocked, script = sys.argv[1], sys.argv[2]\n"
        "for name in filter(None, blocked.split(',')):\n"
        "    sys.modules[name] = None\n"
        "sys.argv = sys.argv[2:]\n"
        "runpy.run_path(script, run_name='__main__')\n")


def _env(tmp: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "OCR_PRIVATE_DATA", "OCR_PRIVATE_SEEN", "IRIS_EVAL_DATA")}
    env["IRIS_EVAL_DATA"] = str(tmp / "data")
    return env


def _run(tmp: Path, script: str, blocked: tuple[str, ...] | set[str], *args: str,
         cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-c", SHIM, ",".join(sorted(blocked)), str(EVAL / f"{script}.py"), *args],
                          cwd=cwd or tmp, env=_env(tmp), capture_output=True, text=True, timeout=120)


def test_no_eval_script_starts_with_a_shebang() -> None:
    scripts = sorted(EVAL.glob("*.py"))
    assert {p.stem for p in scripts} == set(NEEDS)  # a new script gets a NEEDS entry and these checks
    for p in scripts:
        assert not p.read_bytes().startswith(b"#!"), p.name


@pytest.mark.parametrize("script", sorted(NEEDS))
def test_wrapper_starts_when_everything_is_installed(tmp_path: Path, script: str) -> None:
    r = _run(tmp_path, script, (), "--help")
    assert r.returncode == 0, r.stderr
    assert "usage:" in r.stdout and r.stderr == ""


@pytest.mark.parametrize("script,module", [(s, m) for s in sorted(NEEDS) for m in THIRD_PARTY])
def test_one_missing_package(tmp_path: Path, script: str, module: str) -> None:
    r = _run(tmp_path, script, (module,), "--help")
    assert "Traceback" not in r.stderr, r.stderr
    if module not in NEEDS[script]:  # not needed to start: runs as before
        assert r.returncode == 0 and "usage:" in r.stdout, r.stderr
        return
    assert r.returncode == preflight.EXIT_MISSING
    assert r.stdout == ""
    shown = preflight.DISTRIBUTIONS.get(module, module)
    assert f"{script}.py: this Python does not have the package it needs: {shown}" in r.stderr
    assert f"Python in use: {sys.executable} (Python {sys.version_info[0]}.{sys.version_info[1]}." in r.stderr
    assert f'"{sys.executable}" -m pip install -r ' in r.stderr
    assert "requirements.txt" in r.stderr


def test_every_missing_package_named_and_command_from_the_repository_root(tmp_path: Path) -> None:
    r = _run(tmp_path, "private", set(THIRD_PARTY), "status", "--private-dir", str(tmp_path), cwd=REPO)
    assert r.returncode == preflight.EXIT_MISSING and "Traceback" not in r.stderr, r.stderr
    assert "packages it needs: rapidfuzz, apted, Pillow (imported as PIL)." in r.stderr
    rel = os.path.join("research", "eval", "requirements.txt")
    assert f'"{sys.executable}" -m pip install -r {rel}\n' in r.stderr  # as written, from the repo root
    assert len(r.stderr.splitlines()) <= 5  # short


def test_command_from_another_folder_names_the_requirements_file_in_full(tmp_path: Path) -> None:
    r = _run(tmp_path, "score", {"apted"}, "--help")
    assert r.returncode == preflight.EXIT_MISSING
    assert f"-m pip install -r {preflight._quoted(str(preflight.REQUIREMENTS))}" in r.stderr


def test_install_command_and_message() -> None:
    req = REPO / "research" / "eval" / "requirements.txt"
    assert preflight.REQUIREMENTS == req
    win_exe = r"C:\Users\someone\AppData\Local\Programs\Python\Python314\python.exe"
    assert preflight.install_command(cwd=REPO, executable=win_exe) == \
        f'"{win_exe}" -m pip install -r {os.path.join("research", "eval", "requirements.txt")}'
    assert preflight.install_command(cwd=REPO / "research" / "eval", executable="py") == \
        '"py" -m pip install -r requirements.txt'
    spaced = Path("/tmp/a folder/requirements.txt")
    assert preflight.install_command(spaced, cwd=REPO, executable="py").endswith(f'-r "{spaced.resolve()}"')
    msg = preflight.message("private.py", ["PIL"], command="CMD", windows=True)
    assert msg.splitlines()[0] == ("private.py: this Python does not have the package it needs: "
                                   "Pillow (imported as PIL).")
    assert "    CMD" in msg and "PowerShell" in msg
    assert "PowerShell" not in preflight.message("private.py", ["PIL"], command="CMD", windows=False)


def test_missing_and_require_in_process(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert preflight.missing(["json", "rapidfuzz"]) == []
    assert preflight.missing(["iris_eval_no_such_module", "json"]) == ["iris_eval_no_such_module"]
    preflight.require("score.py", "json", "rapidfuzz")  # all there: returns, prints nothing
    assert capsys.readouterr().err == ""
    monkeypatch.setitem(sys.modules, "apted", None)
    with pytest.raises(SystemExit) as exc:
        preflight.require("score.py", "rapidfuzz", "apted")
    assert exc.value.code == preflight.EXIT_MISSING
    assert "score.py: this Python does not have the package it needs: apted." in capsys.readouterr().err


def test_preflight_uses_the_standard_library_only(tmp_path: Path) -> None:
    code = ("import sys\n"
            f"for n in {THIRD_PARTY!r}: sys.modules[n] = None\n"
            f"sys.path.insert(0, {str(REPO / 'research' / 'eval')!r})\n"
            "import iris_eval.preflight\n"
            "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=_env(tmp_path), capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
