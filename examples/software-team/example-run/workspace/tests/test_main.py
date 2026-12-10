import importlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "durationkit", *args],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=env,
        timeout=60,
    )


def test_import_does_not_run_main():
    # Importing the module must not execute main() or exit.
    mod = importlib.import_module("durationkit.__main__")
    from durationkit.cli import main

    assert mod.main is main


def test_seconds():
    r = run("seconds", "PT1H30M")
    assert r.returncode == 0
    assert r.stdout == "5400\n"
    assert r.stderr == ""


def test_seconds_fractional():
    r = run("seconds", "PT1.5S")
    assert r.returncode == 0
    assert r.stdout == "1.5\n"


def test_normalize():
    r = run("normalize", "PT90M")
    assert r.returncode == 0
    assert r.stdout == "PT1H30M\n"


def test_format():
    r = run("format", "P0Y1DT0H")
    assert r.returncode == 0
    assert r.stdout == "P1D\n"


def test_invalid_duration_exit_code_2():
    r = run("format", "garbage")
    assert r.returncode == 2
    assert r.stdout == ""
    assert r.stderr.startswith("error:")
    assert "garbage" in r.stderr
    assert r.stderr.count("\n") == 1


def test_seconds_with_months_exit_code_2():
    r = run("seconds", "P1M")
    assert r.returncode == 2
    assert r.stdout == ""
    assert r.stderr.startswith("error:")


def test_unknown_command_exit_code_2():
    r = run("bogus", "P1D")
    assert r.returncode == 2
    assert r.stdout == ""
    assert r.stderr.startswith("error:")


def test_wrong_argument_count_exit_code_2():
    for args in ([], ["format"], ["format", "P1D", "extra"]):
        r = run(*args)
        assert r.returncode == 2
        assert r.stdout == ""
        assert r.stderr.startswith("error:")
