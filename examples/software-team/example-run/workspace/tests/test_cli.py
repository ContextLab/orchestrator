import sys

import pytest

from durationkit.cli import main


def run(capsys, argv):
    code = main(argv)
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize(
    "command,text,expected",
    [
        ("seconds", "PT1H30M", "5400"),
        ("seconds", "PT1.5S", "1.5"),
        ("seconds", "PT1,5S", "1.5"),
        ("seconds", "P1W", "604800"),
        ("seconds", "P1D", "86400"),
        ("seconds", "PT0S", "0"),
        ("normalize", "PT90M", "PT1H30M"),
        ("normalize", "PT36H", "P1DT12H"),
        ("normalize", "PT3725.5S", "PT1H2M5.5S"),
        ("normalize", "P1D", "P1D"),
        ("normalize", "P1Y2M", "P1Y2M"),
        ("format", "P0Y1DT0H", "P1D"),
        ("format", "P3Y6M4DT12H30M5S", "P3Y6M4DT12H30M5S"),
        ("format", "PT1,5S", "PT1.5S"),
        ("format", "P1M", "P1M"),
        ("format", "PT1M", "PT1M"),
        ("format", "PT0S", "PT0S"),
    ],
)
def test_success(capsys, command, text, expected):
    code, out, err = run(capsys, [command, text])
    assert code == 0
    assert out == expected + "\n"
    assert err == ""


@pytest.mark.parametrize("text", ["P", "PT", "p1d", "P1.5D", " P1D", "P1D ", "P1DT", "abc", ""])
@pytest.mark.parametrize("command", ["seconds", "normalize", "format"])
def test_invalid_text(capsys, command, text):
    code, out, err = run(capsys, [command, text])
    assert code == 2
    assert out == ""
    assert err.startswith("error: ")
    assert err.endswith("\n")
    assert err.count("\n") == 1


def test_error_message_contains_text(capsys):
    code, out, err = run(capsys, ["format", "P1D1Y"])
    assert code == 2
    assert "P1D1Y" in err


@pytest.mark.parametrize("text", ["P1Y", "P2M", "P1Y1DT1H"])
def test_seconds_with_years_or_months(capsys, text):
    code, out, err = run(capsys, ["seconds", text])
    assert code == 2
    assert out == ""
    assert err.startswith("error: ")
    assert err.count("\n") == 1


def test_unknown_command(capsys):
    code, out, err = run(capsys, ["bogus", "P1D"])
    assert code == 2
    assert out == ""
    assert err.startswith("error: ")
    assert err.count("\n") == 1


def test_command_validated_before_parsing(capsys):
    code, out, err = run(capsys, ["bogus", "not a duration"])
    assert code == 2
    assert out == ""
    assert "bogus" in err
    assert err.count("\n") == 1


def test_command_is_case_sensitive(capsys):
    code, out, err = run(capsys, ["FORMAT", "P1D"])
    assert code == 2
    assert out == ""
    assert err.startswith("error: ")


@pytest.mark.parametrize(
    "argv",
    [[], ["format"], ["format", "P1D", "extra"], ["seconds", "PT1S", "PT2S", "PT3S"]],
)
def test_wrong_argument_count(capsys, argv):
    code, out, err = run(capsys, argv)
    assert code == 2
    assert out == ""
    assert err.startswith("error: ")
    assert err.count("\n") == 1


def test_does_not_raise_system_exit(capsys):
    try:
        result = main(["format", "garbage"])
    except SystemExit:  # pragma: no cover
        pytest.fail("main must not call sys.exit")
    assert result == 2


def test_default_argv_uses_sys_argv(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["durationkit", "format", "P0Y1DT0H"])
    code = main()
    out, err = capsys.readouterr()
    assert code == 0
    assert out == "P1D\n"
    assert err == ""


def test_default_argv_none_explicit(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["durationkit", "bogus"])
    code = main(None)
    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert err.startswith("error: ")
