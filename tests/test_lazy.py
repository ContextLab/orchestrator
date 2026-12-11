"""Optional-library installs, system programs, and tool-registry assembly (real calls, no mocks)."""

import importlib.util

import pytest

from orchestrator import set_autoinstall
from orchestrator._lazy import lazy_import
from orchestrator.tools import BUILTIN_TOOLS, assemble
from orchestrator.tools.core import ToolError, system_program
from orchestrator.types import ANY


def test_lazy_import_returns_installed_module():
    import yaml

    assert lazy_import("yaml", "documents", "x") is yaml


@pytest.mark.skipif(importlib.util.find_spec("pylsl") is not None, reason="pylsl is installed")
def test_missing_extra_with_autoinstall_off_names_pip_command(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_AUTO_INSTALL", "0")
    with pytest.raises(ToolError) as err:
        lazy_import("pylsl", "devices", "LSL")
    assert 'pip install "orchestrator[devices]"' in str(err.value)


@pytest.mark.skipif(importlib.util.find_spec("pylsl") is not None, reason="pylsl is installed")
def test_set_autoinstall_false_blocks_install(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_AUTO_INSTALL", raising=False)
    with set_autoinstall(False), pytest.raises(ToolError) as err:
        lazy_import("pylsl", "devices", "LSL")
    assert 'pip install "orchestrator[devices]"' in str(err.value)
    assert "orchestrator.set_autoinstall" in str(err.value)


def test_system_program_missing():
    with pytest.raises(ToolError) as err:
        system_program("definitely-not-installed-xyz", brew="b", apt="a", conda="c")
    for command in ("brew install b", "apt-get install -y a", "conda install c"):
        assert command in str(err.value)


def test_system_program_found():
    assert system_program("git", brew="git", apt="git", conda="git").endswith("/git")


def test_assemble_raises_on_duplicate_tool_name():
    tool = BUILTIN_TOOLS["read_file"]
    spec = type(tool)("dup", "d", tool.parameters, ANY, tool.fn)
    assert assemble({"a": [spec]}) == {"dup": spec}
    with pytest.raises(RuntimeError, match="duplicate tool name 'dup' in b"):
        assemble({"a": [spec], "b": [spec]})
