"""On-demand installs of optional libraries (via snoozy)."""

from __future__ import annotations

from types import ModuleType

import snoozy

_LAZY = snoozy.LazyImporter(
    "py-orc",  # the distribution name: what pip installs
    env_var="ORCHESTRATOR_AUTO_INSTALL",
    set_autoinstall_name="orchestrator.set_autoinstall",
)

set_autoinstall = _LAZY.set_autoinstall


def lazy_import(module: str, extra: str, purpose: str) -> ModuleType:
    """Import ``module``, installing the ``py-orc[extra]`` libraries if allowed (else ToolError)."""
    try:
        return _LAZY.lazy_import(module, extra, purpose)
    except ImportError as exc:
        from .tools.core import ToolError  # not at the top: the tools package imports this module

        raise ToolError(str(exc)) from exc
