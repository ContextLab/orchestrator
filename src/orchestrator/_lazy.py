"""On-demand installs of optional libraries (via snoozy) and lookup of system programs."""

from __future__ import annotations

from types import ModuleType

import snoozy

from .tools.core import ToolError

_LAZY = snoozy.LazyImporter(
    "orchestrator",
    env_var="ORCHESTRATOR_AUTO_INSTALL",
    set_autoinstall_name="orchestrator.set_autoinstall",
)

set_autoinstall = _LAZY.set_autoinstall


def lazy_import(module: str, extra: str, purpose: str) -> ModuleType:
    """Import ``module``, installing the ``orchestrator[extra]`` libraries if allowed (else ToolError)."""
    try:
        return _LAZY.lazy_import(module, extra, purpose)
    except ImportError as exc:
        raise ToolError(str(exc)) from exc
