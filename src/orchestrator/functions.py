"""Loading user Python functions named in pipelines (``helpers.py:name`` or ``package.module:name``)."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import inspect
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any


class FunctionLoadError(ValueError):
    pass


class FunctionMissing(FunctionLoadError):
    """The module loaded, but has no such function."""


_cache: dict[tuple[str, Path], Callable[..., Any]] = {}


def load_function(ref: str, base_dir: Path) -> Callable[..., Any]:
    """Resolve ``ref`` to a callable.

    ``path/to/file.py:name`` is loaded from a file (relative to ``base_dir``, the pipeline's folder);
    ``package.module:name`` is imported normally.
    """
    key = (ref, base_dir)
    if key in _cache:
        return _cache[key]
    if ":" not in ref:
        raise FunctionLoadError(f"function '{ref}' must be written 'file.py:name' or 'module:name'")
    target, name = ref.rsplit(":", 1)
    if target.endswith(".py"):
        path = (base_dir / target).resolve()
        if not path.exists():
            raise FunctionLoadError(f"function file not found: {path}")
        module_name = f"_orchestrator_user_{abs(hash(str(path)))}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise FunctionLoadError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            del sys.modules[module_name]
            raise FunctionLoadError(f"error importing {path}: {type(exc).__name__}: {exc}") from exc
    else:
        try:
            module = importlib.import_module(target)
        except ImportError as exc:
            raise FunctionLoadError(f"cannot import module '{target}': {exc}") from exc
    fn = getattr(module, name, None)
    if fn is None or not callable(fn):
        raise FunctionMissing(f"'{name}' is not a function in {target}")
    _cache[key] = fn
    return fn


async def call_function(fn: Callable[..., Any], kwargs: dict[str, Any], *args: Any) -> Any:
    """Call a sync or async function (sync ones run in a worker thread)."""
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    return await asyncio.to_thread(fn, *args, **kwargs)
