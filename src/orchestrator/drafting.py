"""Helpers for the built-in ``draft`` pipeline, which turns an outline into a pipeline.

The pipeline itself is ``pipelines/draft.yaml`` next to this file; ``orchestrator draft`` runs it.
These functions are its code steps and checks: they split the outline into numbered items, make
sure the plan covers every item, and validate the YAML that the author writes.
"""

from __future__ import annotations

import re
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .validate import problems

DRAFT_PIPELINE = Path(__file__).parent / "pipelines" / "draft.yaml"

_ITEM = re.compile(r"^(?P<indent>[ \t]*)(?:\(?(?:\d+|[a-zA-Z])[.)]|[-*•+])\s+(?P<text>\S.*)$")


def outline_items(outline: str) -> list[dict[str, str]]:
    """Split an outline into items with hierarchical ids ("1", "2", "2.1", ...).

    Numbered or lettered lines (``1.``, ``1)``, ``a.``, ``(b)``) and bullets (``-``, ``*``, ``+``, ``•``)
    start items; deeper indentation
    makes a sub-item; other non-empty lines continue the previous item. Items are numbered by
    position, so "1." twice still gives "1" and "2". If there are no list markers at all, each
    non-empty line is an item.
    """
    items: list[dict[str, Any]] = []
    stack: list[tuple[int, dict[str, Any]]] = []  # (indent, item) for the current path
    for line in outline.splitlines():
        match = _ITEM.match(line)
        if not match:
            if line.strip() and items:
                items[-1]["text"] += " " + line.strip()
            continue
        indent = len(match["indent"].expandtabs(4))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1] if stack else None
        siblings = parent["children"] if parent else [i for i in items if "." not in i["id"]]
        prefix = f"{parent['id']}." if parent else ""
        item = {"id": f"{prefix}{len(siblings) + 1}", "text": match["text"].strip(), "children": []}
        if parent:
            parent["children"].append(item)
        items.append(item)
        stack.append((indent, item))
    if not items:
        lines = [line.strip() for line in outline.splitlines() if line.strip()]
        return [{"id": str(i + 1), "text": text} for i, text in enumerate(lines)]
    return [{"id": i["id"], "text": i["text"]} for i in items]


def plan_covers_outline(output: dict[str, Any], items: list[dict[str, str]]) -> list[str]:
    """Check: every outline item is covered by some planned step, and no step cites an item that
    does not exist. A parent item counts as covered when all of its sub-items are."""
    ids = {item["id"] for item in items}
    covered: set[str] = set()
    found = []
    for step in output["steps"]:
        for ref in step["covers"]:
            if ref not in ids:
                found.append(f"step '{step['id']}' covers '{ref}', which is not an outline item "
                             f"(items: {', '.join(sorted(ids, key=_item_key))})")
            covered.add(ref)
    for item in items:
        children = [i for i in ids if i.startswith(item["id"] + ".")]
        if item["id"] not in covered and not (children and all(c in covered for c in children)):
            found.append(f"outline item {item['id']} ({item['text']!r}) is not covered by any step")
    return found


def yaml_problems(output: dict[str, Any]) -> list[str]:
    """Check: the pipeline YAML in ``output['yaml']`` is valid (an empty list means it is)."""
    return problems(output["yaml"])


def yaml_matches_plan(output: dict[str, Any], plan: dict[str, Any]) -> list[str]:
    """Check: the pipeline has every planned step, input and output, by name."""
    try:
        data = yaml.safe_load(output["yaml"])
    except yaml.YAMLError:
        return []  # reported by yaml_problems
    if not isinstance(data, dict):
        return []
    step_ids = set(_ids(data.get("steps") or []))
    found = [f"planned step '{s['id']}' is missing from the pipeline"
             for s in plan["steps"] if s["id"] not in step_ids]
    for kind, planned in (("input", plan["inputs"]), ("output", plan["outputs"])):
        written = data.get(kind + "s") or {}
        found += [f"planned {kind} '{p['name']}' is missing from the pipeline"
                  for p in planned if p["name"] not in written]
    return found


def syntax_reference() -> str:
    """The pipeline syntax reference, for agents that write pipelines.

    Installed packages carry it as ``orchestrator/reference.md``; a source checkout reads
    ``docs/pipelines.md``.
    """
    packaged = resources.files("orchestrator").joinpath("reference.md")
    if packaged.is_file():
        return packaged.read_text()
    return (Path(__file__).resolve().parents[2] / "docs" / "pipelines.md").read_text()


def _ids(steps: list[Any]) -> list[str]:
    out = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "id" in step:
            out.append(str(step["id"]))
        for key in ("steps", "parallel"):
            if isinstance(step.get(key), list):
                out.extend(_ids(step[key]))
    return out


def _item_key(item_id: str) -> list[int]:
    return [int(part) for part in item_id.split(".")]
