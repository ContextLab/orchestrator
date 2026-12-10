"""Safe expressions over step results.

Expressions appear in ``when:``, ``until:``, ``value:``, ``for_each:``, ``collect:``, ``outputs:``,
check ``expr:`` fields, and in input values that start with ``$`` or ``=``.

Syntax is a small subset of Python. References to data are written ``$name`` and can be followed by
``.field`` and ``[index]``: ``$search.sources[0].url``. Allowed: literals, ``and/or/not``, comparisons
(including ``in``), arithmetic, ``x if c else y``, list/dict literals, list comprehensions, and calls to
the functions in :data:`FUNCTIONS`. Field access on a ``null`` value yields ``null`` (so
``$previous.review.feedback`` is ``null`` on the first loop iteration); field access on a missing key
is an error.

Nothing else is evaluated: no attribute access on Python objects, no imports, no method calls.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass
from typing import Any

REF_PREFIX = "__ref_"
_REF = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


class ExprError(ValueError):
    """An expression is malformed or failed to evaluate."""


def _join(items: list[Any], sep: str = ", ") -> str:
    return sep.join(str(i) for i in items)


def _unique(items: list[Any]) -> list[Any]:
    seen: list[Any] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def _flatten(items: list[list[Any]]) -> list[Any]:
    return [x for sub in items for x in (sub or [])]


def _count(items: list[Any] | str, value: Any = True) -> int:
    if isinstance(items, str):  # occurrences of a substring
        return items.count(value)
    return sum(1 for i in items if i == value)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


FUNCTIONS: dict[str, Any] = {
    "len": len,
    "min": min,
    "max": max,
    "sum": sum,
    "any": any,
    "all": all,
    "sorted": sorted,
    "round": round,
    "abs": abs,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "range": range,
    "lower": lambda s: s.lower(),
    "upper": lambda s: s.upper(),
    "strip": lambda s: s.strip(),
    "contains": lambda s, sub: sub in s,
    "startswith": lambda s, p: s.startswith(p),
    "endswith": lambda s, p: s.endswith(p),
    "split": lambda s, sep=None: s.split(sep),
    "join": _join,
    "unique": _unique,
    "flatten": _flatten,
    "count": _count,
    "keys": lambda d: list(d.keys()),
    "values": lambda d: list(d.values()),
    "get": lambda d, k, default=None: d.get(k, default) if isinstance(d, dict) else default,
    "json": _json,
}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}


def _translate(source: str) -> str:
    """Replace ``$name`` (outside string literals) with a Python identifier."""
    out: list[str] = []
    i = 0
    quote: str | None = None
    while i < len(source):
        ch = source[i]
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < len(source):
                out.append(source[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "$":
            match = _REF.match(source, i)
            if not match:
                raise ExprError(f"'$' must be followed by a name in: {source}")
            out.append(REF_PREFIX + match.group(1))
            i = match.end()
            continue
        out.append(ch)
        i += 1
    if quote:
        raise ExprError(f"unterminated string in: {source}")
    return "".join(out)


@dataclass(frozen=True)
class Reference:
    """A data reference found in an expression: ``$root.a[0].b`` → root='root', path=['a', 0, 'b'].

    ``path`` stops at the first segment that is not a constant (e.g. ``$x[$i]``)."""

    root: str
    path: tuple[str | int, ...]

    def __str__(self) -> str:
        text = "$" + self.root
        for seg in self.path:
            text += f"[{seg}]" if isinstance(seg, int) else f".{seg}"
        return text


class Expression:
    """A parsed expression. Parse once (at validation), evaluate many times."""

    def __init__(self, source: str):
        if not isinstance(source, str) or not source.strip():
            raise ExprError("empty expression")
        self.source = source.strip()
        try:
            self.tree = ast.parse(_translate(self.source), mode="eval")
        except SyntaxError as exc:
            raise ExprError(f"cannot parse expression '{self.source}': {exc.msg}") from None
        self._check(self.tree.body, bound=frozenset())

    def __repr__(self) -> str:
        return f"Expression({self.source!r})"

    # ------------------------------------------------------------ static checks
    def _check(self, node: ast.AST, bound: frozenset[str]) -> None:
        if isinstance(node, ast.Constant):
            return
        if isinstance(node, ast.Name):
            if node.id.startswith(REF_PREFIX) or node.id in bound:
                return
            if node.id in ("true", "false", "null"):
                raise ExprError(f"use True/False/None instead of '{node.id}' in '{self.source}'")
            raise ExprError(
                f"unknown name '{node.id}' in '{self.source}' (data references start with '$')"
            )
        if isinstance(node, ast.Attribute):
            self._check(node.value, bound)
            return
        if isinstance(node, ast.Subscript):
            self._check(node.value, bound)
            self._check(node.slice, bound)
            return
        if isinstance(node, ast.Slice):
            for part in (node.lower, node.upper, node.step):
                if part is not None:
                    self._check(part, bound)
            return
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                self._check(value, bound)
            return
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOPS:
                raise ExprError(f"operator not allowed in '{self.source}'")
            self._check(node.left, bound)
            self._check(node.right, bound)
            return
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, ast.Not | ast.USub | ast.UAdd):
                raise ExprError(f"operator not allowed in '{self.source}'")
            self._check(node.operand, bound)
            return
        if isinstance(node, ast.Compare):
            for op in node.ops:
                if type(op) not in _CMPOPS:
                    raise ExprError(f"comparison not allowed in '{self.source}'")
            self._check(node.left, bound)
            for comp in node.comparators:
                self._check(comp, bound)
            return
        if isinstance(node, ast.IfExp):
            for part in (node.test, node.body, node.orelse):
                self._check(part, bound)
            return
        if isinstance(node, ast.List | ast.Tuple):
            for elt in node.elts:
                self._check(elt, bound)
            return
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if key is None:
                    raise ExprError(f"'**' is not allowed in '{self.source}'")
                self._check(key, bound)
            for value in node.values:
                self._check(value, bound)
            return
        if isinstance(node, ast.ListComp):
            if len(node.generators) != 1:
                raise ExprError(f"only one 'for' per comprehension in '{self.source}'")
            gen = node.generators[0]
            if not isinstance(gen.target, ast.Name):
                raise ExprError(f"comprehension target must be a name in '{self.source}'")
            self._check(gen.iter, bound)
            inner = bound | {gen.target.id}
            for cond in gen.ifs:
                self._check(cond, inner)
            self._check(node.elt, inner)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                name = node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func)
                raise ExprError(
                    f"function '{name}' is not available in '{self.source}' "
                    f"(available: {', '.join(sorted(FUNCTIONS))})"
                )
            if node.keywords:
                raise ExprError(f"keyword arguments are not allowed in '{self.source}'")
            for arg in node.args:
                self._check(arg, bound)
            return
        raise ExprError(f"'{ast.unparse(node)}' is not allowed in expressions ('{self.source}')")

    # ---------------------------------------------------------------- references
    def references(self) -> list[Reference]:
        refs: list[Reference] = []

        def visit(node: ast.AST) -> None:
            if isinstance(node, ast.Attribute | ast.Subscript):
                ref = _reference_chain(node)
                if ref is not None:
                    refs.append(ref)
                    # still visit dynamic subscripts for their own references
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Subscript) and _constant_index(sub.slice) is None:
                            visit(sub.slice)
                    return
            if isinstance(node, ast.Name) and node.id.startswith(REF_PREFIX):
                refs.append(Reference(node.id[len(REF_PREFIX):], ()))
                return
            for child in ast.iter_child_nodes(node):
                visit(child)

        visit(self.tree.body)
        return refs

    def call_arguments(self) -> list[tuple[str, int, Reference]]:
        """``(function, argument position, reference)`` for every call argument that is a reference."""
        found = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                for i, arg in enumerate(node.args):
                    ref = _reference_chain(arg)
                    if ref is not None and not any(isinstance(n, ast.Subscript)
                                                   and _constant_index(n.slice) is None
                                                   for n in ast.walk(arg)):
                        found.append((arg.col_offset, node.func.id, i, ref))
        return [item[1:] for item in sorted(found, key=lambda item: item[0])]

    def bare_reference(self) -> Reference | None:
        """If the whole expression is a single reference, return it."""
        refs = self.references()
        if len(refs) == 1 and _TRANSLATED_REF_ONLY.fullmatch(self.source):
            return refs[0]
        return None

    # ---------------------------------------------------------------- evaluation
    def evaluate(self, scope: dict[str, Any]) -> Any:
        try:
            return _Evaluator(scope, self.source).eval(self.tree.body, {})
        except ExprError:
            raise
        except Exception as exc:  # arithmetic errors, bad function arguments, ...
            raise ExprError(f"error evaluating '{self.source}': {type(exc).__name__}: {exc}") from None


def _reference_chain(node: ast.AST) -> Reference | None:
    """The reference that ``node`` is, if it is a ``$name`` followed by constant fields/indexes."""
    path: list[str | int] = []
    while True:
        if isinstance(node, ast.Attribute):
            path.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Subscript):
            index = _constant_index(node.slice)
            if index is not None:
                path.append(index)
            else:
                path.clear()  # dynamic index: only the part before it is checkable
            node = node.value
        else:
            break
    if isinstance(node, ast.Name) and node.id.startswith(REF_PREFIX):
        return Reference(node.id[len(REF_PREFIX):], tuple(reversed(path)))
    return None


def _constant_index(node: ast.AST) -> int | str | None:
    """The value of a literal subscript (``[0]``, ``[-1]``, ``['k']``), else None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _constant_index(node.operand)
        return -inner if isinstance(inner, int) and not isinstance(inner, bool) else None
    value = getattr(node, "value", None)
    if isinstance(node, ast.Constant) and isinstance(value, int | str) and not isinstance(value, bool):
        return value
    return None


_TRANSLATED_REF_ONLY = re.compile(
    r"\$[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*|\[-?\d+\]|\['[^']*'\]|\[\"[^\"]*\"\])*"
)


class _Evaluator:
    def __init__(self, scope: dict[str, Any], source: str):
        self.scope = scope
        self.source = source

    def eval(self, node: ast.AST, local: dict[str, Any]) -> Any:
        method = getattr(self, "_" + type(node).__name__)
        return method(node, local)

    def _Constant(self, node: ast.Constant, local):  # noqa: N802
        return node.value

    def _Name(self, node: ast.Name, local):  # noqa: N802
        if node.id in local:
            return local[node.id]
        name = node.id[len(REF_PREFIX):]
        if name not in self.scope:
            raise ExprError(f"'${name}' is not defined here (in '{self.source}')")
        return self.scope[name]

    def _get(self, base: Any, key: Any) -> Any:
        if base is None:
            return None
        if isinstance(base, dict):
            if key not in base:
                raise ExprError(
                    f"no field '{key}' (available: {', '.join(map(str, base))}) in '{self.source}'"
                )
            return base[key]
        if isinstance(base, list | str) and isinstance(key, int):
            if not -len(base) <= key < len(base):
                raise ExprError(f"index {key} out of range (length {len(base)}) in '{self.source}'")
            return base[key]
        raise ExprError(f"cannot take [{key!r}] of a {type(base).__name__} in '{self.source}'")

    def _Attribute(self, node: ast.Attribute, local):  # noqa: N802
        return self._get(self.eval(node.value, local), node.attr)

    def _Subscript(self, node: ast.Subscript, local):  # noqa: N802
        base = self.eval(node.value, local)
        if isinstance(node.slice, ast.Slice):
            if base is None:
                return None
            parts = [None if p is None else self.eval(p, local) for p in
                     (node.slice.lower, node.slice.upper, node.slice.step)]
            return base[slice(*parts)]
        return self._get(base, self.eval(node.slice, local))

    def _BoolOp(self, node: ast.BoolOp, local):  # noqa: N802
        if isinstance(node.op, ast.And):
            result: Any = True
            for value in node.values:
                result = self.eval(value, local)
                if not result:
                    return result
            return result
        result = False
        for value in node.values:
            result = self.eval(value, local)
            if result:
                return result
        return result

    def _BinOp(self, node: ast.BinOp, local):  # noqa: N802
        return _BINOPS[type(node.op)](self.eval(node.left, local), self.eval(node.right, local))

    def _UnaryOp(self, node: ast.UnaryOp, local):  # noqa: N802
        value = self.eval(node.operand, local)
        if isinstance(node.op, ast.Not):
            return not value
        if isinstance(node.op, ast.USub):
            return -value
        return +value

    def _Compare(self, node: ast.Compare, local):  # noqa: N802
        left = self.eval(node.left, local)
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = self.eval(comp, local)
            if not _CMPOPS[type(op)](left, right):
                return False
            left = right
        return True

    def _IfExp(self, node: ast.IfExp, local):  # noqa: N802
        return self.eval(node.body if self.eval(node.test, local) else node.orelse, local)

    def _List(self, node: ast.List, local):  # noqa: N802
        return [self.eval(e, local) for e in node.elts]

    _Tuple = _List

    def _Dict(self, node: ast.Dict, local):  # noqa: N802
        return {self.eval(k, local): self.eval(v, local) for k, v in zip(node.keys, node.values, strict=True)}

    def _ListComp(self, node: ast.ListComp, local):  # noqa: N802
        gen = node.generators[0]
        items = self.eval(gen.iter, local)
        if items is None:
            return []
        out = []
        for item in items:
            inner = {**local, gen.target.id: item}
            if all(self.eval(cond, inner) for cond in gen.ifs):
                out.append(self.eval(node.elt, inner))
        return out

    def _Call(self, node: ast.Call, local):  # noqa: N802
        func = FUNCTIONS[node.func.id]
        return func(*[self.eval(a, local) for a in node.args])


def is_expression_value(value: Any) -> bool:
    """Input values that are strings starting with ``$`` or ``=`` are expressions."""
    return isinstance(value, str) and (value.startswith("$") or value.startswith("="))


def value_expression(value: str) -> Expression:
    if value.startswith("="):
        return Expression(value[1:])
    return Expression(value)
