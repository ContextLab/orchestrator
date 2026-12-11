"""The type language used for step outputs and pipeline inputs.

A type is written in YAML as either a string or a mapping:

- ``string``, ``integer``, ``number``, ``boolean``, ``any``
- ``list[T]`` — a list of ``T``; a list of objects is written as a YAML sequence holding one
  mapping (``[{url: string, title: string}]``), or as the quoted string ``"list[{url: string}]"``
- ``enum[a, b, c]`` — one of the listed strings
- ``T?`` — ``T`` or null
- a mapping ``{name: T, ...}`` — an object with exactly these fields, all required
- a descriptor ``{type: T, description: "..."}`` — ``T`` with a description that is shown to the model
  (pipeline inputs may also give ``default:``)

Types are compiled to JSON Schema (in the strict form that OpenAI, Anthropic and LM Studio accept for
constrained decoding) and used to validate every value a step produces.
"""

from __future__ import annotations

import re
import types as pytypes
import typing
from dataclasses import dataclass, field
from typing import Any

import jsonschema
import yaml

PRIMITIVES = ("string", "integer", "number", "boolean", "any")
_DESCRIPTOR_KEYS = {"type", "description", "default"}


class TypeSpecError(ValueError):
    """A type written in a pipeline could not be parsed."""


@dataclass(frozen=True)
class Type:
    kind: str  # one of PRIMITIVES, "list", "object", "enum"
    item: Type | None = None
    fields: tuple[tuple[str, Type], ...] = ()
    values: tuple[str, ...] = ()
    optional: bool = False
    description: str | None = field(default=None, compare=False)

    # ----------------------------------------------------------------- display
    def __str__(self) -> str:
        if self.kind == "list":
            text = f"list[{self.item}]"
        elif self.kind == "enum":
            text = "enum[" + ", ".join(self.values) + "]"
        elif self.kind == "object":
            text = "{" + ", ".join(f"{k}: {v}" for k, v in self.fields) + "}"
        else:
            text = self.kind
        return text + ("?" if self.optional else "")

    # ------------------------------------------------------------- structure
    def field_type(self, name: str) -> Type | None:
        for key, value in self.fields:
            if key == name:
                return value
        return None

    def lookup(self, path: list[str | int]) -> Type:
        """Return the type found by following ``path`` (field names and list indexes).

        Raises ``KeyError`` with a readable message when the path does not exist in this type.
        """
        current: Type = self
        walked = ""
        for segment in path:
            if current.kind == "any":
                return ANY
            if isinstance(segment, int):
                if current.kind != "list":
                    raise KeyError(f"cannot index {walked or 'value'} (type {current}) with [{segment}]")
                current = current.item  # type: ignore[assignment]
                walked += f"[{segment}]"
                continue
            if current.kind != "object":
                raise KeyError(f"{walked or 'value'} has type {current}, which has no field '{segment}'")
            found = current.field_type(segment)
            if found is None:
                names = ", ".join(k for k, _ in current.fields)
                raise KeyError(
                    f"{walked or 'value'} has no field '{segment}' (fields: {names})"
                )
            current = found
            walked += f".{segment}" if walked else segment
        return current

    def as_optional(self) -> Type:
        return Type(self.kind, self.item, self.fields, self.values, True, self.description)

    # ----------------------------------------------------------- json schema
    def json_schema(self) -> dict[str, Any]:
        """JSON Schema in the strict subset accepted for constrained decoding."""
        if self.kind == "string":
            schema: dict[str, Any] = {"type": "string"}
        elif self.kind == "integer":
            schema = {"type": "integer"}
        elif self.kind == "number":
            schema = {"type": "number"}
        elif self.kind == "boolean":
            schema = {"type": "boolean"}
        elif self.kind == "enum":
            schema = {"type": "string", "enum": list(self.values)}
        elif self.kind == "list":
            schema = {"type": "array", "items": self.item.json_schema()}  # type: ignore[union-attr]
        elif self.kind == "object":
            schema = {
                "type": "object",
                "properties": {k: v.json_schema() for k, v in self.fields},
                "required": [k for k, _ in self.fields],
                "additionalProperties": False,
            }
        else:  # any
            return {"description": self.description} if self.description else {}
        if self.optional:
            if "enum" in schema:
                schema = {"anyOf": [schema, {"type": "null"}]}
            else:
                schema["type"] = [schema["type"], "null"]
        if self.description:
            schema["description"] = self.description
        return schema

    def contains_any(self) -> bool:
        if self.kind == "any":
            return True
        if self.kind == "list":
            return self.item.contains_any()  # type: ignore[union-attr]
        if self.kind == "object":
            return any(v.contains_any() for _, v in self.fields)
        return False

    # ------------------------------------------------------------ validation
    def validate(self, value: Any) -> list[str]:
        """Return a list of problems (empty when ``value`` conforms)."""
        validator = jsonschema.Draft202012Validator(self.json_schema())
        problems = []
        for error in sorted(validator.iter_errors(value), key=lambda e: list(e.path)):
            location = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in error.path)
            problems.append(f"{location.lstrip('.') or '(root)'}: {error.message}")
        return problems


ANY = Type("any")
STRING = Type("string")
INTEGER = Type("integer")
NUMBER = Type("number")
BOOLEAN = Type("boolean")


def obj(**fields: Type) -> Type:
    return Type("object", fields=tuple(fields.items()))


def list_of(item: Type) -> Type:
    return Type("list", item=item)


def from_annotation(ann: Any) -> Type:
    """The :class:`Type` of a Python annotation: str, int, float, bool, ``list[T]``, ``T | None`` and
    TypedDict classes map to their types; anything else is ``ANY``."""
    simple = {str: STRING, int: INTEGER, float: NUMBER, bool: BOOLEAN}
    if ann in simple:
        return simple[ann]
    origin, args = typing.get_origin(ann), typing.get_args(ann)
    if origin is list and len(args) == 1:
        return list_of(from_annotation(args[0]))
    if origin in (typing.Union, pytypes.UnionType) and len(args) == 2 and type(None) in args:
        return from_annotation(next(a for a in args if a is not type(None))).as_optional()
    if typing.is_typeddict(ann):
        return Type("object", fields=tuple((k, from_annotation(v))
                                           for k, v in typing.get_type_hints(ann).items()))
    return ANY


# ------------------------------------------------------------------- parsing
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def is_descriptor(spec: Any) -> bool:
    """A mapping is a descriptor when its keys are a subset of type/description/default and include
    ``type`` plus at least one other key.

    An object type whose fields are named only ``type``/``description``/``default`` is therefore not
    expressible directly; give it any other field name.
    """
    return (
        isinstance(spec, dict)
        and "type" in spec
        and len(spec) > 1
        and set(spec) <= _DESCRIPTOR_KEYS
        and isinstance(spec["type"], str | dict)
    )


def parse_type(spec: Any) -> Type:
    """Parse a YAML type spec into a :class:`Type`."""
    if isinstance(spec, Type):
        return spec
    if isinstance(spec, str):
        return _parse_string(spec.strip(), spec)
    if isinstance(spec, list):
        if len(spec) != 1:
            raise TypeSpecError("a list type is written as a sequence with exactly one element type")
        return Type("list", item=parse_type(spec[0]))
    if isinstance(spec, dict):
        if is_descriptor(spec):
            if "default" in spec:
                raise TypeSpecError("'default' is only allowed on pipeline inputs")
            inner = parse_type(spec["type"])
            description = spec.get("description")
            if description is not None and not isinstance(description, str):
                raise TypeSpecError("'description' must be a string")
            return Type(inner.kind, inner.item, inner.fields, inner.values, inner.optional, description)
        if not spec:
            raise TypeSpecError("an object type needs at least one field")
        fields = []
        for name, sub in spec.items():
            if not isinstance(name, str) or not _IDENT.match(name):
                raise TypeSpecError(f"field name {name!r} must be an identifier")
            try:
                fields.append((name, parse_type(sub)))
            except TypeSpecError as exc:
                raise TypeSpecError(f"field '{name}': {exc}") from None
        return Type("object", fields=tuple(fields))
    raise TypeSpecError(f"cannot interpret {spec!r} as a type")


def _parse_string(text: str, original: str) -> Type:
    if not text:
        raise TypeSpecError("empty type")
    if text.endswith("?"):
        inner = _parse_string(text[:-1].strip(), original)
        if inner.optional:
            raise TypeSpecError(f"'{original}' is marked optional twice")
        return inner.as_optional()
    if text in PRIMITIVES:
        return Type(text)
    if text.startswith("list[") and text.endswith("]"):
        inner = text[5:-1].strip()
        if inner.startswith("{"):
            try:
                mapping = yaml.safe_load(inner)
            except yaml.YAMLError as exc:
                raise TypeSpecError(f"'{original}': cannot read the object type: {exc}") from None
            return Type("list", item=parse_type(mapping))
        return Type("list", item=_parse_string(inner, original))
    if text.startswith("enum[") and text.endswith("]"):
        values = [v.strip().strip("'\"") for v in text[5:-1].split(",")]
        values = [v for v in values if v]
        if not values:
            raise TypeSpecError(f"'{original}': enum needs at least one value")
        if len(set(values)) != len(values):
            raise TypeSpecError(f"'{original}': enum values repeat")
        return Type("enum", values=tuple(values))
    if text.startswith("{"):
        try:
            return parse_type(yaml.safe_load(text))
        except yaml.YAMLError as exc:
            raise TypeSpecError(f"'{original}': cannot read the object type: {exc}") from None
    raise TypeSpecError(
        f"unknown type '{original}' (expected string, integer, number, boolean, any, list[T], "
        "enum[...], T?, or a mapping of fields)"
    )


def describe_for_prompt(t: Type, indent: int = 0) -> str:
    """A compact, human-readable rendering of a type used inside prompts."""
    pad = "  " * indent
    if t.kind == "object":
        lines = []
        for name, sub in t.fields:
            note = f"  # {sub.description}" if sub.description else ""
            if sub.kind == "object" or (sub.kind == "list" and sub.item.kind == "object"):  # type: ignore[union-attr]
                head = "list of objects" if sub.kind == "list" else "object"
                lines.append(f"{pad}{name}: {head}{'?' if sub.optional else ''}{note}")
                lines.append(describe_for_prompt(sub if sub.kind == "object" else sub.item, indent + 1))  # type: ignore[arg-type]
            else:
                lines.append(f"{pad}{name}: {sub}{note}")
        return "\n".join(lines)
    return pad + str(t)
