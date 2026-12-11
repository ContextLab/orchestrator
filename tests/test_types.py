"""The type language: parsing, JSON Schema generation, validation and path lookup."""

import jsonschema
import pytest
import yaml

from orchestrator.types import Type, TypeSpecError, describe_for_prompt, parse_type


def t(text: str) -> Type:
    """Parse a type exactly as it would be written in a YAML file."""
    return parse_type(yaml.safe_load(text))


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("string", "string"),
        ("integer?", "integer?"),
        ("list[number]", "list[number]"),
        ("enum[low, medium, high]", "enum[low, medium, high]"),
        ("list[list[string]]", "list[list[string]]"),
        ('"list[{url: string, ok: boolean}]"', "list[{url: string, ok: boolean}]"),
        ("[{url: string}]", "list[{url: string}]"),
        ("{a: integer, b: [string]}", "{a: integer, b: list[string]}"),
    ],
)
def test_parse_and_display(spec, expected):
    assert str(t(spec)) == expected


def test_block_yaml_list_of_objects():
    parsed = t("""
    - title: string
      score: number
    """)
    assert parsed.kind == "list"
    assert parsed.item.field_type("score").kind == "number"


def test_descriptor_carries_description_into_schema():
    parsed = t("{verdict: {type: 'enum[yes, no]', description: whether the claim holds}}")
    schema = parsed.json_schema()
    assert schema["properties"]["verdict"]["description"] == "whether the claim holds"
    assert schema["properties"]["verdict"]["enum"] == ["yes", "no"]


@pytest.mark.parametrize(
    "spec, message",
    [
        ("strin", "unknown type"),
        ("enum[]", "at least one value"),
        ("enum[a, a]", "repeat"),
        ("string??", "optional twice"),
        ("{}", "at least one field"),
        ("[string, integer]", "exactly one element"),
        ("{1abc: string}", "identifier"),
    ],
)
def test_parse_errors(spec, message):
    with pytest.raises(TypeSpecError, match=message):
        t(spec)


def test_default_only_allowed_on_inputs():
    with pytest.raises(TypeSpecError, match="only allowed on pipeline inputs"):
        parse_type({"type": "integer", "default": 3})


def test_strict_schema_shape_is_accepted_by_jsonschema_and_is_closed():
    parsed = t("{name: string, tags: [string], score: 'number?', level: 'enum[a, b]?'}")
    schema = parsed.json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["name", "tags", "score", "level"]
    assert schema["properties"]["score"]["type"] == ["number", "null"]
    assert {"type": "null"} in schema["properties"]["level"]["anyOf"]


def test_validate_reports_each_problem_with_its_location():
    parsed = t("{items: [{url: string, ok: boolean}], count: integer}")
    good = {"items": [{"url": "u", "ok": True}], "count": 1}
    assert parsed.validate(good) == []
    bad = {"items": [{"url": 3, "ok": True}, {"url": "x"}], "count": "1", "extra": 0}
    problems = parsed.validate(bad)
    print("\n".join(problems))
    joined = "\n".join(problems)
    assert "items[0].url" in joined
    assert "'ok' is a required property" in joined
    assert "count" in joined
    assert "extra" in joined  # additional properties are rejected


def test_integer_rejects_float_and_boolean_is_not_integer():
    assert t("integer").validate(2.5)
    assert t("integer").validate(True)  # JSON booleans are not integers
    assert t("number").validate(2) == []


def test_lookup_follows_fields_and_indexes():
    parsed = t("{sources: [{url: string, meta: {year: integer}}]}")
    assert str(parsed.lookup(["sources", 0, "meta", "year"])) == "integer"
    with pytest.raises(KeyError, match="no field 'urls'"):
        parsed.lookup(["sources", 0, "urls"])
    with pytest.raises(KeyError, match="cannot index"):
        parsed.lookup(["sources", 0, "url", 1])
    assert parse_type("any").lookup(["anything", 3]).kind == "any"


def test_describe_for_prompt_shows_nested_structure_and_descriptions():
    parsed = t("{report: {type: string, description: markdown text}, refs: [{url: string}]}")
    text = describe_for_prompt(parsed)
    print(text)
    assert "report: string  # markdown text" in text
    assert "refs: list of objects" in text
    assert "  url: string" in text


def test_contains_any():
    assert t("{a: [any]}").contains_any()
    assert not t("{a: [string]}").contains_any()


def test_from_annotation_maps_nested_typed_dict_and_falls_back_to_any():
    from typing import TypedDict

    from orchestrator.types import ANY, BOOLEAN, INTEGER, NUMBER, STRING, from_annotation, list_of, obj

    class Inner(TypedDict):
        names: list[str]
        score: float

    class Outer(TypedDict):
        n: int
        ok: bool
        inner: Inner
        note: str | None

    assert from_annotation(Outer) == obj(n=INTEGER, ok=BOOLEAN,
                                         inner=obj(names=list_of(STRING), score=NUMBER),
                                         note=STRING.as_optional())
    assert from_annotation(dict) == ANY
    assert from_annotation(None) == ANY
