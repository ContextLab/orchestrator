"""The expression language: evaluation, references and what is refused."""

import pytest

from orchestrator.expr import ExprError, Expression, Reference

SCOPE = {
    "search": {"sources": [{"url": "a", "ok": True}, {"url": "b", "ok": False}], "n": 2},
    "inputs": {"topic": "bees", "limit": 3},
    "previous": None,
    "item": "x$y",
}


@pytest.mark.parametrize(
    "source, expected",
    [
        ("$search.n + 1", 3),
        ("$search.sources[1].url", "b"),
        ("$search.sources[-1].ok", False),
        ("[s.url for s in $search.sources if s.ok]", ["a"]),
        ("len($search.sources) >= $inputs.limit", False),
        ("$inputs.topic == 'bees' and not $previous", True),
        ("'$not_a_ref' if $search.n > 1 else 'no'", "$not_a_ref"),
        ("$previous.review.feedback", None),  # field access on null is null
        ("join([s.url for s in $search.sources], '+')", "a+b"),
        ("count([s.ok for s in $search.sources])", 1),
        ("unique([1, 1, 2])", [1, 2]),
        ("flatten([[1], [2, 3], None])", [1, 2, 3]),
        ("get($inputs, 'missing', 7)", 7),
        ("{'k': $search.n}", {"k": 2}),
        ("$search.sources[:1]", [{"url": "a", "ok": True}]),
        ("1 < $search.n < 3", True),
        ("$item", "x$y"),
    ],
)
def test_evaluate(source, expected):
    assert Expression(source).evaluate(SCOPE) == expected


def test_references_are_extracted_with_paths():
    e = Expression("len($search.sources) > 0 and $inputs.topic != '' and $x[$y.i].z")
    refs = {str(r) for r in e.references()}
    print(refs)
    assert refs == {"$search.sources", "$inputs.topic", "$x", "$y.i"}
    assert Expression("$a.b[0].c").bare_reference() == Reference("a", ("b", 0, "c"))
    assert Expression("$a.b + 1").bare_reference() is None


@pytest.mark.parametrize(
    "source, message",
    [
        ("__import__('os')", "not available"),
        ("$a.__class__.__mro__", None),  # parses (dict-key access), but fails at run time
        ("open('x')", "not available"),
        ("lambda: 1", "not allowed"),
        ("$a.b()", "not available"),
        ("x + 1", "unknown name 'x'"),
        ("true", "True/False/None"),
        ("[a for a in $b for c in a]", "one 'for'"),
        ("2 ** 10", "operator not allowed"),
        ("len(x=1)", "unknown name|keyword"),
        ("'unterminated", "unterminated"),
        ("$", "must be followed by a name"),
    ],
)
def test_refused(source, message):
    if message is None:
        with pytest.raises(ExprError):
            Expression(source).evaluate({"a": {"b": 1}})
        return
    with pytest.raises(ExprError, match=message):
        Expression(source)


def test_runtime_errors_are_expr_errors_with_context():
    with pytest.raises(ExprError, match="no field 'nope'"):
        Expression("$search.nope").evaluate(SCOPE)
    with pytest.raises(ExprError, match="out of range"):
        Expression("$search.sources[5]").evaluate(SCOPE)
    with pytest.raises(ExprError, match="not defined"):
        Expression("$missing").evaluate(SCOPE)
    with pytest.raises(ExprError, match="ZeroDivisionError"):
        Expression("$search.n / 0").evaluate(SCOPE)


def test_count_counts_substrings_in_text_and_items_in_lists():
    from orchestrator.expr import Expression

    scope = {"doc": "a url, another url", "xs": [1, 2, 1]}
    assert Expression("count($doc, 'url')").evaluate(scope) == 2
    assert Expression("count($xs, 1)").evaluate(scope) == 2
    assert Expression("count([True, False, True])").evaluate(scope) == 2
