"""Data tools: real DuckDB, SQLite, jmespath, sympy, matplotlib, scipy and statsmodels runs."""

import asyncio
import json
import math
import sqlite3
from pathlib import Path

import pytest

from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError
from orchestrator.tools.core import MAX_OUTPUT_CHARS

PENGUINS = Path(__file__).parent.parent / "fixtures" / "penguins_messy.csv"


def need(module: str, extra: str) -> None:
    pytest.importorskip(module, reason=f"{module} is not installed: pip install 'orchestrator[{extra}]'")


def call(ctx: ToolContext, name: str, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "ws").mkdir()
    return ToolContext(tmp_path / "ws")


@pytest.fixture
def penguins(ctx):
    if not PENGUINS.is_file():
        pytest.skip(f"{PENGUINS} is missing")
    (ctx.workspace / "penguins.csv").write_text(PENGUINS.read_text())
    return "penguins.csv"


def dataframe(path: Path):
    need("pandas", "stats")
    import pandas as pd

    return pd.read_csv(path)


def test_registered_tools():
    for name in ("sql_query", "describe_table", "json_query", "calculate", "plot", "stats"):
        assert name in BUILTIN_TOOLS
    assert "sql_query" not in CODE_TOOLS and "calculate" not in CODE_TOOLS


# ------------------------------------------------------------------------------ sql_query
def two_csvs(ctx):
    (ctx.workspace / "orders.csv").write_text("id,customer_id,amount\n1,1,10.5\n2,1,4.5\n3,2,7\n4,3,1\n")
    (ctx.workspace / "customers.csv").write_text("id,name\n1,Ann\n2,Bo\n3,Cy\n")


def test_sql_query_joins_two_csvs(ctx):
    need("duckdb", "data")
    two_csvs(ctx)
    result = call(
        ctx,
        "sql_query",
        files=["orders.csv", "customers.csv"],
        database=None,
        sql=(
            "SELECT c.name, SUM(o.amount) AS total FROM orders o JOIN customers c ON o.customer_id = c.id "
            "GROUP BY c.name ORDER BY c.name"
        ),
    )
    print(result)
    assert result == {
        "columns": ["name", "total"],
        "rows": [["Ann", 15.0], ["Bo", 7.0], ["Cy", 1.0]],
        "row_count": 3,
        "truncated": False,
    }


def test_sql_query_parquet_view(ctx):
    duckdb = pytest.importorskip("duckdb", reason="duckdb is not installed: pip install 'orchestrator[data]'")
    con = duckdb.connect()
    con.execute(
        f"COPY (SELECT range AS n FROM range(5)) TO '{ctx.workspace / 'nums.parquet'}' (FORMAT parquet)"
    )
    con.close()
    result = call(ctx, "sql_query", sql="SELECT SUM(n) AS s FROM nums", files=["nums.parquet"], database=None)
    assert result["rows"] == [[10]]


def test_sql_query_sqlite_database_joined_with_csv(ctx):
    need("duckdb", "data")
    db = sqlite3.connect(ctx.workspace / "shop.db")
    db.execute("CREATE TABLE items (id INTEGER, price REAL, label TEXT, note TEXT)")
    db.executemany(
        "INSERT INTO items VALUES (?, ?, ?, ?)",
        [(1, 2.5, "pen", None), (2, 4.0, "ink", "blue"), (3, 1.25, "pad", None)],
    )
    db.commit()
    db.close()
    (ctx.workspace / "sales.csv").write_text("item_id,qty\n1,4\n2,1\n2,2\n")
    result = call(
        ctx,
        "sql_query",
        files=["sales.csv"],
        database="shop.db",
        sql=(
            "SELECT i.label, SUM(s.qty) * i.price AS revenue FROM sales s JOIN items i ON s.item_id = i.id "
            "GROUP BY i.label, i.price ORDER BY i.label"
        ),
    )
    assert result["rows"] == [["ink", 12.0], ["pen", 10.0]]
    only = call(
        ctx,
        "sql_query",
        sql="SELECT label, note FROM items WHERE note IS NULL ORDER BY id",
        files=None,
        database="shop.db",
    )
    assert only["rows"] == [["pen", None], ["pad", None]]


def test_sql_query_reading_outside_the_workspace_is_refused(ctx, tmp_path):
    need("duckdb", "data")
    two_csvs(ctx)
    secret = tmp_path / "secret.csv"
    secret.write_text("password\nhunter2\n")
    for sql in (
        f"SELECT * FROM read_csv('{secret}')",
        f"SELECT * FROM read_text('{secret}')",
        "SELECT * FROM glob('/etc/*')",
        f"ATTACH '{tmp_path / 'other.db'}' AS other",
        "INSTALL httpfs",
        "SET enable_external_access = true",
    ):
        with pytest.raises(ToolError, match="SQL query failed"):
            call(ctx, "sql_query", sql=sql, files=["orders.csv"], database=None)
    assert not (tmp_path / "other.db").exists()


def test_sql_query_writing_files_is_refused(ctx, tmp_path):
    need("duckdb", "data")
    two_csvs(ctx)
    target = tmp_path / "leak.csv"
    for sql in (f"COPY orders TO '{target}'", f"EXPORT DATABASE '{tmp_path / 'export'}'"):
        with pytest.raises(ToolError, match="SQL query failed"):
            call(ctx, "sql_query", sql=sql, files=["orders.csv"], database=None)
    assert not target.exists() and not (tmp_path / "export").exists()


def test_sql_query_file_outside_the_workspace_is_refused(ctx, tmp_path):
    need("duckdb", "data")
    (tmp_path / "outside.csv").write_text("a\n1\n")
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "sql_query", sql="SELECT * FROM outside", files=["../outside.csv"], database=None)


def test_sql_query_errors_say_how_to_fix(ctx):
    need("duckdb", "data")
    two_csvs(ctx)
    with pytest.raises(ToolError, match="(?s)SQL query failed.*tables: orders") as exc:
        call(ctx, "sql_query", sql="SELECT nope FROM orders", files=["orders.csv"], database=None)
    print(exc.value)
    with pytest.raises(ToolError, match="no such file"):
        call(ctx, "sql_query", sql="SELECT 1", files=["missing.csv"], database=None)
    with pytest.raises(ToolError, match="unsupported"):
        (ctx.workspace / "x.txt").write_text("a")
        call(ctx, "sql_query", sql="SELECT 1", files=["x.txt"], database=None)
    (ctx.workspace / "bad.db").write_text("not a database at all, just text" * 10)
    with pytest.raises(ToolError, match="not a SQLite database"):
        call(ctx, "sql_query", sql="SELECT 1", files=None, database="bad.db")


def test_sql_query_file_stem_that_is_not_an_identifier_is_quoted(ctx):
    need("duckdb", "data")
    (ctx.workspace / "my data-2.csv").write_text("a\n1\n2\n")
    result = call(
        ctx, "sql_query", sql='SELECT SUM(a) FROM "my data-2"', files=["my data-2.csv"], database=None
    )
    assert result["rows"] == [[3]]


def test_sql_query_output_is_capped(ctx):
    need("duckdb", "data")
    result = call(
        ctx,
        "sql_query",
        files=None,
        database=None,
        sql="SELECT range AS n, repeat('x', 100) AS pad FROM range(100000)",
    )
    assert result["row_count"] == 100000 and result["truncated"] is True
    assert 0 < len(result["rows"]) < 100000
    assert len(json.dumps(result)) <= MAX_OUTPUT_CHARS + 1000
    assert result["rows"][0] == [0, "x" * 100]


# ------------------------------------------------------------------------------ describe_table
def test_describe_table_shows_the_planted_anomalies(ctx, penguins):
    need("pandas", "stats")
    result = call(ctx, "describe_table", path=penguins)
    print(json.dumps(result, indent=1)[:3000])
    assert result["rows"] == 344
    by_name = {c["name"]: c for c in result["columns"]}
    mass = by_name["body_mass_g"]
    assert mass["kind"] == "number" and 3.25 in mass["lowest"] and mass["min"] == 3.25
    assert mass["missing"] == 2 and mass["distinct"] is None
    species = {d["value"]: d["count"] for d in by_name["species"]["distinct"]}
    assert species["adelie"] == 3 and species["Adelie"] == 149
    assert by_name["species"]["kind"] == "text" and by_name["species"]["lowest"] is None
    assert by_name["year"]["distinct"] == [
        {"value": 2009, "count": 120},
        {"value": 2008, "count": 114},
        {"value": 2007, "count": 110},
    ]
    df = dataframe(PENGUINS)
    assert mass["median"] == df["body_mass_g"].median()
    assert mass["max"] == df["body_mass_g"].max()


def test_describe_table_errors(ctx):
    need("pandas", "stats")
    with pytest.raises(ToolError, match="no such file"):
        call(ctx, "describe_table", path="nope.csv")
    (ctx.workspace / "a.txt").write_text("x")
    with pytest.raises(ToolError, match="unsupported table format"):
        call(ctx, "describe_table", path="a.txt")


# ------------------------------------------------------------------------------ json_query
DOC = {"people": [{"name": "Ann", "age": 31}, {"name": "Bo", "age": 25}, {"name": "Cy", "age": 40}]}


def test_json_query_on_data_and_path(ctx):
    need("jmespath", "data")
    expr = "people[?age > `30`].name"
    assert call(ctx, "json_query", expression=expr, data=json.dumps(DOC), path=None) == {
        "result": ["Ann", "Cy"],
        "truncated": False,
    }
    (ctx.workspace / "d.json").write_text(json.dumps(DOC))
    assert call(ctx, "json_query", expression="max(people[].age)", data=None, path="d.json")["result"] == 40
    assert call(ctx, "json_query", expression="missing", data="{}", path=None)["result"] is None


def test_json_query_errors(ctx):
    need("jmespath", "data")
    with pytest.raises(ToolError, match="invalid expression"):
        call(ctx, "json_query", expression="people[", data=json.dumps(DOC), path=None)
    with pytest.raises(ToolError, match="not valid JSON"):
        call(ctx, "json_query", expression="a", data="{nope", path=None)
    with pytest.raises(ToolError, match="exactly one"):
        call(ctx, "json_query", expression="a", data="{}", path="d.json")
    with pytest.raises(ToolError, match="exactly one"):
        call(ctx, "json_query", expression="a", data=None, path=None)


def test_json_query_result_is_capped(ctx):
    need("jmespath", "data")
    big = {"rows": [{"i": i, "pad": "y" * 50} for i in range(5000)]}
    result = call(ctx, "json_query", expression="rows", data=json.dumps(big), path=None)
    assert result["truncated"] is True and 0 < len(result["result"]) < 5000
    assert len(json.dumps(result["result"])) <= MAX_OUTPUT_CHARS
    with pytest.raises(ToolError, match="too large"):
        call(ctx, "json_query", expression="@", data=json.dumps({"s": "z" * 50_000}), path=None)


# ------------------------------------------------------------------------------ calculate
def test_calculate_integrates_exactly(ctx):
    need("sympy", "data")
    assert call(ctx, "calculate", expression="integrate(x**2, (x, 0, 3))") == {"result": "9", "numeric": 9.0}


def test_calculate_symbolic_and_numeric(ctx):
    need("sympy", "data")
    assert call(ctx, "calculate", expression="diff(x**3, x)") == {"result": "3*x**2", "numeric": None}
    result = call(ctx, "calculate", expression="sqrt(2) * 2 + 2^3")
    assert result["result"] == "2*sqrt(2) + 8" or result["result"] == "8 + 2*sqrt(2)"
    assert result["numeric"] == pytest.approx(8 + 2 * math.sqrt(2))
    assert call(ctx, "calculate", expression="solve(x**2 - 4, x)")["result"] == "[-2, 2]"
    assert call(ctx, "calculate", expression="factorial(5)")["numeric"] == 120.0


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "().__class__.__mro__",
        "open('/etc/passwd').read()",
        "open(chr(47) + 'etc' + chr(47) + 'passwd')",
        "getattr(x, chr(95) + chr(95) + 'class' + chr(95) + chr(95))",
        "eval('1+1')",
        "exec('import os')",
        "sympify('1+1')",
        "S('1+1')",
        "lambdify(x, x)",
        "x._assumptions",
        "compile(1, 2, 3)",
        "breakpoint()",
        "[c for c in ().__class__.__bases__]",
        "1 + " + "1 + " * 400 + "1",
    ],
)
def test_calculate_refuses_dangerous_input(ctx, expression):
    need("sympy", "data")
    with pytest.raises(ToolError, match="calculate"):
        call(ctx, "calculate", expression=expression)


def test_calculate_stops_a_runaway_expression(ctx, monkeypatch):
    need("sympy", "data")
    from orchestrator.tools import data

    monkeypatch.setattr(data, "CALCULATE_TIMEOUT", 3.0)
    with pytest.raises(ToolError, match="took longer than 3 seconds"):
        call(ctx, "calculate", expression="9**9**9**9")
    assert call(ctx, "calculate", expression="2**100")["result"] == str(2**100)


def _string_from_sympy_pieces(target: str) -> str:
    """An expression that builds ``target`` using only indexing into sstr/srepr output (no quotes)."""
    sympy = pytest.importorskip("sympy")
    sources = {
        "sstr(x_1)": sympy.sstr(sympy.Symbol("x_1")),
        "srepr(x+1)": sympy.srepr(sympy.Symbol("x") + 1),
        "srepr(1.0)": sympy.srepr(sympy.Float(1.0)),
    }
    parts = []
    for char in target:
        for call_text, text in sources.items():
            if char in text:
                parts.append(f"{call_text}[{text.index(char)}]")
                break
        else:
            raise AssertionError(f"cannot build {char!r}")
    return "+".join(parts)


def test_calculate_cannot_build_code_from_sympy_string_helpers(ctx):
    need("sympy", "data")
    payload = _string_from_sympy_pieces("__import__('os').getpid()")
    expression = f"S({payload})"
    assert len(expression) <= 500
    with pytest.raises(ToolError, match="calculate"):
        call(ctx, "calculate", expression=expression)


@pytest.mark.parametrize(
    "expression",
    [
        "S(1)",
        "sstr(x)",
        "srepr(x)",
        "Symbol(x)",
        "Dummy()",
        "Function(f)",
        "sympify(1)",
        "x_1 + 1",
        "x.func",
        "x[0]",
        "(lambda: 1)()",
        "[i for i in range(3)]",
        "sin(x)(1)",
        "*x",
        "x if x else 1",
        "x == 1",
        "{x: 1}",
        "f(x)",
    ],
)
def test_calculate_adversarial_inputs_are_refused(ctx, expression):
    need("sympy", "data")
    with pytest.raises(ToolError, match="calculate"):
        call(ctx, "calculate", expression=expression)


@pytest.mark.parametrize("expression", ["type(x)", "print(1)", "id(1)", "input()", "globals()", "dir()"])
def test_calculate_refuses_python_builtins(ctx, expression):
    need("sympy", "data")
    with pytest.raises(ToolError, match="not allowed"):
        call(ctx, "calculate", expression=expression)


def test_calculate_errors_say_how_to_fix(ctx):
    need("sympy", "data")
    with pytest.raises(ToolError, match="calculate failed.*check the syntax"):
        call(ctx, "calculate", expression="2 +* 3")
    with pytest.raises(ToolError, match="empty"):
        call(ctx, "calculate", expression="  ")


# ------------------------------------------------------------------------------ plot
def png_size(path: Path) -> tuple[int, int]:
    pil = pytest.importorskip("PIL.Image", reason="pillow is not installed: pip install pillow")
    with pil.open(path) as image:
        return image.size


@pytest.mark.parametrize(
    "kind, args",
    [
        ("scatter", {"x": "bill_length_mm", "y": "body_mass_g", "group": "species"}),
        ("line", {"x": "bill_length_mm", "y": "body_mass_g", "group": None}),
        ("bar", {"x": "species", "y": "body_mass_g", "group": "sex"}),
        ("bar", {"x": "island", "y": None, "group": None}),
        ("hist", {"x": "flipper_length_mm", "y": None, "group": None}),
        ("box", {"x": "body_mass_g", "y": None, "group": "species"}),
    ],
)
def test_plot_kinds_make_a_1600_by_1000_png(ctx, penguins, kind, args):
    need("matplotlib", "plot")
    need("pandas", "plot")
    result = call(
        ctx,
        "plot",
        path=penguins,
        rows=None,
        kind=kind,
        title=f"{kind} test",
        output=f"out/{kind}.png",
        **args,
    )
    print(result)
    out = ctx.workspace / result["output"]
    assert out.is_file() and out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png_size(out) == (1600, 1000)
    df = dataframe(PENGUINS)
    assert result["points"] + result["dropped"] == len(df)
    assert result["points"] > 0


def test_plot_counts_dropped_rows_exactly(ctx, penguins):
    need("matplotlib", "plot")
    df = dataframe(PENGUINS)
    result = call(
        ctx,
        "plot",
        path=penguins,
        rows=None,
        kind="scatter",
        x="bill_length_mm",
        y="body_mass_g",
        group=None,
        title="t",
        output="s.png",
    )
    expected = int(df[["bill_length_mm", "body_mass_g"]].notna().all(axis=1).sum())
    assert result == {"output": "s.png", "points": expected, "dropped": len(df) - expected}
    hist = call(
        ctx,
        "plot",
        path=penguins,
        rows=None,
        kind="hist",
        x="body_mass_g",
        y=None,
        group=None,
        title="t",
        output="h.png",
    )
    assert hist["points"] == int(df["body_mass_g"].notna().sum())


def test_plot_from_rows(ctx):
    need("matplotlib", "plot")
    rows = json.dumps([{"a": 1, "b": 2}, {"a": 2, "b": 4}, {"a": 3, "b": None}])
    result = call(
        ctx, "plot", path=None, rows=rows, kind="line", x="a", y="b", group=None, title="", output="r.png"
    )
    assert (result["points"], result["dropped"]) == (2, 1)
    assert png_size(ctx.workspace / "r.png") == (1600, 1000)


def test_plot_errors(ctx, penguins, tmp_path):
    need("matplotlib", "plot")
    base = dict(path=penguins, rows=None, group=None, title="", output="e.png")
    with pytest.raises(ToolError, match="unknown plot kind"):
        call(ctx, "plot", kind="pie", x="species", y=None, **base)
    with pytest.raises(ToolError, match="needs a y column"):
        call(ctx, "plot", kind="scatter", x="species", y=None, **base)
    with pytest.raises(ToolError, match="no column 'nope'.*species"):
        call(ctx, "plot", kind="hist", x="nope", y=None, **base)
    with pytest.raises(ToolError, match="outside the workspace"):
        call(ctx, "plot", kind="hist", x="body_mass_g", y=None, **{**base, "output": "../e.png"})
    with pytest.raises(ToolError, match=r"\.png"):
        call(ctx, "plot", kind="hist", x="body_mass_g", y=None, **{**base, "output": "e.jpg"})
    with pytest.raises(ToolError, match="exactly one"):
        call(ctx, "plot", kind="hist", x="body_mass_g", y=None, **{**base, "path": None})
    with pytest.raises(ToolError, match="no numeric values"):
        call(ctx, "plot", kind="hist", x="species", y=None, **base)
    assert not (tmp_path / "e.png").exists()


# ------------------------------------------------------------------------------ stats
@pytest.fixture
def stats_data(ctx):
    need("scipy", "stats")
    need("statsmodels", "stats")
    need("pandas", "stats")
    df = dataframe(PENGUINS)
    df = df.dropna()
    df.to_csv(ctx.workspace / "clean.csv", index=False)
    two = df[df["species"].isin(["Adelie", "Gentoo"])]
    two.to_csv(ctx.workspace / "two.csv", index=False)
    return df


def stat(ctx, test, path, columns, group=None, options=None):
    return call(
        ctx,
        "stats",
        test=test,
        path=path,
        columns=columns,
        group=group,
        options=None if options is None else json.dumps(options),
    )


def test_stats_describe(ctx, stats_data):
    result = stat(ctx, "describe", "clean.csv", ["body_mass_g", "flipper_length_mm"])
    col = stats_data["body_mass_g"]
    d = result["details"]["body_mass_g"]
    assert result["test"] == "describe" and result["n"] == len(stats_data)
    assert d["mean"] == pytest.approx(col.mean()) and d["sd"] == pytest.approx(col.std(ddof=1))
    assert d["median"] == col.median() and d["min"] == col.min() and d["max"] == col.max()
    assert d["q1"] == pytest.approx(col.quantile(0.25)) and d["q3"] == pytest.approx(col.quantile(0.75))
    assert d["n"] == len(col) and d["missing"] == 0
    assert result["statistic"] is None and result["p_value"] is None


def test_stats_ttest_welch_and_student(ctx, stats_data):
    from scipy import stats as sp

    two = stats_data[stats_data["species"].isin(["Adelie", "Gentoo"])]
    a = two[two["species"] == "Adelie"]["body_mass_g"]
    g = two[two["species"] == "Gentoo"]["body_mass_g"]
    welch = sp.ttest_ind(a, g, equal_var=False)
    result = stat(ctx, "ttest", "two.csv", ["body_mass_g"], group="species")
    assert result["statistic"] == pytest.approx(welch.statistic)
    assert result["p_value"] == pytest.approx(welch.pvalue)
    assert result["df"] == pytest.approx(welch.df)
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(g) - 1) * g.var(ddof=1)) / (len(a) + len(g) - 2))
    assert result["effect_size"] == pytest.approx((a.mean() - g.mean()) / pooled)
    assert result["n"] == len(a) + len(g)
    student = sp.ttest_ind(a, g, equal_var=True)
    result = stat(ctx, "ttest", "two.csv", ["body_mass_g"], group="species", options={"equal_var": True})
    assert result["statistic"] == pytest.approx(student.statistic) and result["df"] == len(a) + len(g) - 2


def test_stats_paired_ttest(ctx, stats_data):
    from scipy import stats as sp

    a, b = stats_data["bill_length_mm"], stats_data["bill_depth_mm"]
    ref = sp.ttest_rel(a, b)
    result = stat(ctx, "paired_ttest", "clean.csv", ["bill_length_mm", "bill_depth_mm"])
    diff = a - b
    assert result["statistic"] == pytest.approx(ref.statistic) and result["p_value"] == pytest.approx(
        ref.pvalue
    )
    assert result["df"] == len(a) - 1 and result["n"] == len(a)
    assert result["effect_size"] == pytest.approx(diff.mean() / diff.std(ddof=1))


def test_stats_correlation_pearson_and_spearman(ctx, stats_data):
    from scipy import stats as sp

    x, y = stats_data["flipper_length_mm"], stats_data["body_mass_g"]
    p = sp.pearsonr(x, y)
    result = stat(ctx, "correlation", "clean.csv", ["flipper_length_mm", "body_mass_g"])
    assert result["statistic"] == pytest.approx(p.statistic) and result["p_value"] == pytest.approx(p.pvalue)
    assert result["effect_size"] == pytest.approx(p.statistic) and result["df"] == len(x) - 2
    s = sp.spearmanr(x, y)
    result = stat(
        ctx, "correlation", "clean.csv", ["flipper_length_mm", "body_mass_g"], options={"method": "spearman"}
    )
    assert result["statistic"] == pytest.approx(s.statistic) and result["p_value"] == pytest.approx(s.pvalue)
    assert result["details"]["method"] == "spearman"


def test_stats_regression_matches_statsmodels_normal_equations(ctx, stats_data):
    import numpy as np
    from scipy import stats as sp

    x = stats_data["flipper_length_mm"].to_numpy(float)
    y = stats_data["body_mass_g"].to_numpy(float)
    result = stat(ctx, "regression", "clean.csv", [], options={"formula": "body_mass_g ~ flipper_length_mm"})
    slope, intercept, r, p, se = sp.linregress(x, y)
    coefs = result["details"]["coefficients"]
    assert coefs["flipper_length_mm"]["coef"] == pytest.approx(slope)
    assert coefs["Intercept"]["coef"] == pytest.approx(intercept)
    assert coefs["flipper_length_mm"]["se"] == pytest.approx(se)
    assert coefs["flipper_length_mm"]["p"] == pytest.approx(p)
    assert result["effect_size"] == pytest.approx(r**2)
    n = len(x)
    f = r**2 / (1 - r**2) * (n - 2)
    assert result["statistic"] == pytest.approx(f) and result["df"] == n - 2 and result["n"] == n
    assert result["p_value"] == pytest.approx(sp.f.sf(f, 1, n - 2))
    assert result["details"]["df_model"] == 1
    assert np.isfinite(result["details"]["r_squared_adj"])


def test_stats_regression_refuses_code_in_formulas(ctx, stats_data):
    for formula in (
        "body_mass_g ~ I(__import__('os').getcwd())",
        "body_mass_g ~ I(open('/etc/hosts'))",
        "body_mass_g ~ I(flipper_length_mm.sum())",
        "body_mass_g ~ I(eval('1'))",
    ):
        with pytest.raises(ToolError, match="formula"):
            stat(ctx, "regression", "clean.csv", [], options={"formula": formula})
    ok = stat(
        ctx,
        "regression",
        "clean.csv",
        [],
        options={"formula": "body_mass_g ~ C(species) + log(flipper_length_mm)"},
    )
    assert ok["details"]["df_model"] == 4


def test_stats_formula_cannot_write_a_file_outside_the_workspace(ctx, stats_data, tmp_path):
    marker = tmp_path / "pwned_marker.txt"
    formula = (
        "body_mass_g ~ flipper_length_mm + I((getattr)((builtins.open)("
        f"'{marker}','w'),'write')('hi'))"
    )
    with pytest.raises(ToolError, match="formula"):
        stat(ctx, "regression", "clean.csv", [], options={"formula": formula})
    assert not marker.exists()


@pytest.mark.parametrize(
    "formula",
    [
        "body_mass_g ~ I((getattr)(flipper_length_mm, 1))",
        "body_mass_g ~ I((len)(flipper_length_mm))",
        "body_mass_g ~ I(flipper_length_mm)(1)",
        "body_mass_g ~ flipper_length_mm.sum()",
        "body_mass_g ~ I(flipper_length_mm.values)",
        "body_mass_g ~ I(lambda: 1)",
        "body_mass_g ~ I([a for a in flipper_length_mm])",
        "body_mass_g ~ I(flipper_length_mm[0])",
        "body_mass_g ~ Q('flipper_length_mm')",
        "body_mass_g ~ I('a')",
        "body_mass_g ~ I(sys)",
        "body_mass_g ~ I(builtins)",
        "body_mass_g ~ I(__builtins__)",
        "body_mass_g ~ I(flipper_length_mm) ~ x",
        "body_mass_g ~ log",
    ],
)
def test_stats_formula_adversarial_inputs_are_refused(ctx, stats_data, formula):
    with pytest.raises(ToolError, match="formula"):
        stat(ctx, "regression", "clean.csv", [], options={"formula": formula})


@pytest.mark.parametrize(
    "formula",
    [
        "body_mass_g ~ I(9**9**9**9)",
        "body_mass_g ~ I(flipper_length_mm ** 99999999)",
        "body_mass_g ~ I(flipper_length_mm ** 2 ** 9)",
        "body_mass_g ~ I((9) ** 9)",
    ],
)
def test_stats_formula_refuses_powers_that_could_freeze_the_process(ctx, stats_data, formula):
    """A power is evaluated in-process, where a huge integer power holds the GIL and nothing can time it
    out: only a single small number may follow ``**``, and nothing but a column or bracket before it."""
    import time

    start = time.monotonic()
    with pytest.raises(ToolError, match=r"not allowed \('\*\*' needs"):
        stat(ctx, "regression", "clean.csv", [], options={"formula": formula})
    assert time.monotonic() - start < 5
    ok = stat(ctx, "regression", "clean.csv", [],
              options={"formula": "body_mass_g ~ (flipper_length_mm + bill_length_mm) ** 2"})
    assert ok["test"] == "regression"


def test_stats_formula_functions_come_from_a_minimal_environment(ctx, stats_data):
    """Second guard: calling the engine directly (skipping the formula check), module globals and
    Python builtins are not reachable from a formula."""
    from orchestrator.tools import data

    patsy = pytest.importorskip("patsy", reason="patsy is not installed (it comes with statsmodels)")
    marker = ctx.workspace.parent / "opened.txt"
    assert "sys" in vars(data)
    for formula in (
        "body_mass_g ~ I(sys.maxsize * flipper_length_mm)",
        "body_mass_g ~ I(__import__('os').getpid() + flipper_length_mm)",
        "body_mass_g ~ I(__builtins__['__import__']('os').getpid() + flipper_length_mm)",
        "body_mass_g ~ I(__builtins__)",
        "body_mass_g ~ I(len.__globals__)",
        "body_mass_g ~ I(abs(flipper_length_mm))",
        "body_mass_g ~ I(len(flipper_length_mm))",
        "body_mass_g ~ I(getattr(flipper_length_mm, 'sum')())",
        f"body_mass_g ~ I(open('{marker}', 'w').write('x') + flipper_length_mm)",
        f"body_mass_g ~ I(eval('open(\"{marker}\", \"w\")') + flipper_length_mm)",
    ):
        with pytest.raises((patsy.PatsyError, ValueError, TypeError)):  # the name is None or undefined
            data._ols(formula, stats_data)
        # and the check refuses them before the engine runs
        with pytest.raises(ToolError, match="formula"):
            stat(ctx, "regression", "clean.csv", [], options={"formula": formula})
    assert not marker.exists()
    assert data._ols("body_mass_g ~ log(flipper_length_mm)", stats_data).nobs == len(stats_data)
    result = stat(
        ctx, "regression", "clean.csv", [], options={"formula": "body_mass_g ~ sqrt(flipper_length_mm)"}
    )
    assert result["n"] == len(stats_data)


def test_stats_anova(ctx, stats_data):
    from scipy import stats as sp

    groups = [g["body_mass_g"] for _, g in stats_data.groupby("species")]
    ref = sp.f_oneway(*groups)
    result = stat(ctx, "anova", "clean.csv", ["body_mass_g"], group="species")
    n = len(stats_data)
    assert result["statistic"] == pytest.approx(ref.statistic) and result["p_value"] == pytest.approx(
        ref.pvalue
    )
    assert result["df"] == n - 4 and result["details"]["df_between"] == 3 and result["n"] == n
    grand = stats_data["body_mass_g"].mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    sst = ((stats_data["body_mass_g"] - grand) ** 2).sum()
    assert result["effect_size"] == pytest.approx(ssb / sst)


def test_stats_chi_square_yates_correction_on_2x2_and_option_to_turn_it_off(ctx):
    (ctx.workspace / "t.csv").write_text("a,b\n" + "x,u\n" * 12 + "x,v\n" * 5 + "y,u\n" * 4 + "y,v\n" * 11)
    on = stat(ctx, "chi_square", "t.csv", ["a", "b"])
    off = stat(ctx, "chi_square", "t.csv", ["a", "b"], options={"correction": False})
    print(on["statistic"], off["statistic"])
    assert on["statistic"] < off["statistic"]
    doc = BUILTIN_TOOLS["stats"].description
    assert "Yates" in doc and "correction" in doc


def test_stats_chi_square(ctx, stats_data):
    import pandas as pd
    from scipy import stats as sp

    table = pd.crosstab(stats_data["species"], stats_data["island"])
    ref = sp.chi2_contingency(table)
    result = stat(ctx, "chi_square", "clean.csv", ["species", "island"])
    assert result["statistic"] == pytest.approx(ref.statistic) and result["p_value"] == pytest.approx(
        ref.pvalue
    )
    assert result["df"] == ref.dof and result["n"] == len(stats_data)
    k = min(table.shape) - 1
    assert result["effect_size"] == pytest.approx(math.sqrt(ref.statistic / (len(stats_data) * k)))
    assert result["details"]["observed"]["Adelie"]["Dream"] == int(table.loc["Adelie", "Dream"])


def test_stats_errors_say_how_to_fix(ctx, stats_data):
    with pytest.raises(ToolError, match="unknown test 'bogus'.*describe"):
        stat(ctx, "bogus", "clean.csv", ["body_mass_g"])
    with pytest.raises(ToolError, match="exactly two groups.*found 4"):
        stat(ctx, "ttest", "clean.csv", ["body_mass_g"], group="species")
    with pytest.raises(ToolError, match="no column 'nope'.*species"):
        stat(ctx, "correlation", "clean.csv", ["nope", "body_mass_g"])
    with pytest.raises(ToolError, match="needs 2 columns"):
        stat(ctx, "correlation", "clean.csv", ["body_mass_g"])
    with pytest.raises(ToolError, match="needs a group"):
        stat(ctx, "anova", "clean.csv", ["body_mass_g"])
    with pytest.raises(ToolError, match="formula"):
        stat(ctx, "regression", "clean.csv", [])
    with pytest.raises(ToolError, match="not valid JSON"):
        call(
            ctx, "stats", test="describe", path="clean.csv", columns=["body_mass_g"], group=None, options="{x"
        )
    with pytest.raises(ToolError, match="numeric"):
        stat(ctx, "correlation", "clean.csv", ["species", "body_mass_g"])
    with pytest.raises(ToolError, match="no such file"):
        stat(ctx, "describe", "gone.csv", ["a"])
