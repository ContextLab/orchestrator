"""Data and analysis tools: SQL over files, table summaries, JSON queries, exact maths, plots, statistics."""

from __future__ import annotations

import ast
import builtins
import datetime
import decimal
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, TypedDict

from .._lazy import lazy_import
from .core import MAX_OUTPUT_CHARS, ToolContext, ToolError, ToolSpec, run_process, tool_from_function
from .documents import MAX_CELL_CHARS, _cell, _suffix
from .files import _existing_file, _named_output, _read_utf8


class SqlQueryResult(TypedDict):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool


class ColumnSummary(TypedDict):
    name: str
    kind: str
    missing: int
    distinct: list[Any] | None
    min: float | None
    max: float | None
    median: float | None
    lowest: list[float] | None
    highest: list[float] | None


class DescribeTableResult(TypedDict):
    rows: int
    columns: list[ColumnSummary]


class JsonQueryResult(TypedDict):
    result: Any
    truncated: bool


class CalculateResult(TypedDict):
    result: str
    numeric: float | None


class PlotResult(TypedDict):
    output: str
    points: int
    dropped: int


class StatsResult(TypedDict):
    test: str
    statistic: float | None
    p_value: float | None
    df: float | None
    effect_size: float | None
    n: int
    details: Any


MAX_DISTINCT = 20  # describe_table lists every distinct value of a column with at most this many
MAX_DISTINCT_CHARS = 100  # a longer distinct text value is cut to this
EXTREMES = 5  # describe_table's lowest and highest values per number column
MAX_EXPRESSION_CHARS = 500
CALCULATE_TIMEOUT = 10.0  # seconds
PLOT_KINDS = ("scatter", "line", "bar", "hist", "box")
PLOT_SIZE_INCHES = (16, 10)  # at 100 dpi: exactly 1600 x 1000 pixels
PLOT_DPI = 100
_SQL_CHUNK = 500  # rows fetched at a time from a query result


def _table_names_hint(names: list[str]) -> str:
    return f" (tables: {', '.join(names)})" if names else ""


# ------------------------------------------------------------------------------ sql_query
def _json_value(value: Any) -> Any:
    if isinstance(value, decimal.Decimal):
        value = float(value)
    elif isinstance(value, bytes | bytearray):
        value = value.hex()
    elif isinstance(value, datetime.timedelta):
        value = str(value)
    return _cell(value)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sqlite_column(values: list[Any]) -> str:
    """The DuckDB type for a SQLite column's values (SQLite is dynamically typed)."""
    kinds = {type(v) for v in values if v is not None}
    if not kinds:
        return "VARCHAR"
    if kinds == {int}:
        return "BIGINT"
    if kinds <= {int, float}:
        return "DOUBLE"
    if kinds == {bytes}:
        return "BLOB"
    return "VARCHAR"


def _load_sqlite(con: Any, p: Path, name: str) -> list[str]:
    """Copy every table and view of a SQLite file into DuckDB tables (read-only on the file)."""
    try:
        lite = sqlite3.connect(f"{p.as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise ToolError(f"cannot open {name} ({exc}): check that it is a SQLite database") from None
    try:
        names = [r[0] for r in lite.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")]
        for table in names:
            cursor = lite.execute(f"SELECT * FROM {_quote(table)}")
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
            types = [_sqlite_column([r[i] for r in rows]) for i in range(len(columns))]
            if any(t == "VARCHAR" for t in types):
                rows = [
                    tuple(
                        v if t != "VARCHAR" or v is None or isinstance(v, str) else str(v)
                        for v, t in zip(r, types, strict=True)
                    )
                    for r in rows
                ]
            definition = ", ".join(f"{_quote(c)} {t}" for c, t in zip(columns, types, strict=True))
            con.execute(f"CREATE TABLE {_quote(table)} ({definition})")
            if rows:
                con.executemany(f"INSERT INTO {_quote(table)} VALUES ({', '.join('?' * len(columns))})", rows)
        return names
    except sqlite3.DatabaseError as exc:
        raise ToolError(f"{name} is not a SQLite database ({exc}): give a SQLite file as database") from None
    finally:
        lite.close()


def sql_query(
    sql: str, files: list[str] | None = None, database: str | None = None, *, context: ToolContext
) -> SqlQueryResult:
    """Run a DuckDB SQL query over tables from workspace files.

    Each ``.csv``, ``.tsv`` or ``.parquet`` file in ``files`` becomes a table named by its file name
    without the extension (``orders.csv`` is ``orders``; a name that is not a plain identifier must be
    written in double quotes). ``database`` is a SQLite file whose tables and views are all available
    (it is read into memory, and never changed). The query may not read or write any other file or
    reach the network, and nothing it creates is kept. Returns ``columns``, ``rows`` and ``row_count``
    (all rows of the result); the rows are capped at about 20 000 characters in total (cells at 500)
    and ``truncated`` says rows or text were left out (aggregate or add a LIMIT)."""
    duckdb = lazy_import("duckdb", "data", "running SQL queries")
    paths = []
    for name in files or []:
        suffix = _suffix(context.path(name), name)
        if suffix not in (".csv", ".tsv", ".parquet"):
            raise ToolError(
                f"unsupported file format '{suffix}' for {name}: sql_query reads .csv, .tsv "
                "and .parquet files (use read_table or convert the file)"
            )
        paths.append((_existing_file(context, name), name, suffix))
    lite = _existing_file(context, database) if database else None
    con = duckdb.connect(":memory:")
    try:
        names: list[str] = []
        try:
            for p, name, suffix in paths:
                if p.stem in names:
                    raise ToolError(
                        f"two files are named '{p.stem}': rename one so each table name is unique"
                    )
                reader = "read_parquet" if suffix == ".parquet" else "read_csv"
                try:
                    con.execute(f"CREATE TABLE {_quote(p.stem)} AS SELECT * FROM {reader}(?)", [str(p)])
                except duckdb.Error as exc:
                    raise ToolError(
                        f"cannot read {name} ({exc}): check that it is a valid {suffix} file"
                    ) from None
                names.append(p.stem)
            if lite is not None:
                loaded = _load_sqlite(con, lite, database or "")
                clash = sorted(set(loaded) & set(names))
                if clash:
                    raise ToolError(
                        f"database table '{clash[0]}' has the same name as a file: rename the file"
                    )
                names += loaded
            # the tables are in memory now: nothing the query runs may touch the file system or network
            con.execute("SET enable_external_access = false")
            con.execute("SET lock_configuration = true")
            cursor = con.execute(sql)
        except duckdb.Error as exc:
            raise ToolError(f"SQL query failed ({exc}): fix the query{_table_names_hint(names)}") from None
        columns = [d[0] for d in cursor.description or []]
        rows: list[list[Any]] = []
        total = 0
        size = len(json.dumps(columns))
        truncated = False
        while chunk := cursor.fetchmany(_SQL_CHUNK):
            total += len(chunk)
            for raw in chunk:
                if truncated:
                    break
                cells = [_json_value(v) for v in raw]
                clipped = [c[:MAX_CELL_CHARS] if isinstance(c, str) else c for c in cells]
                size += len(json.dumps(clipped, ensure_ascii=False))
                if size > MAX_OUTPUT_CHARS:
                    truncated = True
                    break
                truncated |= clipped != cells
                rows.append(clipped)
        return {"columns": columns, "rows": rows, "row_count": total, "truncated": truncated}
    finally:
        con.close()


# ------------------------------------------------------------------------------ tables as data frames
def _dataframe(context: ToolContext, path: str, extra: str) -> Any:
    """A pandas data frame of a workspace table file (NA, N/A and blank cells are missing)."""
    pd = lazy_import("pandas", extra, "analysing tables")
    suffix = _suffix(context.path(path), path)
    p = _existing_file(context, path)
    try:
        if suffix in (".csv", ".tsv"):
            return pd.read_csv(p, sep="\t" if suffix == ".tsv" else ",", encoding="utf-8-sig")
        if suffix == ".xlsx":
            lazy_import("openpyxl", "documents", "reading Excel files")
            return pd.read_excel(p)
        lazy_import("pyarrow", "documents", "reading Parquet files")
        return pd.read_parquet(p)
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(
            f"cannot read {path} ({exc}): check that it is a valid {suffix} file with a header row"
        ) from None


def _column(df: Any, name: str, path: str) -> Any:
    if name not in df.columns:
        raise ToolError(f"no column '{name}' in {path}: its columns are {', '.join(map(str, df.columns))}")
    return df[name]


def _py(value: Any) -> Any:
    """A numpy or pandas scalar as plain JSON data (NaN and infinity become null or text)."""
    if hasattr(value, "item"):
        value = value.item()
    return _cell(value)


def describe_table(path: str, *, context: ToolContext) -> DescribeTableResult:
    """Summarise every column of a ``.csv``, ``.tsv``, ``.xlsx`` or ``.parquet`` file, to find problems
    before analysing it: ``rows`` and, per column, ``kind`` (number, text, boolean or datetime),
    ``missing`` (empty cells), ``distinct`` (every value with its ``count`` when the column has at most
    20 different values, else null), and for number columns ``min``, ``max``, ``median`` and the 5
    ``lowest`` and ``highest`` values (these show typos such as a weight in kilograms among grams); for
    other columns those are null. Look for spelling variants among ``distinct`` values."""
    pd = lazy_import("pandas", "stats", "analysing tables")
    df = _dataframe(context, path, "stats")
    columns: list[ColumnSummary] = []
    for name in df.columns:
        s = df[name]
        kind = (
            "boolean"
            if pd.api.types.is_bool_dtype(s)
            else "number"
            if pd.api.types.is_numeric_dtype(s)
            else "datetime"
            if pd.api.types.is_datetime64_any_dtype(s)
            else "text"
        )
        present = s.dropna()
        distinct = None
        if present.nunique() <= MAX_DISTINCT:
            counts = present.value_counts().reset_index()
            counts.columns = ["value", "count"]
            counts = counts.sort_values(["count", "value"], ascending=[False, True], kind="stable")
            distinct = [
                {"value": (_py(v)[:MAX_DISTINCT_CHARS] if isinstance(v, str) else _py(v)), "count": int(c)}
                for v, c in zip(counts["value"], counts["count"], strict=True)
            ]
        numbers = kind == "number" and len(present) > 0
        columns.append(
            {
                "name": str(name),
                "kind": kind,
                "missing": int(s.isna().sum()),
                "distinct": distinct,
                "min": _py(present.min()) if numbers else None,
                "max": _py(present.max()) if numbers else None,
                "median": _py(present.median()) if numbers else None,
                "lowest": [_py(v) for v in present.nsmallest(EXTREMES)] if numbers else None,
                "highest": [_py(v) for v in present.nlargest(EXTREMES)] if numbers else None,
            }
        )
    return {"rows": int(len(df)), "columns": columns}


# ------------------------------------------------------------------------------ json_query
def json_query(
    expression: str, data: str | None = None, path: str | None = None, *, context: ToolContext
) -> JsonQueryResult:
    """Pull values out of JSON with a JMESPath expression (``people[?age > `30`].name``,
    ``max(items[].price)``). Give the JSON either as text in ``data`` or as a workspace file in ``path``
    (exactly one). Returns ``result`` (null when nothing matches). A list result is capped at about
    20 000 characters and ``truncated`` says items were left out; narrow the expression to see them."""
    if (data is None) == (path is None):
        raise ToolError("give exactly one of data and path: the JSON text or a workspace file holding it")
    jmespath = lazy_import("jmespath", "data", "querying JSON")
    text = data if data is not None else _read_utf8(_existing_file(context, path or ""), path or "")
    try:
        document = json.loads(text)
    except ValueError as exc:
        raise ToolError(
            f"{'data' if data is not None else path} is not valid JSON ({exc}): fix the JSON text"
        ) from None
    try:
        result = jmespath.search(expression, document)
    except jmespath.exceptions.JMESPathError as exc:
        raise ToolError(
            f"invalid expression '{expression}' ({exc}): see https://jmespath.org/specification.html"
        ) from None
    if len(json.dumps(result, ensure_ascii=False)) <= MAX_OUTPUT_CHARS:
        return {"result": result, "truncated": False}
    if not isinstance(result, list):
        raise ToolError(
            f"the result is too large to return ({len(json.dumps(result))} characters): "
            "narrow the expression to the values needed"
        )
    kept: list[Any] = []
    size = 2
    for item in result:
        size += len(json.dumps(item, ensure_ascii=False)) + 2
        if size > MAX_OUTPUT_CHARS:
            break
        kept.append(item)
    return {"result": kept, "truncated": True}


# ------------------------------------------------------------------------------ calculate
# The expression is parsed with ast and only the node types and names listed here are evaluated,
# with no Python builtins; the namespace holds exactly the allowed names and the plain symbols the
# expression uses. Nothing here takes or builds code from text.
_CALCULATE_NAMES = (
    "sin cos tan cot sec csc asin acos atan atan2 sinh cosh tanh asinh acosh atanh exp log ln sqrt cbrt "
    "root Abs sign floor ceiling factorial binomial gcd lcm Mod Min Max isprime prime primefactors "
    "factorint divisors totient fibonacci integrate diff limit solve simplify factor expand cancel "
    "apart together collect trigsimp expand_trig series summation product Sum Product Integral "
    "Derivative Limit N nsimplify Rational Integer Float Matrix Eq gamma zeta erf "
    "pi E I oo zoo nan EulerGamma GoldenRatio"
).split()
_CALCULATE_ALIASES = {"abs": "Abs", "min": "Min", "max": "Max"}
_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv)
_SYMBOL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*\Z")


def _calculate_namespace() -> dict[str, Any]:
    sympy = lazy_import("sympy", "data", "exact calculations")
    space = {name: getattr(sympy, name) for name in _CALCULATE_NAMES}
    space.update({alias: getattr(sympy, name) for alias, name in _CALCULATE_ALIASES.items()})
    return space


def _refuse(what: str) -> ToolError:
    return ToolError(f"calculate: {what} is not allowed: use plain mathematical functions and numbers")


def _check_expression(node: ast.AST, allowed: dict[str, Any], symbols: set[str]) -> None:
    """Raise unless ``node`` uses only numbers, allowed names, plain symbols, arithmetic, lists, tuples
    and calls of allowed functions (collects the symbol names into ``symbols``)."""
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float, bool):
            raise _refuse("a text or other non-number constant")
    elif isinstance(node, ast.Name):
        if node.id not in allowed:
            if not _SYMBOL_NAME.match(node.id):
                raise _refuse(f"the name '{node.id}'")
            symbols.add(node.id)
    elif isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ARITHMETIC):
            raise _refuse("this operator")
        _check_expression(node.left, allowed, symbols)
        _check_expression(node.right, allowed, symbols)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ast.USub | ast.UAdd):
            raise _refuse("this operator")
        _check_expression(node.operand, allowed, symbols)
    elif isinstance(node, ast.Tuple | ast.List):
        for item in node.elts:
            _check_expression(item, allowed, symbols)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in allowed:
            name = node.func.id if isinstance(node.func, ast.Name) else "this call"
            raise _refuse(f"'{name}'" if isinstance(node.func, ast.Name) else name)
        for arg in node.args:
            _check_expression(arg, allowed, symbols)
        for keyword in node.keywords:
            if keyword.arg is None or not _SYMBOL_NAME.match(keyword.arg):
                raise _refuse("this keyword")
            _check_expression(keyword.value, allowed, symbols)
    else:
        raise _refuse(f"{type(node).__name__} syntax")


class _ExactNumbers(ast.NodeTransformer):
    """Python numbers become SymPy Integer and Float, so that 1/3 is the exact fraction."""

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if type(node.value) is int:
            return ast.Call(ast.Name("Integer", ast.Load()), [node], [])
        if type(node.value) is float:
            return ast.Call(ast.Name("Float", ast.Load()), [ast.Constant(repr(node.value))], [])
        return node


def _evaluate(expression: str) -> CalculateResult:
    """Check and evaluate an expression in this process (calculate runs it in a child process)."""
    namespace = _calculate_namespace()
    if not expression.strip():
        raise ToolError(
            "calculate: the expression is empty: give an expression such as 'integrate(x**2, (x, 0, 3))'"
        )
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ToolError(
            f"calculate: the expression is {len(expression)} characters: use at most {MAX_EXPRESSION_CHARS}"
        )
    sympy = lazy_import("sympy", "data", "exact calculations")
    try:
        tree = ast.parse(expression.strip().replace("^", "**"), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ToolError(
            f"calculate failed ({type(exc).__name__}: {str(exc)[:200]}): check the syntax, "
            "e.g. integrate(x**2, (x, 0, 3))"
        ) from None
    symbols: set[str] = set()
    _check_expression(tree.body, namespace, symbols)
    namespace.update({name: sympy.Symbol(name) for name in symbols})
    try:
        code = compile(ast.fix_missing_locations(_ExactNumbers().visit(tree)), "<calculate>", "eval")
        # the tree holds only the checked nodes above, and no builtins are given
        value = eval(code, {"__builtins__": {}}, namespace)  # noqa: S307
        text = str(value)
        numeric = None
        if getattr(value, "is_number", False) and value.is_real:
            number = float(value.evalf())
            numeric = number if math.isfinite(number) else None
    except Exception as exc:
        raise ToolError(
            f"calculate failed ({type(exc).__name__}: {str(exc)[:200]}): check the syntax, "
            "e.g. integrate(x**2, (x, 0, 3))"
        ) from None
    return {"result": text, "numeric": numeric}


_CALCULATE_CHILD = """
import json, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
except (ImportError, ValueError, OSError):
    pass
from orchestrator.tools.core import ToolError
from orchestrator.tools.data import _evaluate
try:
    out = _evaluate(sys.stdin.read())
except ToolError as exc:
    out = {"error": str(exc)}
print(json.dumps(out))
"""


async def calculate(expression: str, *, context: ToolContext) -> CalculateResult:
    """Evaluate a maths expression exactly with SymPy: arithmetic (``2^10 + 3/7``), calculus
    (``integrate(x**2, (x, 0, 3))``, ``diff(sin(x), x)``, ``limit(sin(x)/x, x, 0)``), algebra
    (``solve(x**2 - 4, x)``, ``simplify(...)``), sums and number theory (``factorial(20)``,
    ``isprime(97)``). Returns ``result`` as text (exact: ``sqrt(2)``, ``1/3``) and ``numeric`` as a
    float when the result is a finite real number, else null. Only numbers, symbols written as plain
    names (``x``, ``y2``), arithmetic and calls of the functions above are allowed (no text, attributes,
    indexing, lambdas or other names); an expression is at most 500 characters and must finish
    within 10 seconds."""
    _calculate_namespace()  # a missing sympy is reported here, not in the child process
    # a separate process, so that a runaway expression (9**9**9**9) can be stopped
    result = await run_process(
        [sys.executable, "-I", "-c", _CALCULATE_CHILD], context.workspace, CALCULATE_TIMEOUT, stdin=expression
    )
    if result["timed_out"]:
        raise ToolError(
            f"calculate: took longer than {CALCULATE_TIMEOUT:.0f} seconds: use a smaller expression"
        )
    try:
        out = json.loads(result["stdout"])
    except ValueError:
        raise ToolError(
            f"calculate: the expression could not be evaluated ({result['stderr'].strip()[-300:]}): "
            "use a smaller expression"
        ) from None
    if "error" in out:
        raise ToolError(out["error"])
    return out


# ------------------------------------------------------------------------------ plot
def _numeric(pd: Any, series: Any) -> Any:
    return pd.to_numeric(series, errors="coerce")


def _needs(kind: str, **columns: str | None) -> None:
    for role, value in columns.items():
        if value is None:
            raise ToolError(f"a {kind} plot needs a {role} column: give {role}")


def plot(
    kind: str,
    x: str,
    y: str | None = None,
    group: str | None = None,
    title: str = "",
    output: str = "plot.png",
    path: str | None = None,
    rows: str | None = None,
    *,
    context: ToolContext,
) -> PlotResult:
    """Draw a chart of a table as a 1600 x 1000 pixel PNG in the workspace.

    The data is a table file in ``path`` or ``rows`` (JSON text: a list of objects, one per row); give
    exactly one. ``kind`` is scatter or line (``x`` and ``y`` number columns), bar (one bar per ``x``
    value: its count, or with ``y`` the mean of ``y``), hist (the distribution of the number column
    ``x``) or box (box plot of the number column ``x``). ``group`` splits the data into coloured series
    (scatter, line, bar, hist) or separate boxes (box). ``output`` is a ``.png`` file name. Returns
    ``output``, ``points`` (rows drawn) and ``dropped`` (rows left out because a needed value is
    missing or not a number); ``points + dropped`` is the number of rows."""
    if kind not in PLOT_KINDS:
        raise ToolError(f"unknown plot kind '{kind}': use one of {', '.join(PLOT_KINDS)}")
    if (path is None) == (rows is None):
        raise ToolError("give exactly one of path and rows: a table file or JSON rows")
    if Path(output).suffix.lower() != ".png":
        raise ToolError(f"output '{output}' must be a .png file name")
    target = _named_output(context, output)
    lazy_import("matplotlib", "plot", "drawing plots")
    pd = lazy_import("pandas", "plot", "drawing plots")
    if path is not None:
        df = _dataframe(context, path, "plot")
    else:
        try:
            df = pd.DataFrame(json.loads(rows or ""))
        except (ValueError, TypeError) as exc:
            raise ToolError(
                f'rows is not a JSON list of objects ({exc}): give e.g. \'[{{"a": 1, "b": 2}}]\''
            ) from None
    where = path or "rows"
    if kind in ("scatter", "line"):
        _needs(kind, y=y)
    names = [c for c in (x, y, group) if c is not None]
    for name in names:
        _column(df, name, where)
    total = len(df)
    numeric_roles = {"scatter": [x, y], "line": [x, y], "hist": [x], "box": [x], "bar": [y] if y else []}[
        kind
    ]
    data = df[names].copy()
    for name in numeric_roles:
        data[name] = _numeric(pd, data[name])
    data = data.dropna()
    points = len(data)
    if points == 0:
        raise ToolError(
            f"no numeric values to plot in {', '.join(map(str, numeric_roles)) or x} of {where}: "
            "choose number columns (see describe_table)"
        )
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=PLOT_SIZE_INCHES, dpi=PLOT_DPI)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    parts = [(str(k), g) for k, g in data.groupby(group, sort=True)] if group else [(None, data)]
    if kind in ("scatter", "line"):
        for label, g in parts:
            if kind == "scatter":
                ax.scatter(g[x], g[y], label=label, s=18, alpha=0.8)
            else:
                g = g.sort_values(x)
                ax.plot(g[x], g[y], label=label)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
    elif kind == "hist":
        edges = pd.cut(data[x], bins=20, retbins=True)[1]
        for label, g in parts:
            ax.hist(g[x], bins=edges, label=label, alpha=0.6 if group else 0.9)
        ax.set_xlabel(x)
        ax.set_ylabel("count")
    elif kind == "box":
        ax.boxplot([g[x] for _, g in parts])
        ax.set_xticklabels([label or x for label, _ in parts])
        ax.set_ylabel(x)
        ax.set_xlabel(group or "")
    else:
        value = data[y] if y else data[x].map(lambda _: 1)
        table = (
            data.assign(_value=value)
            .groupby([x, group] if group else [x], sort=True)["_value"]
            .agg("mean" if y else "sum")
        )
        if group:
            table = table.unstack(group)
        else:
            table = table.to_frame(y or "count")
        width = 0.8 / len(table.columns)
        for i, column in enumerate(table.columns):
            ax.bar(
                [j + i * width for j in range(len(table))], table[column].fillna(0), width, label=str(column)
            )
        ax.set_xticks([j + 0.4 - width / 2 for j in range(len(table))], [str(v) for v in table.index])
        ax.set_xlabel(x)
        ax.set_ylabel(f"mean {y}" if y else "count")
    if title:
        ax.set_title(title)
    if group and kind != "box":
        ax.legend(title=group)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(target, dpi=PLOT_DPI)
    except OSError as exc:
        raise ToolError(f"cannot write {output} ({exc}): choose a writable file name") from None
    return {"output": output, "points": points, "dropped": total - points}


# ------------------------------------------------------------------------------ stats
STATS_TESTS = ("describe", "ttest", "paired_ttest", "correlation", "regression", "anova", "chi_square")
_FORMULA_CALLS = {"C", "I", "log", "exp", "sqrt", "log1p"}


def _num(value: Any) -> float | None:
    """A float for JSON; null for missing or non-finite values."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _options(text: str | None) -> dict[str, Any]:
    if text is None:
        return {}
    try:
        options = json.loads(text)
    except ValueError as exc:
        raise ToolError(
            f'options is not valid JSON ({exc}): give e.g. \'{{"method": "spearman"}}\''
        ) from None
    if not isinstance(options, dict):
        raise ToolError('options must be a JSON object such as \'{"method": "spearman"}\'')
    return options


def _numbers(pd: Any, df: Any, names: list[str], path: str) -> Any:
    """The named columns, rows with a missing value in any of them removed; all must be numeric."""
    for name in names:
        if not pd.api.types.is_numeric_dtype(_column(df, name, path)):
            raise ToolError(f"column '{name}' is not numeric: choose a number column (see describe_table)")
    return df[names].dropna()


def _require(test: str, columns: list[str], count: int) -> None:
    if len(columns) != count:
        raise ToolError(
            f"{test} needs {count} column{'s' if count != 1 else ''} in columns, got {len(columns)}: "
            f"give {count}"
        )


def _two_groups(pd: Any, df: Any, test: str, columns: list[str], group: str | None, path: str) -> list[Any]:
    _require(test, columns, 1)
    if group is None:
        raise ToolError(f"{test} needs a group column: give group")
    data = _numbers(pd, df, columns, path)
    labels = df.loc[data.index, group].dropna()
    data = data.loc[labels.index]
    return [data[columns[0]][labels == level] for level in sorted(labels.unique(), key=str)]


def _describe(pd: Any, df: Any, columns: list[str], path: str) -> StatsResult:
    if not columns:
        raise ToolError("describe needs at least 1 column in columns: give the number columns")
    details = {}
    for name in columns:
        s = _numbers(pd, df, [name], path)[name]
        q1, med, q3 = (_num(s.quantile(q)) for q in (0.25, 0.5, 0.75))
        details[name] = {
            "n": int(len(s)),
            "missing": int(len(df) - len(s)),
            "mean": _num(s.mean()),
            "sd": _num(s.std(ddof=1)),
            "min": _num(s.min()),
            "q1": q1,
            "median": med,
            "q3": q3,
            "max": _num(s.max()),
        }
    return {
        "test": "describe",
        "statistic": None,
        "p_value": None,
        "df": None,
        "effect_size": None,
        "n": int(len(df)),
        "details": details,
    }


def _ttest(
    pd: Any, sp: Any, df: Any, columns: list[str], group: str | None, opts: dict[str, Any], path: str
) -> StatsResult:
    a, b = _groups_of_two(pd, df, "ttest", columns, group, path)
    equal_var = bool(opts.get("equal_var", False))
    res = sp.ttest_ind(a, b, equal_var=equal_var)
    na, nb = len(a), len(b)
    pooled = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return {
        "test": "ttest",
        "statistic": _num(res.statistic),
        "p_value": _num(res.pvalue),
        "df": _num(res.df),
        "effect_size": _num((a.mean() - b.mean()) / pooled),
        "n": na + nb,
        "details": {
            "variant": "student" if equal_var else "welch",
            "mean_1": _num(a.mean()),
            "mean_2": _num(b.mean()),
            "n_1": na,
            "n_2": nb,
            "effect_size_kind": "cohen_d",
        },
    }


def _groups_of_two(
    pd: Any, df: Any, test: str, columns: list[str], group: str | None, path: str
) -> list[Any]:
    groups = _two_groups(pd, df, test, columns, group, path)
    if len(groups) != 2:
        raise ToolError(
            f"{test} needs exactly two groups in '{group}', found {len(groups)}: "
            "filter the table to two groups first"
        )
    return groups


def _paired(pd: Any, sp: Any, df: Any, columns: list[str], path: str) -> StatsResult:
    _require("paired_ttest", columns, 2)
    data = _numbers(pd, df, columns, path)
    a, b = data[columns[0]], data[columns[1]]
    res = sp.ttest_rel(a, b)
    diff = a - b
    return {
        "test": "paired_ttest",
        "statistic": _num(res.statistic),
        "p_value": _num(res.pvalue),
        "df": float(len(data) - 1),
        "effect_size": _num(diff.mean() / diff.std(ddof=1)),
        "n": int(len(data)),
        "details": {"mean_difference": _num(diff.mean()), "effect_size_kind": "cohen_dz"},
    }


def _correlation(
    pd: Any, sp: Any, df: Any, columns: list[str], opts: dict[str, Any], path: str
) -> StatsResult:
    _require("correlation", columns, 2)
    method = opts.get("method", "pearson")
    if method not in ("pearson", "spearman"):
        raise ToolError(f"unknown correlation method '{method}': use pearson or spearman")
    data = _numbers(pd, df, columns, path)
    x, y = data[columns[0]], data[columns[1]]
    res = sp.pearsonr(x, y) if method == "pearson" else sp.spearmanr(x, y)
    return {
        "test": "correlation",
        "statistic": _num(res.statistic),
        "p_value": _num(res.pvalue),
        "df": float(len(data) - 2),
        "effect_size": _num(res.statistic),
        "n": int(len(data)),
        "details": {"method": method},
    }


def _formula_env() -> dict[str, Any]:
    """The environment the formula engine (patsy) evaluates in: log, exp, sqrt and log1p, and None in
    place of every name in ``dir(builtins)`` (``open``, ``__import__``, ``len``, ...) and of
    ``__builtins__``, which Python injects into the empty globals patsy uses. A formula using one of them
    fails (None cannot be called or indexed) instead of reaching the real builtin. This hides only those
    names: the formula check (:func:`_check_formula`) is the primary guard and does not rely on it."""
    import numpy as np

    return {name: None for name in (*dir(builtins), "__builtins__")} | {
        "log": np.log, "exp": np.exp, "sqrt": np.sqrt, "log1p": np.log1p,
    }


def _ols(formula: str, df: Any) -> Any:
    """Fit ``formula`` by least squares (patsy), with the environment of :func:`_formula_env`."""
    smf = lazy_import("statsmodels.formula.api", "stats", "regression")
    statsmodels = lazy_import("statsmodels", "stats", "regression")
    env: Any = _formula_env()
    if tuple(int(p) for p in statsmodels.__version__.split(".")[:2]) < (0, 15):  # patsy based
        env = lazy_import("patsy", "stats", "regression formulas").EvalEnvironment([env])
    return smf.ols(formula, data=df, eval_env=env).fit()


_FORMULA_TOKEN = re.compile(r"\s*(?:([A-Za-z_][A-Za-z0-9_]*)|(\d+(?:\.\d+)?)|(\*\*|[-+*/:|(),%]))")
_MAX_POWER = 10  # the largest power a formula may raise to
_FORMULA_PREFIX = {None, "+", "-", "*", "/", ":", "|", "(", ",", "%", "**"}


def _check_formula(formula: Any, columns: list[str]) -> str:
    """Accept only column names, numbers, operators, brackets and calls of the allowed functions."""
    if not isinstance(formula, str) or formula.count("~") != 1:
        raise ToolError(
            "regression needs options with a formula such as "
            '\'{"formula": "body_mass_g ~ flipper_length_mm"}\''
        )

    def refuse(why: str) -> ToolError:
        return ToolError(
            f"formula '{formula}' is not allowed ({why}): use column names that are plain identifiers "
            "(rename other columns first), numbers, + - * / : ** and the functions "
            f"{', '.join(sorted(_FORMULA_CALLS))}"
        )

    for side in formula.split("~"):
        tokens: list[tuple[str, str]] = []
        pos = 0
        text = side.rstrip()
        while pos < len(text):
            match = _FORMULA_TOKEN.match(text, pos)
            if match is None:
                raise refuse(f"cannot use '{text[pos:].strip()[:1]}'")
            kind = "name" if match.group(1) else "number" if match.group(2) else "op"
            tokens.append((kind, match.group(0).strip()))
            pos = match.end()
        if not tokens:
            raise refuse("a side of the formula is empty")
        # whether each open bracket holds a column; a power of numbers alone is a Python integer
        # power, which runs in-process holding the GIL and could not be timed out
        groups: list[bool] = [False]
        closed_has_column = False
        for i, (kind, value) in enumerate(tokens):
            before = tokens[i - 1] if i else (None, None)
            after = tokens[i + 1] if i + 1 < len(tokens) else (None, None)
            is_call = kind == "name" and after[1] == "("
            if kind == "name":
                if is_call and value not in _FORMULA_CALLS:
                    raise refuse(f"'{value}' is not an allowed function")
                if not is_call and value not in columns:
                    raise refuse(f"'{value}' is not a column")
                groups[-1] = groups[-1] or not is_call
            elif value == "(":
                if before[1] not in _FORMULA_PREFIX and before[0] != "name":
                    raise refuse("a bracket may not follow a value")
                groups.append(False)
            elif value == ")":
                if len(groups) == 1:
                    raise refuse("unbalanced brackets")
                closed_has_column = groups.pop()
                groups[-1] = groups[-1] or closed_has_column
            elif value == "," and len(groups) == 1:
                raise refuse("a comma outside brackets")
            elif value == "**":
                base_ok = (before[0] == "name" and before[1] in columns) or (
                    before[1] == ")" and closed_has_column)
                exponent = tokens[i + 2] if i + 2 < len(tokens) else (None, None)
                if not (base_ok and after[0] == "number" and float(after[1]) <= _MAX_POWER
                        and exponent[1] != "**"):
                    raise refuse(f"'**' needs a column or a bracket with a column before it and a "
                                 f"single number up to {_MAX_POWER} after it")
        if len(groups) != 1:
            raise refuse("unbalanced brackets")
    return formula


def _regression(df: Any, opts: dict[str, Any], path: str) -> StatsResult:
    formula = _check_formula(opts.get("formula"), [str(c) for c in df.columns])
    try:
        fit = _ols(formula, df)
    except Exception as exc:
        raise ToolError(
            f"formula '{formula}' failed on {path} ({type(exc).__name__}: {str(exc)[:200]}): "
            "check the column names and that the variables are numbers or C(category)"
        ) from None
    ci = fit.conf_int()
    coefficients = {
        name: {
            "coef": _num(fit.params[name]),
            "se": _num(fit.bse[name]),
            "t": _num(fit.tvalues[name]),
            "p": _num(fit.pvalues[name]),
            "ci_low": _num(ci.loc[name, 0]),
            "ci_high": _num(ci.loc[name, 1]),
        }
        for name in fit.params.index
    }
    return {
        "test": "regression",
        "statistic": _num(fit.fvalue),
        "p_value": _num(fit.f_pvalue),
        "df": _num(fit.df_resid),
        "effect_size": _num(fit.rsquared),
        "n": int(fit.nobs),
        "details": {
            "formula": formula,
            "df_model": _num(fit.df_model),
            "r_squared_adj": _num(fit.rsquared_adj),
            "coefficients": coefficients,
            "effect_size_kind": "r_squared",
        },
    }


def _anova(pd: Any, sp: Any, df: Any, columns: list[str], group: str | None, path: str) -> StatsResult:
    groups = _two_groups(pd, df, "anova", columns, group, path)
    if len(groups) < 2:
        raise ToolError(f"anova needs at least two groups in '{group}', found {len(groups)}")
    res = sp.f_oneway(*groups)
    values = pd.concat(groups)
    ssb = sum(len(g) * (g.mean() - values.mean()) ** 2 for g in groups)
    sst = ((values - values.mean()) ** 2).sum()
    return {
        "test": "anova",
        "statistic": _num(res.statistic),
        "p_value": _num(res.pvalue),
        "df": float(len(values) - len(groups)),
        "effect_size": _num(ssb / sst),
        "n": int(len(values)),
        "details": {"df_between": len(groups) - 1, "groups": len(groups), "effect_size_kind": "eta_squared"},
    }


def _chi_square(
    pd: Any, sp: Any, df: Any, columns: list[str], opts: dict[str, Any], path: str
) -> StatsResult:
    _require("chi_square", columns, 2)
    for name in columns:
        _column(df, name, path)
    data = df[columns].dropna()
    table = pd.crosstab(data[columns[0]], data[columns[1]])
    if table.shape[0] < 2 or table.shape[1] < 2:
        raise ToolError("chi_square needs at least two different values in each column")
    res = sp.chi2_contingency(table, correction=bool(opts.get("correction", True)))
    n = int(table.to_numpy().sum())
    return {
        "test": "chi_square",
        "statistic": _num(res.statistic),
        "p_value": _num(res.pvalue),
        "df": float(res.dof),
        "effect_size": _num(math.sqrt(res.statistic / (n * (min(table.shape) - 1)))),
        "n": n,
        "details": {
            "observed": {str(r): {str(c): int(table.loc[r, c]) for c in table.columns} for r in table.index},
            "min_expected": _num(res.expected_freq.min()),
            "effect_size_kind": "cramers_v",
        },
    }


def stats(
    test: str,
    path: str,
    columns: list[str],
    group: str | None = None,
    options: str | None = None,
    *,
    context: ToolContext,
) -> StatsResult:
    """Run a statistical test on a table file (``.csv``, ``.tsv``, ``.xlsx``, ``.parquet``); rows with a
    missing value in the columns used are left out. ``test`` is one of: ``describe`` (``columns``: number
    columns; per-column mean, sd and quartiles in ``details``), ``ttest`` (``columns``: one number
    column, ``group``: a column with exactly two groups; Welch's test, or Student's with options
    ``{"equal_var": true}``), ``paired_ttest`` (``columns``: two number columns), ``correlation``
    (``columns``: two number columns; options ``{"method": "spearman"}``, default pearson),
    ``regression`` (ordinary least squares; ``columns`` empty and options
    ``{"formula": "body_mass_g ~ flipper_length_mm + C(species)"}``; columns must be plain
    identifiers; functions C, I, log, exp, sqrt, log1p), ``anova`` (one-way: ``columns``: one number
    column, ``group``) and ``chi_square`` (``columns``: two category
    columns; Yates' continuity correction is applied by default on a 2x2 table, and options
    ``{"correction": false}`` turns it off). ``options`` is JSON text. Returns ``statistic``,
    ``p_value``, ``df``, ``effect_size``
    (Cohen's d, dz, r, R squared, eta squared or Cramer's V; ``details`` says which), ``n`` and
    ``details``."""
    if test not in STATS_TESTS:
        raise ToolError(f"unknown test '{test}': use one of {', '.join(STATS_TESTS)}")
    opts = _options(options)
    df = _dataframe(context, path, "stats")
    pd = lazy_import("pandas", "stats", "analysing tables")
    sp = lazy_import("scipy.stats", "stats", "statistical tests")
    try:
        if test == "describe":
            return _describe(pd, df, columns, path)
        if test == "ttest":
            return _ttest(pd, sp, df, columns, group, opts, path)
        if test == "paired_ttest":
            return _paired(pd, sp, df, columns, path)
        if test == "correlation":
            return _correlation(pd, sp, df, columns, opts, path)
        if test == "regression":
            return _regression(df, opts, path)
        if test == "anova":
            return _anova(pd, sp, df, columns, group, path)
        return _chi_square(pd, sp, df, columns, opts, path)
    except ToolError:
        raise
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        raise ToolError(
            f"{test} failed ({type(exc).__name__}: {str(exc)[:200]}): check that the columns "
            "suit this test and have enough rows"
        ) from None


TOOLS: list[ToolSpec] = [
    tool_from_function(f.__name__, f) for f in (sql_query, describe_table, json_query, calculate, plot, stats)
]
# sql_query runs SQL with file and network access switched off; calculate and regression formulas
# are parsed against an allowlist, so none of these tools run arbitrary code
CODE: set[str] = set()


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "sql_query": ("data",),
    "describe_table": ("documents", "stats"),
    "json_query": ("data",),
    "calculate": ("data",),
    "plot": ("documents", "plot"),
    "stats": ("documents", "stats"),
}
