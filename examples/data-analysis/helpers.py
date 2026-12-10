"""Function steps and checks for the data-analysis demo."""

import csv
import json
import re
import shutil
from pathlib import Path
from statistics import correlation, mean

HERE = Path(__file__).parent
INPUTS = HERE / "inputs"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def stage(workspace: Path) -> dict:
    """Copy the CSV into the workspace; return the questions and a preview of the data."""
    shutil.copy(INPUTS / "penguins.csv", Path(workspace) / "penguins.csv")
    lines = (INPUTS / "penguins.csv").read_text().splitlines()
    return {"csv": "penguins.csv", "questions": (INPUTS / "questions.md").read_text(),
            "preview": "\n".join(lines[:6]), "rows": len(lines) - 1}


# ------------------------------------------------------------ independent recomputation
def _rows() -> list[dict]:
    with (INPUTS / "penguins.csv").open() as f:
        return [{k: (None if v == "NA" else v) for k, v in row.items()} for row in csv.DictReader(f)]


def _r(rows: list[dict], x: str, y: str) -> float:
    pairs = [(float(r[x]), float(r[y])) for r in rows if r[x] is not None and r[y] is not None]
    return correlation([p[0] for p in pairs], [p[1] for p in pairs])


def expected_results() -> dict:
    """The answers to questions.md, computed with the standard library only."""
    rows = _rows()
    species = sorted({r["species"] for r in rows})
    by = {s: [r for r in rows if r["species"] == s] for s in species}

    def mass(rs):
        return mean(float(r["body_mass_g"]) for r in rs if r["body_mass_g"] is not None)

    return {
        "n_rows": len(rows),
        "n_complete": sum(all(v is not None for v in r.values()) for r in rows),
        "body_mass_mean_by_species": {s: mass(by[s]) for s in species},
        "flipper_mass_r_all": _r(rows, "flipper_length_mm", "body_mass_g"),
        "flipper_mass_r_by_species": {s: _r(by[s], "flipper_length_mm", "body_mass_g") for s in species},
        "male_minus_female_mass_by_species": {
            s: mass([r for r in by[s] if r["sex"] == "male"])
            - mass([r for r in by[s] if r["sex"] == "female"])
            for s in species},
        "bill_r_all": _r(rows, "bill_length_mm", "bill_depth_mm"),
        "bill_r_by_species": {s: _r(by[s], "bill_length_mm", "bill_depth_mm") for s in species},
    }


def _compare(got, want, key: str, problems: list[str]) -> None:
    if isinstance(want, dict):
        if not isinstance(got, dict) or set(got) != set(want):
            problems.append(f"{key}: expected an object with keys {sorted(want)}, got {got!r}")
            return
        for k in want:
            _compare(got[k], want[k], f"{key}.{k}", problems)
        return
    tolerance = 0.005 if abs(want) < 1.5 else 0.5   # correlations vs. counts and grams
    if not isinstance(got, int | float) or abs(got - want) > tolerance:
        problems.append(f"{key} = {got!r} is wrong: an independent computation does not agree")


def results_are_correct(output: dict, workspace: Path) -> list[str]:
    """Check: results.json answers every question correctly and figure.png is a real PNG."""
    ws = Path(workspace)
    problems: list[str] = []
    try:
        got = json.loads((ws / "results.json").read_text())
    except (OSError, ValueError) as exc:
        return [f"results.json is missing or not valid JSON: {exc}"]
    want = expected_results()
    extra = sorted(set(got) - set(want))
    if extra:
        problems.append(f"results.json has keys the questions do not ask for: {extra}")
    for key, value in want.items():
        if key not in got:
            problems.append(f"results.json lacks the key {key!r}")
        else:
            _compare(got[key], value, key, problems)
    figure = ws / "figure.png"
    if not figure.is_file() or figure.read_bytes()[:8] != PNG_MAGIC or figure.stat().st_size < 5000:
        problems.append("figure.png is missing or is not a real PNG image")
    return problems


# -------------------------------------------------------------- numbers in the report
NUMBER = re.compile(r"(?<![\w.])[-−]?\d+(?:,\d{3})*(?:\.\d+)?%?")


def _numbers(value) -> list[float]:
    if isinstance(value, dict):
        return [x for v in value.values() for x in _numbers(v)]
    if isinstance(value, list):
        return [x for v in value for x in _numbers(v)]
    if isinstance(value, bool) or not isinstance(value, int | float):
        return []
    return [float(value)]


def _matches(token: str, values: list[float]) -> bool:
    percent = token.endswith("%")
    text = token.rstrip("%").replace(",", "").replace("−", "-").lstrip("-")
    number = float(text)
    decimals = len(text.split(".")[1]) if "." in text else 0
    for v in values:
        for candidate in ((abs(v) * 100,) if percent else (abs(v),)):
            if round(candidate, decimals) == number or (decimals == 0 and abs(candidate - number) <= 0.5):
                return True
    return False


def numbers_match_results(output: str, workspace: Path) -> list[str]:
    """Check: every number in the report appears in results.json, up to rounding and sign."""
    values = _numbers(json.loads((Path(workspace) / "results.json").read_text()))
    text = re.sub(r"\]\([^)]*\)", "]", output)                    # link and image targets
    text = re.sub(r"(?m)^\s*(?:#+\s*)?\d+[.)]\s", "", text)          # list and heading ordinals
    bad = [tok for tok in NUMBER.findall(text) if not _matches(tok, values)]
    if bad:
        return [f"these numbers do not appear in results.json (to the precision shown): "
                f"{', '.join(dict.fromkeys(bad))}. Cite only values from results.json, rounded, "
                "and write other quantities in words."]
    return []
