"""Function steps and checks for the structured-extraction demo."""

import json
import re
import shutil
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent
INPUTS = HERE / "inputs"
FIELDS = ["title", "authors", "year", "primary_category"]


def stage(workspace: Path) -> list[str]:
    """Copy the raw abstract pages (not the ground truth) into the workspace; return their paths."""
    shutil.copytree(INPUTS / "papers", Path(workspace) / "papers", dirs_exist_ok=True)
    return sorted(f"papers/{p.name}" for p in (INPUTS / "papers").glob("*.txt"))


def _norm(text: str) -> str:
    """Case-, accent-, punctuation- and whitespace-insensitive form used for comparisons."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " ".join(re.sub(r"[^\w$\\]+", " ", text).split())


def grounded_in_page(output: dict, page: str) -> list[str]:
    """Check: every extracted title, author, year and category occurs in the page text itself."""
    source = _norm(page)
    problems = []
    if _norm(output["title"]) not in source:
        problems.append(f"the title {output['title']!r} does not occur in the page; copy it exactly")
    for author in output["authors"]:
        if _norm(author) not in source:
            problems.append(f"the author {author!r} does not occur in the page; copy names exactly")
    if str(output["year"]) not in page:
        problems.append(f"the year {output['year']} does not occur in the page")
    if f"({output['primary_category']})" not in page:
        problems.append(f"'({output['primary_category']})' does not occur in the page; give the "
                        "arXiv category code as written there, e.g. cs.LG")
    return problems


def _author_f1(got: list[str], want: list[str]) -> float:
    got_set, want_set = {_norm(a) for a in got}, {_norm(a) for a in want}
    hits = len(got_set & want_set)
    if hits == 0:
        return 0.0
    precision, recall = hits / len(got_set), hits / len(want_set)
    return 2 * precision * recall / (precision + recall)


def score(records: list[dict], workspace: Path) -> dict:
    """Compare each extracted record with the arXiv API metadata; write accuracy.md."""
    truth = json.loads((INPUTS / "ground_truth.json").read_text())
    rows = []
    for rec in records:
        paper_id = Path(rec["file"]).stem.replace("_", "/")
        want, got = truth[paper_id], rec["record"]
        rows.append({
            "id": paper_id,
            "title": _norm(got["title"]) == _norm(want["title"]),
            "authors_exact": [_norm(a) for a in got["authors"]] == [_norm(a) for a in want["authors"]],
            "authors_f1": round(_author_f1(got["authors"], want["authors"]), 3),
            "year": got["year"] == want["year"],
            "primary_category": got["primary_category"] == want["primary_category"],
            "true_primary_category": want["primary_category"],
            "extracted_primary_category": got["primary_category"],
        })
    n = len(rows)
    accuracy = {
        "title": sum(r["title"] for r in rows) / n,
        "authors_exact": sum(r["authors_exact"] for r in rows) / n,
        "authors_mean_f1": sum(r["authors_f1"] for r in rows) / n,
        "year": sum(r["year"] for r in rows) / n,
        "primary_category": sum(r["primary_category"] for r in rows) / n,
    }
    accuracy = {k: round(v, 3) for k, v in accuracy.items()}
    mark = {True: "yes", False: "**no**"}
    lines = ["| paper | title | authors (exact / F1) | year | primary category (true → extracted) |",
             "|-|-|-|-|-|"]
    for r in rows:
        lines.append(f"| {r['id']} | {mark[r['title']]} | {mark[r['authors_exact']]} / "
                     f"{r['authors_f1']:.2f} | {mark[r['year']]} | {mark[r['primary_category']]} "
                     f"({r['true_primary_category']} → {r['extracted_primary_category']}) |")
    lines += ["", f"Accuracy over {n} papers:", "",
              "| field | accuracy |", "|-|-|",
              *(f"| {k} | {v:.3f} |" for k, v in accuracy.items())]
    table = "\n".join(lines) + "\n"
    (Path(workspace) / "accuracy.md").write_text(table)
    (Path(workspace) / "records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    return {"papers": n, "accuracy": accuracy, "per_paper": rows}
