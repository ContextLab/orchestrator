"""Deterministic steps and checks for the review-panel pipeline."""

import re

_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", " ": " "})


def normalise(text: str) -> str:
    """Collapse whitespace and unify curly quotes and dashes; everything else must match exactly."""
    return re.sub(r"\s+", " ", text.translate(_CHARS)).strip()


def quotes_in_document(output: dict, document: str) -> list[str]:
    """Check: every critique quotes the document verbatim (after normalisation)."""
    doc = normalise(document)
    problems = []
    for i, c in enumerate(output["critiques"], 1):
        quote = normalise(c["quote"])
        if len(quote) < 15:
            problems.append(f"critique {i}: quote a full phrase or sentence (15+ characters), "
                            f"not {c['quote']!r}")
        elif quote not in doc:
            problems.append(f"critique {i}: the quote {c['quote'][:160]!r} does not appear verbatim "
                            "in the document. Copy it exactly; do not paraphrase or use '...'.")
    return problems


def number_critiques(reviews: list, lenses: list) -> list:
    """Flatten the reviewers' critiques and give each a stable id (C1, C2, ...)."""
    out = []
    for lens, review in zip(lenses, reviews, strict=True):
        for c in review["critiques"]:
            out.append({"id": f"C{len(out) + 1}", "lens": lens.split(":")[0], **c})
    return out


def editor_covers(output: dict, critiques: list) -> list[str]:
    """Check: the editor cites only real critique ids and every major critique is accounted for."""
    ids = {c["id"] for c in critiques}
    used = [i for item in output["priorities"] for i in item["critique_ids"]]
    problems = [f"priority cites unknown critique id {i}" for i in sorted(set(used) - ids)]
    problems += [f"priority {n} cites no critiques" for n, item in enumerate(output["priorities"], 1)
                 if not item["critique_ids"]]
    missing = [c["id"] for c in critiques if c["severity"] == "major" and c["id"] not in used]
    if missing:
        problems.append("these major critiques are not reflected in any priority: "
                        + ", ".join(missing))
    return problems


def render_report(editor: dict, critiques: list) -> str:
    """The editor's prioritised report as markdown, with the reviewers' exact quotes as evidence."""
    by_id = {c["id"]: c for c in critiques}
    lines = ["# Editorial report", "", editor["summary"], "", "## Priorities", ""]
    for n, item in enumerate(editor["priorities"], 1):
        lines += [f"### {n}. {item['title']}", "", item["why"], "", f"**Fix:** {item['fix']}", ""]
        for cid in item["critique_ids"]:
            c = by_id[cid]
            lines.append(f"- {cid} ({c['lens']}, {c['severity']}): \"{c['quote']}\"")
        lines.append("")
    return "\n".join(lines)


_SEEDED = re.compile(r"^## (S\d+): (.+)$", re.MULTILINE)


def parse_seeded(text: str) -> list:
    """Read the `## S<n>: <title>` sections of SEEDED_ISSUES.md."""
    heads = list(_SEEDED.finditer(text))
    if not heads:
        raise ValueError("no '## S<n>: <title>' headings found in the seeded-issues text")
    issues = []
    for k, m in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(text)
        issues.append({"id": m.group(1), "title": m.group(2).strip(),
                       "description": text[m.end():end].strip()})
    return issues


def matches_valid(output: dict, seeded: list, critiques: list) -> list[str]:
    """Check: one verdict per seeded issue, and every cited critique id exists."""
    want = [s["id"] for s in seeded]
    got = [m["seeded_id"] for m in output["matches"]]
    problems = []
    if sorted(got) != sorted(want):
        problems.append(f"give exactly one entry per seeded issue {want}; got {got}")
    ids = {c["id"] for c in critiques}
    for m in output["matches"]:
        bad = sorted(set(m["critique_ids"]) - ids)
        if bad:
            problems.append(f"{m['seeded_id']}: unknown critique ids {bad}")
        if m["caught"] != bool(m["critique_ids"]):
            problems.append(f"{m['seeded_id']}: 'caught' must be true exactly when critique_ids "
                            "is non-empty")
    return problems


def recall(matches: list, seeded: list) -> dict:
    caught = [m["seeded_id"] for m in matches if m["caught"]]
    missed = [s["id"] + ": " + s["title"] for s in seeded if s["id"] not in caught]
    return {"caught": len(caught), "total": len(seeded),
            "recall": round(len(caught) / len(seeded), 3), "missed": missed}
