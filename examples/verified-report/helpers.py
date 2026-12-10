"""Deterministic checks for the verified-report pipeline.

Quotes are matched against the page text that the pipeline's own `web_fetch` step recorded, never
against anything a model reports. Matching is exact after normalising whitespace, curly quotes and
dash variants (web pages and models disagree on those characters, not on wording); case and every
other character must match.
"""

import re

_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", " ": " "})


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_CHARS)).strip()


def usable_pages(fetched: list, previous: dict | None, min_chars: int, want: int) -> dict:
    """Add this round's successfully fetched pages with enough readable text to those kept in
    earlier rounds (up to ``want``); record every page that was rejected and why."""
    pages = list(previous["pages"]) if previous else []
    dropped = list(previous["dropped"]) if previous else []
    seen = {p["url"] for p in pages} | {d["url"] for d in dropped}
    for item in fetched:
        page = item["page"]
        if item["url"] in seen or (page and page["url"] in seen):
            continue
        seen.add(item["url"])
        if page is None:
            dropped.append({"url": item["url"], "reason": "fetch failed"})
        elif page["status"] != 200:
            dropped.append({"url": item["url"], "reason": f"HTTP status {page['status']}"})
        elif len(page["text"]) < min_chars or page["text"].startswith("[non-text content"):
            dropped.append({"url": item["url"],
                            "reason": f"only {len(page['text'])} characters of text"})
        elif len(pages) < want:
            pages.append({"url": page["url"], "title": page["title"] or item["title"],
                          "text": page["text"]})
    return {"pages": pages, "dropped": dropped}


def _quote_problems(claims: list, text: str) -> list[str]:
    page = normalise(text)
    problems = []
    for i, c in enumerate(claims, 1):
        quote = normalise(c["quote"])
        if len(quote) < 20:
            problems.append(f"claim {i}: the quote is too short to support a claim: {c['quote']!r}")
        elif quote not in page:
            problems.append(f"claim {i}: this quote does not appear verbatim in the page text: "
                            f"{c['quote'][:200]!r}. Copy it character for character from the page.")
    return problems


def quotes_on_page(output: dict, text: str) -> list[str]:
    """Check for the extraction step: every quote must appear in the fetched page text."""
    return _quote_problems(output["claims"], text)


def verify_claims(pages: list, extracted: list) -> dict:
    """Build the verified source set. A source is kept only if its claims were extracted and every
    kept claim's quote is found verbatim (after normalisation) in that page's fetched text."""
    sources, dropped, checked, rejected = [], [], 0, 0
    for page, result in zip(pages, extracted, strict=True):
        if result is None:
            dropped.append({"url": page["url"], "reason": "quotes could not be verified"})
            continue
        good = []
        for claim in result["claims"]:
            checked += 1
            if _quote_problems([claim], page["text"]):
                rejected += 1
            else:
                good.append(claim)
        if good:
            sources.append({"n": len(sources) + 1, "url": page["url"], "title": page["title"],
                            "claims": good})
        else:
            dropped.append({"url": page["url"], "reason": "no relevant verified claims"})
    if len(sources) < 2:
        raise ValueError(f"only {len(sources)} source(s) could be verified; need at least 2")
    return {"sources": sources, "dropped": dropped, "quotes_checked": checked,
            "quotes_rejected": rejected}


_URL = r"https?://(?:[^()\s]|\([^()\s]*\))+"  # allows one level of (...) as in Wikipedia URLs
_LINK = re.compile(rf"\[([^\]]+)\]\(({_URL})\)")
_BARE_URL = re.compile(r"https?://[^\s)\]>]+")
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_BIB_ENTRY = re.compile(rf"^\s*(\d+)\.\s+\[([^\]]+)\]\(({_URL})\)", re.MULTILINE)


def citations_verified(output: str, sources: list) -> list[str]:
    """Check for the report: citations point only at verified sources, and the bibliography is a
    hyperlinked list whose numbers and URLs match the verified set."""
    by_n = {s["n"]: s["url"] for s in sources}
    verified_urls = set(by_n.values())
    problems = []
    head, sep, bib = output.partition("## Sources")
    if not sep:
        return ["the report must end with a '## Sources' section"]
    linked = [url for _, url in _LINK.findall(output)]
    bare = [u.rstrip(".,;") for u in _BARE_URL.findall(_LINK.sub("", output))]
    for url in linked + bare:
        if url not in verified_urls:
            problems.append(f"{url} is not one of the verified sources; cite only verified sources")
    cited = {int(n) for group in _CITE.findall(head) for n in group.split(",")}
    if not cited:
        problems.append("the report body cites no sources; cite claims with [n]")
    for n in sorted(cited - set(by_n)):
        problems.append(f"[{n}] does not refer to a verified source (valid numbers: {sorted(by_n)})")
    entries = {int(n): url for n, _, url in _BIB_ENTRY.findall(bib)}
    for n in sorted(cited & set(by_n)):
        if n not in entries:
            problems.append(f"source [{n}] is cited but missing from '## Sources' as "
                            f"'{n}. [Title]({by_n[n]})'")
        elif entries[n] != by_n[n]:
            problems.append(f"'## Sources' entry {n} links {entries[n]}, but verified source {n} "
                            f"is {by_n[n]}")
    for n in sorted(set(entries) - cited):
        problems.append(f"'## Sources' lists {n}, which the body never cites; remove it")
    for sentence in _sentences(head):
        if not _CITE.search(sentence):
            problems.append(f"this sentence has no [n] citation; cite it or remove it: {sentence!r}")
    return problems


_ABBREV = re.compile(r"(?:\b(?:[A-Z]\.)+|\be\.g\.|\bi\.e\.|\bvs\.|\bet al\.)$")


def _sentences(markdown: str) -> list[str]:
    """Sentences of the body paragraphs (headings, list markers and blank lines excluded)."""
    out = []
    for block in re.split(r"\n\s*\n", markdown):
        block = " ".join(block.split())
        if not block or block.startswith("#"):
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", re.sub(r"^[-*]\s+|^\d+\.\s+", "", block))
        merged: list[str] = []
        for part in parts:
            if merged and _ABBREV.search(merged[-1]):
                merged[-1] += " " + part
            else:
                merged.append(part)
        out += merged
    return out
