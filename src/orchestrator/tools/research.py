"""Research tools: search arXiv and Semantic Scholar, read a paper, check a citation, and find and
download Hugging Face datasets.

Every web call is bounded by the context's ``fetch_timeout``, a fixed 30 s; failures raise ToolError,
and a service that rate limits says so (``HTTP 429``) and what to do. No tool here runs code from
what it reads."""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import importlib.metadata
import json
import os
import re
import shutil
import time
import unicodedata
import urllib.parse
import uuid
from typing import Any, TypedDict

from .._lazy import lazy_import
from .core import MAX_OUTPUT_CHARS, ToolContext, ToolError, tool_from_function
from .documents import read_pdf, read_table
from .web import _network, download_file

CODE: set[str] = set()  # nothing here runs code; the one secret read from the environment
# (SEMANTIC_SCHOLAR_API_KEY) goes only to Semantic Scholar's fixed host, without redirects

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_DELAY_S = 3.0  # arXiv asks for one request every three seconds, one at a time
CROSSREF_API = "https://api.crossref.org/works"
SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1"
SEMANTIC_SCHOLAR_KEY = "SEMANTIC_SCHOLAR_API_KEY"
SUMMARY_CHARS = 500  # arxiv_search cuts each abstract here so about 20 papers fit the output cap
PAPER_PDF_MB = 50
FOUND_SCORE = 0.8  # check_citation: a best candidate scoring at least this is "found"
_TITLE_WEIGHT, _AUTHOR_WEIGHT, _YEAR_WEIGHT = 0.6, 0.25, 0.15
DATASET_MB = 500
CROSSREF_DELAY_S = 1.1  # Crossref's public pool allows one request per second
SCHOLAR_DELAY_S = 1.1  # so does Semantic Scholar's keyless API
SCHOLAR_TRIES = 4  # Semantic Scholar's keyless pool is shared and answers 429 often: retry, backing off
SCHOLAR_BACKOFF_S = 2.0  # waits of 2, 4 and 8 s between the tries (a Retry-After header replaces them)
SCHOLAR_MAX_WAIT_S = 10.0  # a longer Retry-After is not waited for: the 429 is reported instead
_gates: dict[str, float] = {}  # per service: when its next request may start (time.monotonic)


def _fit(items: list[Any]) -> tuple[list[Any], bool]:
    """The leading ``items`` whose JSON fits the output cap, and whether any were left out."""
    kept, size = [], 0
    for item in items:
        size += len(json.dumps(item, ensure_ascii=False))
        if size > MAX_OUTPUT_CHARS:
            return kept, True
        kept.append(item)
    return kept, False


def _words(text: str) -> str:
    """Lowercase letters and digits only, words separated by single spaces (accents removed)."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", plain).split())


class RateLimited(ToolError):
    """A service answered 429; ``retry_after`` is the seconds it asked us to wait, if it said."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


async def _wait_turn(service: str, delay: float) -> None:
    """Return when ``service`` may be asked again: requests to it start at least ``delay`` seconds
    apart, one at a time (a turn is reserved before waiting, so concurrent callers queue up)."""
    now = time.monotonic()
    start = max(now, _gates.get(service, 0.0))
    _gates[service] = start + delay
    if start > now:
        await asyncio.sleep(start - now)


async def _fetch(context: ToolContext, url: str, what: str, service: str, params: dict[str, Any], *,
                 spacing: float, headers: dict[str, str] | None = None, follow: bool = True,
                 missing: str | None = None) -> Any:
    """GET ``url`` and return the response, ``spacing`` seconds after the previous request to
    ``service``. A 429 is a rate limit, 5xx a service that is down, 404 is ``missing`` (the error to
    raise, when given) and any other status of 300 or more is an error."""
    await _wait_turn(service, spacing)
    async with _network(context, what, follow=follow) as client:
        resp = await client.get(url, params=params, headers=headers)
    code = resp.status_code
    if code == 404 and missing:
        raise ToolError(missing)
    if code == 429:
        asked = resp.headers.get("retry-after", "")
        raise RateLimited(f"{what} failed: {service} rate limit (HTTP 429): wait a minute and try again",
                          float(asked) if asked.replace(".", "", 1).isdigit() else None)
    if code >= 500:
        raise ToolError(f"{what} failed: HTTP {code} from {service}: the service is down, try again later")
    if code >= 300:
        raise ToolError(f"{what} failed: HTTP {code} from {service}: check the arguments")
    return resp


def _json(resp: Any, what: str) -> Any:
    try:
        return resp.json()
    except ValueError:
        raise ToolError(f"{what} failed: the answer was not JSON: try again later") from None


# ------------------------------------------------------------------ arXiv
class ArxivPaper(TypedDict):
    id: str
    title: str
    authors: list[str]
    published: str
    summary: str
    pdf_url: str


class ArxivResult(TypedDict):
    papers: list[ArxivPaper]
    truncated: bool


_ARXIV_ID = re.compile(
    r"(?:arxiv:|https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)?"
    r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?(?:\.pdf)?", re.IGNORECASE)
_DOI = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:)?(10\.\d{4,9}/\S+)", re.IGNORECASE)


def _arxiv_id(text: str) -> str | None:
    """The arXiv id (no version) in ``2301.12345``, ``arXiv:2301.12345v2``, an arxiv.org URL or the
    arXiv DOI ``10.48550/arXiv.2301.12345``; None if ``text`` is none of these."""
    found = _ARXIV_ID.fullmatch(text.strip())
    return found.group(1) if found else None


def _arxiv_query(query: str) -> str:
    """arXiv's ``search_query`` for ``query``: its phrases (split at ``OR`` or commas, quotes dropped)
    each searched as an exact phrase in any field and joined with OR, which finds a paper when any
    phrase does. A plain query is one phrase."""
    phrases = [p.strip().strip('"').strip() for p in re.split(r"\s+OR\s+|,", query)]
    phrases = [p for p in phrases if p]
    if not phrases:
        raise ToolError("query is empty: give words or phrases to search for")
    return " OR ".join(f'all:"{p}"' for p in phrases)


async def _arxiv_entries(context: ToolContext, params: dict[str, Any]) -> list[Any]:
    """Entries of arXiv's API for ``params``, one request at a time and ``ARXIV_DELAY_S`` apart."""
    feedparser = lazy_import("feedparser", "research", "reading arXiv's answers")
    resp = await _fetch(context, ARXIV_API, "arXiv request", "arXiv", params, spacing=ARXIV_DELAY_S)
    entries = (await asyncio.to_thread(feedparser.parse, resp.content)).entries
    if entries and "/api/errors" in str(entries[0].get("id", "")):
        raise ToolError(f"arXiv request failed: {entries[0].get('summary', 'bad request')}: "
                        "check the query")
    return entries


def _arxiv_paper(entry: Any) -> ArxivPaper:
    pdf = next((link["href"] for link in entry.get("links", []) if link.get("type") == "application/pdf"),
               "")
    ident = _arxiv_id(str(entry.id)) or str(entry.id)
    return {"id": ident, "title": " ".join(entry.title.split()),
            "authors": [a.get("name", "") for a in entry.get("authors", [])],
            "published": str(entry.get("published", "")),
            "summary": " ".join(entry.get("summary", "").split())[:SUMMARY_CHARS],
            "pdf_url": (pdf or f"https://arxiv.org/pdf/{ident}").replace("http://", "https://", 1)}


async def arxiv_search(query: str, max_results: int = 20, sort: str = "relevance", *,
                       context: ToolContext) -> ArxivResult:
    """Search arXiv. ``query`` is one phrase, or several joined with ``OR`` or commas (``"sparse
    autoencoder" OR "sparse autoencoders"``): each is searched as an exact phrase in the title,
    abstract and other fields, and a paper matching any is returned. ``sort`` is ``relevance``
    (default) or ``date`` (newest first); ``max_results`` is 1 to 50. Each ``summary`` is the first
    500 characters of the abstract; ``truncated`` says papers were left out to fit the output cap.
    Calls are spaced three seconds apart, as arXiv asks."""
    if not 1 <= max_results <= 50:
        raise ToolError("max_results must be between 1 and 50: ask for fewer papers")
    if sort not in ("relevance", "date"):
        raise ToolError(f"unknown sort '{sort}': use relevance or date")
    entries = await _arxiv_entries(context, {
        "search_query": _arxiv_query(query), "start": 0, "max_results": max_results,
        "sortBy": "relevance" if sort == "relevance" else "submittedDate", "sortOrder": "descending"})
    papers, truncated = _fit([_arxiv_paper(e) for e in entries])
    return {"papers": papers, "truncated": truncated}


# ------------------------------------------------------------------ Semantic Scholar
class ScholarPaper(TypedDict):
    paper_id: str
    title: str
    year: int | None
    authors: list[str]
    venue: str
    citation_count: int | None
    doi: str | None


class ScholarResult(TypedDict):
    papers: list[ScholarPaper]
    truncated: bool


async def _scholar_get(context: ToolContext, path: str, what: str, params: dict[str, Any],
                       missing: str | None = None) -> Any:
    """GET from Semantic Scholar's graph API, trying up to 4 times when it answers 429 (waiting 2, 4
    and 8 s, or the ``Retry-After`` it names if that is at most 10 s; at most 14 s of waiting).
    ``SEMANTIC_SCHOLAR_API_KEY``, when set, is sent only here (redirects are not followed, so it
    cannot go to another host)."""
    key = os.environ.get(SEMANTIC_SCHOLAR_KEY)
    try:
        for attempt in range(SCHOLAR_TRIES):
            try:
                resp = await _fetch(context, f"{SEMANTIC_SCHOLAR_API}/{path}", what, "Semantic Scholar",
                                    params, spacing=SCHOLAR_DELAY_S,
                                    headers={"x-api-key": key} if key else None, follow=False,
                                    missing=missing)
                break
            except RateLimited as limited:
                wait = limited.retry_after
                if wait is None:
                    wait = SCHOLAR_BACKOFF_S * 2 ** attempt
                if attempt == SCHOLAR_TRIES - 1 or wait > SCHOLAR_MAX_WAIT_S:
                    raise
                await asyncio.sleep(wait)
    except ToolError as exc:
        if "HTTP 429" in str(exc):
            hint = ("the key is over its limit" if key else
                    f"or set the environment variable {SEMANTIC_SCHOLAR_KEY} to a free API key")
            raise ToolError(f"{exc}; {hint}") from None
        if key and ("HTTP 401" in str(exc) or "HTTP 403" in str(exc)):
            raise ToolError(f"{what} failed: Semantic Scholar refused the key in {SEMANTIC_SCHOLAR_KEY}: "
                            "correct it or unset the variable to use the public API") from None
        raise
    return _json(resp, what)


def _scholar_paper(raw: dict[str, Any]) -> ScholarPaper:
    ids = raw.get("externalIds") or {}
    return {"paper_id": raw.get("paperId") or "", "title": raw.get("title") or "", "year": raw.get("year"),
            "authors": [a.get("name") or "" for a in raw.get("authors") or []],
            "venue": raw.get("venue") or "", "citation_count": raw.get("citationCount"),
            "doi": ids.get("DOI") or (f"10.48550/arXiv.{ids['ArXiv']}" if ids.get("ArXiv") else None)}


_SCHOLAR_FIELDS = "paperId,title,year,authors,venue,citationCount,externalIds"


async def _scholar_search(context: ToolContext, query: str, limit: int) -> list[ScholarPaper]:
    data = await _scholar_get(context, "paper/search", "Semantic Scholar search",
                              {"query": query, "limit": limit, "fields": _SCHOLAR_FIELDS})
    return [_scholar_paper(p) for p in data.get("data") or []]  # no "data" key: nothing matched


async def semantic_scholar_search(query: str, limit: int = 20, *, context: ToolContext) -> ScholarResult:
    """Search Semantic Scholar's papers (title, abstract and more), best match first: ``{paper_id,
    title, year, authors, venue, citation_count, doi}``. ``limit`` is 1 to 100. The public API needs
    no key but rate limits (HTTP 429); then retry later or set ``SEMANTIC_SCHOLAR_API_KEY`` to a free
    key. ``doi`` is the arXiv DOI for a paper that is only on arXiv, and null when there is none."""
    if not 1 <= limit <= 100:
        raise ToolError("limit must be between 1 and 100: ask for fewer papers")
    if not query.strip():
        raise ToolError("query is empty: give words to search for")
    papers, truncated = _fit(await _scholar_search(context, query, limit))
    return {"papers": papers, "truncated": truncated}


# ------------------------------------------------------------------ fetch_paper
class PaperResult(TypedDict):
    title: str
    source_url: str
    pages: int
    text: str
    truncated: bool


async def _paper_sources(context: ToolContext, ident: str,
                         doi: str | None) -> tuple[str, list[str], list[str]]:
    """``(title, candidate PDF URLs in order, notes on what could not be asked)`` for an arXiv id or a
    DOI."""
    if doi is None:
        entries = await _arxiv_entries(context, {"id_list": ident})
        if not entries:
            raise ToolError(f"no arXiv paper has the id {ident}: check the id (arxiv_search finds ids)")
        return " ".join(entries[0].title.split()), [f"https://arxiv.org/pdf/{ident}"], []
    work = _json(await _fetch(context, f"{CROSSREF_API}/{urllib.parse.quote(doi, safe='')}", "DOI lookup",
                              "Crossref", {}, spacing=CROSSREF_DELAY_S,
                              missing=f"no paper has the DOI {doi}: check the DOI for typos"),
                 "DOI lookup")["message"]
    urls = [link["URL"] for link in work.get("link", []) if link.get("content-type") == "application/pdf"]
    notes: list[str] = []
    try:  # Semantic Scholar knows open-access copies the publisher does not link
        found = await _scholar_get(context, f"paper/DOI:{doi}", "open-access lookup",
                                   {"fields": "openAccessPdf,externalIds"},
                                   missing="unknown to Semantic Scholar")
        if (found.get("openAccessPdf") or {}).get("url"):
            urls.append(found["openAccessPdf"]["url"])
        if (found.get("externalIds") or {}).get("ArXiv"):
            urls.append(f"https://arxiv.org/pdf/{found['externalIds']['ArXiv']}")
    except ToolError as exc:
        notes.append(str(exc))
    return (work.get("title") or [""])[0], list(dict.fromkeys(urls)), notes


async def fetch_paper(id_or_doi: str, first_page: int = 1, last_page: int | None = None, *,
                      context: ToolContext) -> PaperResult:
    """Read a paper's text from an arXiv id (``1706.03762``, ``arXiv:...`` or an arxiv.org URL) or a DOI
    (``10.7554/eLife.12345``, or a doi.org URL). The PDF is fetched (an arXiv paper from arXiv, a DOI's
    paper from an open-access copy the publisher or Semantic Scholar points to; a paywalled one is an
    error), read with ``read_pdf`` and deleted again. ``pages`` is the paper's page count; ``text`` is
    the text of ``first_page`` to ``last_page`` (default the whole paper), capped at 20 000
    characters, and ``truncated`` says it was cut: ask for a later page range to read on."""
    if first_page < 1:
        raise ToolError(f"bad first_page {first_page}: pages count from 1")
    arxiv = _arxiv_id(id_or_doi)
    doi = None if arxiv else (_DOI.fullmatch(id_or_doi.strip()) or [None, None])[1]
    if not arxiv and not doi:
        raise ToolError(f"'{id_or_doi}' is not an arXiv id or a DOI: pass an id such as 1706.03762 "
                        "or a DOI such as 10.7554/eLife.12345")
    title, urls, notes = await _paper_sources(context, arxiv or "", doi)
    scratch = f".scratch/research/paper-{uuid.uuid4().hex}.pdf"
    for url in urls:
        try:
            await download_file(url, scratch, PAPER_PDF_MB, context=context)
            pdf = await asyncio.to_thread(read_pdf, scratch, first_page, last_page, context=context)
        except ToolError as exc:
            notes.append(f"{url}: {exc}")
            continue
        finally:
            context.path(scratch).unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                context.path(scratch).parent.rmdir()
        text = "\n\n".join(p["text"] for p in pdf["pages"])
        return {"title": title, "source_url": url, "pages": pdf["total_pages"],
                "text": text[:MAX_OUTPUT_CHARS],
                "truncated": pdf["truncated"] or len(text) > MAX_OUTPUT_CHARS}
    raise ToolError(f"no readable open-access PDF for {id_or_doi} ({'; '.join(notes) or 'none linked'}): "
                    "the paper may be paywalled; look for a preprint with arxiv_search or web_search")


# ------------------------------------------------------------------ check_citation
class CitationMatch(TypedDict):
    title: str
    doi: str | None
    year: int | None
    authors: list[str]


class CitationResult(TypedDict):
    found: bool
    match: CitationMatch | None
    score: float


def _title_similarity(a: str, b: str) -> float:
    """How alike two titles are, 0 to 1: the ratio of ``difflib.SequenceMatcher`` on the titles'
    lowercase letters and digits, so case, accents and punctuation do not matter."""
    return difflib.SequenceMatcher(None, _words(a), _words(b)).ratio()


def _family(name: str) -> str:
    """A name's family name, as letters and digits: before the comma in ``Vaswani, A.``, else the last
    word."""
    return _words(name.split(",")[0] if "," in name else name).split(" ")[-1]


def _citation_score(title: str, authors: list[str] | None, year: int | None, paper: CitationMatch) -> float:
    """Similarity, 0 to 1, between a citation and a paper: a weighted mean of the title similarity
    (weight 0.6), the share of the citation's authors whose family name is among the paper's (0.25)
    and the year agreement (0.15: 1 if equal, 0.5 if one year apart, as with a preprint, else 0). A
    part the citation or the paper does not give is left out and the weights of the rest are scaled
    up, so a title alone scores its title similarity."""
    parts = [(_TITLE_WEIGHT, _title_similarity(title, paper["title"]))]
    wanted = [f for f in (_family(a) for a in authors or [] if _words(a) not in ("", "et al", "al")) if f]
    if wanted and paper["authors"]:
        known = {_family(a) for a in paper["authors"]}
        parts.append((_AUTHOR_WEIGHT, sum(f in known for f in wanted) / len(wanted)))
    if year is not None and paper["year"] is not None:
        parts.append((_YEAR_WEIGHT, {0: 1.0, 1: 0.5}.get(abs(year - paper["year"]), 0.0)))
    return round(sum(w * s for w, s in parts) / sum(w for w, _ in parts), 3)


def _crossref_paper(item: dict[str, Any]) -> CitationMatch:
    years = (item.get("issued") or {}).get("date-parts") or [[None]]
    return {"title": (item.get("title") or [""])[0], "doi": item.get("DOI"),
            "year": years[0][0] if years[0] else None,
            "authors": [" ".join(filter(None, (a.get("given"), a.get("family")))) or a.get("name", "")
                        for a in item.get("author") or []]}


def _arxiv_citation(entry: Any) -> CitationMatch:
    paper = _arxiv_paper(entry)
    return {"title": paper["title"], "doi": f"10.48550/arXiv.{paper['id']}",
            "year": int(paper["published"][:4]) if paper["published"][:4].isdigit() else None,
            "authors": paper["authors"]}


def _is_found(year: int | None, match: CitationMatch | None, score: float) -> bool:
    """Whether a candidate scoring ``score`` is the cited paper: a score of at least FOUND_SCORE and,
    when both years are known, at most one year apart (a preprint)."""
    return (match is not None and score >= FOUND_SCORE
            and (year is None or match["year"] is None or abs(year - match["year"]) <= 1))


def _best(title: str, authors: list[str] | None, year: int | None,
          candidates: list[CitationMatch]) -> tuple[CitationMatch | None, float]:
    """The candidate that is the cited paper (the best scoring of those, when several are), else the
    best scoring one; and its score."""
    scored = [(_citation_score(title, authors, year, c), c) for c in candidates if c["title"]]
    if not scored:
        return None, 0.0
    score, match = max(scored, key=lambda pair: (_is_found(year, pair[1], pair[0]), pair[0]))
    return match, score


async def check_citation(title: str, authors: list[str] | None = None, year: int | None = None, *,
                         context: ToolContext) -> CitationResult:
    """Check that a citation is a real paper: look the title (and author family names) up in Crossref
    and, if nothing there is the cited paper, in arXiv by title and then in Semantic Scholar (which
    has papers in neither). ``score`` is a candidate's similarity to the citation, 0 to 1: a weighted
    mean of title similarity (0.6), the share of the given authors whose family names the paper has
    (0.25) and year agreement (0.15, half credit one year apart); a part not given is left out.
    ``found`` is true when a candidate scores at least 0.8 and, when ``year`` is given, is from that
    year or one year apart (a preprint); ``match`` is then that paper (``{title, doi, year,
    authors}``) and ``score`` its score. Otherwise ``match`` is null and ``score`` is the closest
    candidate's, so a record with the right title and authors but a year further off is not found
    and scores at most 0.85. Judge by the score, not by ``found`` alone. A search that cannot be
    completed is an error, never "not found"."""
    if not title.strip():
        raise ToolError("title is empty: pass the cited paper's title")
    query = " ".join([title, *(_family(a) for a in (authors or [])[:3])])

    async def crossref() -> list[CitationMatch]:
        data = _json(await _fetch(context, CROSSREF_API, "citation lookup", "Crossref", {
            "query.bibliographic": query, "rows": 10, "select": "title,DOI,issued,author"},
            spacing=CROSSREF_DELAY_S), "citation lookup")
        return [_crossref_paper(i) for i in data["message"]["items"]]

    async def arxiv() -> list[CitationMatch]:
        phrase = " ".join(title.replace('"', " ").split())
        return [_arxiv_citation(e) for e in await _arxiv_entries(
            context, {"search_query": f'ti:"{phrase}"', "start": 0, "max_results": 10})]

    async def scholar() -> list[CitationMatch]:
        return [{"title": p["title"], "doi": p["doi"], "year": p["year"], "authors": p["authors"]}
                for p in await _scholar_search(context, title, 10)]

    match, score = None, 0.0
    for source in (crossref, arxiv, scholar):
        other, other_score = _best(title, authors, year, await source())
        if (_is_found(year, other, other_score), other_score) > (_is_found(year, match, score), score):
            match, score = other, other_score
        if _is_found(year, match, score):
            return {"found": True, "match": match, "score": score}
    return {"found": False, "match": None, "score": score}


# ------------------------------------------------------------------ Hugging Face datasets
SOURCES = ("huggingface",)
HUB_ID = re.compile(r"[A-Za-z0-9_][\w.\-]*/[A-Za-z0-9_][\w.\-]*")  # org/name, no leading dots
DATASET_TIME_FACTOR = 20  # a download may take this many times the fetch timeout (30 s): 10 minutes


class DatasetHit(TypedDict):
    id: str
    downloads: int
    likes: int
    tags: list[str]
    last_modified: str


class DatasetSearchResult(TypedDict):
    datasets: list[DatasetHit]
    truncated: bool


class DownloadDatasetResult(TypedDict):
    path: str
    rows: int
    files: list[str]


def _check_source(source: str) -> None:
    if source not in SOURCES:
        raise ToolError(f"unknown source '{source}': only {', '.join(SOURCES)} is supported")


def _hub_error(exc: Exception, what: str, noun: str = "dataset") -> ToolError:
    """The ToolError for an exception from huggingface_hub or datasets; ``noun`` names what was
    asked for (dataset, model, repo)."""
    kinds = {c.__name__ for c in type(exc).__mro__}
    if "GatedRepoError" in kinds:
        return ToolError(f"{what} failed: the {noun} is gated: accept its terms on huggingface.co and "
                         "put a token with access in the environment as HF_TOKEN")
    if kinds & {"RepositoryNotFoundError", "DatasetNotFoundError", "BucketNotFoundError"}:
        finder = " (dataset_search finds ids)" if noun == "dataset" else ""
        return ToolError(f"{what} failed: no such {noun} (or it is private): check the id{finder}; "
                         f"a private {noun} needs HF_TOKEN in the environment")
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return ToolError(f"{what} failed: Hugging Face refused access (HTTP {status}): put a token that "
                         f"can read the {noun} in the environment as HF_TOKEN")
    if status == 429:
        return ToolError(f"{what} failed: Hugging Face rate limit (HTTP 429): wait a minute and try again")
    if status and status >= 500:
        return ToolError(f"{what} failed: HTTP {status} from Hugging Face: the service is down, "
                         "try again later")
    hint = " (and, for datasets, the split and config names)" if noun == "dataset" else ""
    return ToolError(f"{what} failed: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}: "
                     f"check the {noun} id{hint}")


def _tree_bytes(folder: Any) -> int:
    """Bytes of the files under ``folder`` (symbolic links not followed)."""
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file() and not f.is_symlink())


def _leaves_folder(value: str) -> bool:
    """Whether a path or URL from a dataset card could point outside the dataset's folder: a URL
    (``hf://``, ``https://``), an absolute path (also Windows style), ``~`` or a ``..`` segment."""
    parts = value.replace("\\", "/").split("/")
    return ("://" in value or value.startswith(("/", "~", "\\")) or ".." in parts
            or re.match(r"[A-Za-z]:", value) is not None)


def _foreign_data_files(card: dict[str, Any]) -> list[str]:
    """Every string in a dataset card's configs (``data_files``, ``data_dir`` and any other key, since
    ``datasets`` reads paths from them) that could leave the dataset: see ``_leaves_folder``."""
    found: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            if _leaves_folder(value):
                found.append(value)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)

    for config in card.get("configs") or []:
        walk(config)
    return found


def _open_builder(datasets: Any, folder: Any, config: str | None, cache_dir: str) -> Any:
    """The ``datasets`` builder for the downloaded dataset in ``folder``, once every data file it
    resolved (from the card's ``data_files`` and ``data_dir``, however spelled) is checked to lie
    inside ``folder``: the card was already screened, this checks what ``datasets`` actually chose,
    before any of it is read."""
    builder = datasets.load_dataset_builder(str(folder), config, cache_dir=cache_dir)
    root = folder.resolve()
    chosen = [str(f) for files in (builder.config.data_files or {}).values() for f in files]
    if builder.config.data_dir:
        chosen.append(str(builder.config.data_dir))
    stray = []
    for name in chosen:
        try:
            inside = "://" not in name and (root / name).resolve().is_relative_to(root)
        except (OSError, ValueError):
            inside = False
        if not inside:
            stray.append(name)
    if stray:
        raise ToolError(f"the dataset's card points at files outside the dataset ({stray[:3]}): the tool "
                        "only reads a dataset's own files")
    return builder


async def dataset_search(query: str, source: str = "huggingface", limit: int = 20, *,
                         context: ToolContext) -> DatasetSearchResult:
    """Search datasets by words in their name (Hugging Face Hub), most downloaded first:
    ``{id, downloads, likes, tags, last_modified}``; an id goes to ``download_dataset``. ``limit`` is 1
    to 100. ``source`` must be ``huggingface``. The environment variable ``HF_TOKEN``, if set, is used
    by the Hub library for Hugging Face only."""
    _check_source(source)
    if not 1 <= limit <= 100:
        raise ToolError("limit must be between 1 and 100: ask for fewer datasets")
    hub = lazy_import("huggingface_hub", "hf", "searching Hugging Face datasets")

    def search() -> list[Any]:
        return list(hub.HfApi().list_datasets(search=query, sort="downloads", limit=limit))

    try:
        async with asyncio.timeout(context.fetch_timeout):
            found = await asyncio.to_thread(search)
    except TimeoutError:
        raise ToolError(f"dataset search timed out after {context.fetch_timeout:g} s (the fixed limit "
                        "for one search): try again later, or with a more specific query") from None
    except Exception as exc:  # the Hub library raises its own and requests'/httpx's exception types
        raise _hub_error(exc, "dataset search") from exc
    hits: list[DatasetHit] = [
        {"id": d.id, "downloads": d.downloads or 0, "likes": d.likes or 0, "tags": list(d.tags or [])[:12],
         "last_modified": d.last_modified.isoformat() if d.last_modified else ""} for d in found]
    kept, truncated = _fit(hits)
    return {"datasets": kept, "truncated": truncated}


async def download_dataset(id: str, source: str = "huggingface", split: str | None = None,
                           path: str = "dataset", config: str | None = None, max_mb: float = DATASET_MB,
                           *, context: ToolContext) -> DownloadDatasetResult:
    """Download a Hugging Face dataset into the workspace folder ``path`` as Parquet files, one per
    split (``train.parquet`` ...), or only ``split``: ``{path, rows, files}`` where ``rows`` is the
    total rows written and ``files`` the files, relative to the workspace (read them with
    ``read_table``). ``config`` picks a configuration for datasets that have several (the error
    lists them). ``id`` is the Hub's ``org/name``. The dataset's own files are downloaded at the
    revision just checked, into a scratch folder in the workspace that is deleted afterwards, and
    loaded from there, so a local folder of the same name is never used; a dataset whose card
    points at data in other repos or URLs is refused. A dataset whose files total more than
    ``max_mb`` megabytes (default 500) is refused before anything is downloaded, the bytes on disk
    are checked during the download and for the Parquet output, and the whole job is limited to 10
    minutes (a fixed limit), checked between files, so one very large file can overrun it. Dataset
    loading scripts are never run (``datasets`` 4 or later does not support them). ``HF_TOKEN`` from
    the environment, if set, is used for private or gated datasets."""
    _check_source(source)
    if not HUB_ID.fullmatch(id):
        raise ToolError(f"'{id}' is not a dataset id: use the Hub's id such as scikit-learn/iris "
                        "(dataset_search finds ids)")
    if max_mb <= 0:
        raise ToolError("max_mb must be above 0: pass the largest download to accept, in megabytes")
    out = context.path(path)
    if out.exists() and not out.is_dir():
        raise ToolError(f"{path} is a file: give a folder name for the dataset's files")
    hub = lazy_import("huggingface_hub", "hf", "downloading Hugging Face datasets")
    datasets = lazy_import("datasets", "hf", "downloading Hugging Face datasets")
    version = importlib.metadata.version("datasets")
    if int(version.split(".")[0]) < 4:
        raise ToolError(f"datasets {version} can run a dataset's loading script: upgrade with "
                        "pip install 'datasets>=4' (4 and later never run them)")

    scratch = context.path(f".scratch/hf-{uuid.uuid4().hex}")
    cap = int(max_mb * 1024 * 1024)
    deadline = time.monotonic() + context.fetch_timeout * DATASET_TIME_FACTOR

    def overdue() -> ToolError:
        limit = context.fetch_timeout * DATASET_TIME_FACTOR
        return ToolError(f"download of {id} took longer than {limit:g} s (the fixed limit for one "
                         "download): try again, or pick a smaller dataset")

    def snapshot() -> None:
        """The dataset's own files at one pinned revision, into ``scratch``; refuses a dataset whose
        card points at data elsewhere, and one over the byte cap (by the Hub's sizes before, and by
        the bytes on disk during and after)."""
        info = hub.HfApi().dataset_info(id, files_metadata=True)
        foreign = _foreign_data_files(info.card_data.to_dict() if info.card_data else {})
        if foreign:
            raise ToolError(f"{id} takes its data from outside the dataset ({foreign}): the tool only "
                            "downloads a dataset's own files; use download_file on those instead")
        total = sum(sib.size or 0 for sib in info.siblings or [])
        if total > cap:
            raise ToolError(f"{id} is {total / 1024 / 1024:.1f} MB, over max_mb={max_mb:g}: raise max_mb if "
                            "you want a dataset that large, or pick a smaller one")
        for sib in info.siblings or []:
            if time.monotonic() > deadline:
                raise overdue()
            hub.hf_hub_download(id, sib.rfilename, repo_type="dataset", revision=info.sha,
                                local_dir=scratch)
            if _tree_bytes(scratch) > cap:
                raise ToolError(f"{id} is over max_mb={max_mb:g} on disk: raise max_mb if you want a "
                                "dataset that large")

    def load_and_write() -> list[str]:
        datasets.disable_progress_bars()
        # an absolute folder: it can only be that folder, never a same-named local folder or the Hub
        builder = _open_builder(datasets, scratch, config, str(scratch / ".cache"))
        builder.download_and_prepare()  # local files only: nothing is fetched
        loaded = builder.as_dataset(split=split)
        parts = {split: loaded} if split else dict(loaded)
        out.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        try:
            for name, part in parts.items():
                if not re.fullmatch(r"[\w.\-]+", name):
                    raise ToolError(f"split name '{name}' is not safe as a file name: ask for another split")
                part.to_parquet(str(out / f"{name}.parquet"))
                written.append(f"{path.rstrip('/')}/{name}.parquet")
                if sum(context.path(rel).stat().st_size for rel in written) > cap:
                    raise ToolError(f"the Parquet files of {id} are over max_mb={max_mb:g}: ask for one "
                                    "split or raise max_mb")
        except BaseException:
            for rel in written:
                context.path(rel).unlink(missing_ok=True)
            raise
        return written

    try:
        async with asyncio.timeout(context.fetch_timeout * DATASET_TIME_FACTOR):
            await asyncio.to_thread(snapshot)
            files = await asyncio.to_thread(load_and_write)
    except ToolError:
        raise
    except TimeoutError:
        raise overdue() from None
    except Exception as exc:  # the Hub library and datasets raise their own exception types
        raise _hub_error(exc, f"download of {id}") from exc
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        with contextlib.suppress(OSError):
            scratch.parent.rmdir()
    rows = sum(read_table(rel, limit=1, context=context)["total_rows"] for rel in files)
    return {"path": path, "rows": rows, "files": files}


TOOLS = [tool_from_function(fn.__name__, fn) for fn in (
    arxiv_search, semantic_scholar_search, fetch_paper, check_citation, dataset_search, download_dataset)]


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "arxiv_search": ("research",),
    "check_citation": ("research",),
    "fetch_paper": ("research", "documents"),
    "dataset_search": ("hf",),
    "download_dataset": ("hf", "documents"),
}
