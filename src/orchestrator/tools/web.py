"""Web tools: search the web and fetch pages."""

from __future__ import annotations

import asyncio
from typing import Any

from ..types import INTEGER, STRING, list_of, obj
from .core import ToolContext, ToolError, ToolSpec, _schema, _truncate


async def _web_search(ctx: ToolContext, query: str, max_results: int) -> dict[str, Any]:
    from ddgs import DDGS

    def search() -> list[dict[str, Any]]:
        return list(DDGS().text(query, max_results=max(1, min(max_results, 20))))

    try:
        hits = await asyncio.to_thread(search)
    except Exception as exc:  # the search backend raises its own exception types
        if "no results found" in str(exc).lower():
            return {"results": []}  # an answer, not a failure: the pipeline decides what to do
        raise ToolError(f"search failed: {type(exc).__name__}: {exc}") from exc
    results = []
    for hit in hits:
        url = hit.get("href") or hit.get("url") or ""
        if url.startswith(("http://", "https://")):
            results.append({"title": hit.get("title", ""), "url": url, "snippet": hit.get("body", "")})
    return {"results": results}


_USER_AGENT = "Mozilla/5.0 (compatible; orchestrator-pipeline/2.0)"


# content types that are text even though they are not text/*: JSON and XML APIs (Atom, RSS), CSV, YAML
_TEXT_LIKE = ("json", "xml", "csv", "yaml", "javascript")


async def _web_fetch(ctx: ToolContext, url: str) -> dict[str, Any]:
    import httpx
    from bs4 import BeautifulSoup

    if not url.startswith(("http://", "https://")):
        raise ToolError("url must start with http:// or https://")
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=ctx.fetch_timeout,
                                     headers={"User-Agent": _USER_AGENT}) as client:
            resp = await client.get(url)
    except httpx.HTTPError as exc:
        raise ToolError(f"fetch failed: {type(exc).__name__}: {exc}") from exc
    content_type = resp.headers.get("content-type", "")
    if "html" in content_type:
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else ""
        text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    elif content_type.startswith("text/") or any(k in content_type for k in _TEXT_LIKE):
        title, text = "", resp.text
    else:
        title, text = "", f"[non-text content: {content_type}, {len(resp.content)} bytes]"
    return {"url": str(resp.url), "status": resp.status_code, "title": title,
            "text": _truncate(text, 40_000)}

TOOLS = [
        ToolSpec("web_search", "Search the web (DuckDuckGo). Returns titles, URLs and snippets.",
                 _schema(query=("string", "search query"),
                         max_results=("integer", "number of results, 1-20")),
                 obj(results=list_of(obj(title=STRING, url=STRING, snippet=STRING))), _web_search),
        ToolSpec("web_fetch", "Fetch a web page and return its readable text.",
                 _schema(url=("string", "absolute http(s) URL")),
                 obj(url=STRING, status=INTEGER, title=STRING, text=STRING), _web_fetch),
]
CODE: set[str] = set()
