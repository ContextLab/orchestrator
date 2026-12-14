"""Web tools: search and fetch pages, download files, call HTTP APIs, drive a browser, and look up
weather, stock quotes, news and Wikipedia.

Every network call is bounded by the context's ``fetch_timeout``, a fixed 30 s (no pipeline setting
changes it); a downloaded file is bounded by its size cap instead of a total time. Failures raise
ToolError.

Every tool here but ``http_request`` (a code tool) refuses link-local and cloud-metadata addresses
(see ``_BLOCKED_NETWORKS`` and ``_METADATA_NAMES``): the host is checked after it is resolved and on
every redirect, and httpx answers also by the address actually connected to. localhost and private
network addresses (10.x, 192.168.x, ...) stay reachable. The browser's remaining gaps are described in
docs/pipelines.md (Tools)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import ipaddress
import json as _json
import os
import re
import urllib.parse
import urllib.request
import zlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, TypedDict

from .._lazy import lazy_import
from ..runlog import redact, register_env_secret, secrets_in_environment
from .core import MAX_OUTPUT_CHARS, ToolContext, ToolError, _truncate, part_file, tool_from_function
from .documents import html_text_to_markdown
from .files import _named_output

_USER_AGENT = "Mozilla/5.0 (compatible; orchestrator-pipeline/2.0)"
WEB_FETCH_CHARS = 40_000  # web_fetch returns more than the usual cap: pages are long
WEB_FETCH_BYTES = 10_000_000  # web_fetch reads at most this much of a body
_CHUNK = 64 * 1024
CODE: set[str] = {"http_request"}  # $NAME in a header sends any environment variable anywhere


# ------------------------------------------------------------------ shared plumbing
_URL_FORBIDDEN = re.compile(r"[\\\s\x00-\x1f\x7f]")  # backslashes, whitespace, control characters


def _check_url(url: str) -> str:
    """``url`` rebuilt from its parsed parts, after refusing anything a parser could read two ways:
    another scheme, backslashes, whitespace, control characters or a ``user@`` part. Clients get the
    rebuilt URL, so what was checked is what is fetched."""
    if not url.startswith(("http://", "https://")):
        raise ToolError("url must start with http:// or https://")
    if _URL_FORBIDDEN.search(url):
        raise ToolError("url may not contain backslashes, spaces or control characters: percent-encode "
                        "them (%5C, %20)")
    try:
        parts = urllib.parse.urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError as exc:
        raise ToolError(f"url is not a valid URL ({exc}): check it") from None
    if "@" in parts.netloc:
        raise ToolError("url may not contain a user name or password (user@host): pass credentials in a "
                        "header instead")
    if not host:
        raise ToolError("url has no host name: write it as http(s)://host/path")
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc += f":{port}"
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


_METADATA_NAMES = {"metadata.google.internal", "metadata.goog"}
_BLOCKED_NETWORKS = [ipaddress.ip_network(n) for n in (
    "169.254.0.0/16", "fe80::/10",  # link-local (AWS, GCP, Azure, OpenStack metadata: 169.254.169.254)
    "fd00:ec2::254/128",  # AWS metadata over IPv6
    "fd20:ce::254/128",  # GCP metadata over IPv6
    "100.100.100.200/32",  # Alibaba Cloud metadata
    "192.0.0.192/32",  # Oracle Cloud metadata
)]
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")


def _addresses_of(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> list[Any]:
    """``ip`` and the IPv4 address embedded in it (IPv4-mapped, NAT64, 6to4, IPv4-compatible)."""
    if isinstance(ip, ipaddress.IPv4Address):
        return [ip]
    embedded = ip.ipv4_mapped or ip.sixtofour
    if embedded is None and (ip in _NAT64 or (ip in _IPV4_COMPATIBLE and int(ip) > 1)):
        embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return [ip] if embedded is None else [ip, embedded]


async def _refuse_metadata_host(host: str) -> None:
    """Refuse a host that is, or resolves to, a link-local or cloud-metadata address, or that cannot
    be resolved (it could not be checked)."""
    name = host.strip("[]").rstrip(".").lower()
    if name in _METADATA_NAMES:
        raise ToolError(f"{host} is a link-local or cloud-metadata address, which web tools may not "
                        "reach: use a public or local-network address")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(name, None)
    except OSError as exc:
        raise ToolError(f"cannot look up the host {host} ({exc}): check the URL and the network "
                        "connection") from None
    for info in infos:
        _refuse_blocked_address(str(info[4][0]), host)


def _refuse_blocked_address(address: str, host: str) -> None:
    ip = ipaddress.ip_address(address.split("%")[0])
    if any(a in net for a in _addresses_of(ip) for net in _BLOCKED_NETWORKS):
        raise ToolError(f"{host} is a link-local or cloud-metadata address, which web tools may not "
                        "reach: use a public or local-network address")


async def _guard_request(request: Any) -> None:
    """httpx request hook: refuse link-local and metadata addresses, redirects included. The host as
    sent (IDNA-encoded), not as decoded for display."""
    await _refuse_metadata_host(request.url.raw_host.decode("ascii"))


async def _guard_response(response: Any) -> None:
    """httpx response hook, before the body is read: refuse when the address actually connected to is
    blocked, whatever the name resolved to when it was checked (DNS rebinding)."""
    stream = response.extensions.get("network_stream")
    server = stream.get_extra_info("server_addr") if stream is not None else None
    try:
        if not server:  # fail closed: an answer from an address that cannot be checked is refused
            raise ToolError(f"the address {response.request.url.host} connected to could not be "
                            "verified, so its answer is refused: try again, or without a proxy")
        _refuse_blocked_address(str(server[0]), response.request.url.host)
    except ToolError:
        await response.aclose()
        raise


_CONNECT_TIMEOUT = 5.0  # seconds to wait for one connection attempt, at most
_CONNECT_RETRIES = 3  # so four attempts, which together stay within the limit for one request
# what a model is told to do when an outside service fails (the errors below end with it)
_IF_IT_FAILS = ("outside services fail now and then: call again once, and if that fails too, use another "
                "source or report the result as unavailable; never make one up")


@contextlib.asynccontextmanager
async def _network(context: ToolContext, what: str, *, total: bool = True,
                   follow: bool = True, guard: bool = True) -> AsyncIterator[Any]:
    """An httpx client for one network operation. httpx's timeouts and (``total``) a limit on the
    whole operation are ``context.fetch_timeout``; httpx errors become ToolErrors. With ``guard``
    every request (redirects too) to a link-local or cloud-metadata address is refused."""
    import httpx

    limit = context.fetch_timeout
    try:
        async with contextlib.AsyncExitStack() as stack:
            if total:
                await stack.enter_async_context(asyncio.timeout(limit))
            client = await stack.enter_async_context(httpx.AsyncClient(
                follow_redirects=follow, headers={"User-Agent": _USER_AGENT},
                # a connection that stalls is tried again (httpx's own retry) instead of using up the
                # limit. Giving httpx a transport turns off its proxy settings from the environment, so
                # with a proxy configured the default transport (no retry) is kept.
                transport=(None if urllib.request.getproxies()
                           else httpx.AsyncHTTPTransport(retries=_CONNECT_RETRIES)),
                timeout=httpx.Timeout(limit, connect=min(limit / (_CONNECT_RETRIES + 1), _CONNECT_TIMEOUT)),
                event_hooks={"request": [_guard_request] if guard else [],
                             "response": [_guard_response] if guard else []}))
            yield client
    except (httpx.TimeoutException, TimeoutError):
        raise ToolError(f"{what} timed out after {limit:g} s (the fixed limit for one request): "
                        f"{_IF_IT_FAILS}") from None
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise ToolError(f"{what} failed: {type(exc).__name__}: {exc}: check the URL; "
                        f"{_IF_IT_FAILS}") from exc


async def _get_json(context: ToolContext, url: str, what: str, **params: Any) -> Any:
    """GET ``url`` (query ``params``) and parse the JSON answer; a status of 400 or more is an error."""
    async with _network(context, what) as client:
        resp = await client.get(url, params=params)
    if resp.status_code >= 400:
        raise ToolError(f"{what} failed: HTTP {resp.status_code} from {urllib.parse.urlsplit(url).netloc}: "
                        f"{_IF_IT_FAILS}")
    try:
        return resp.json()
    except ValueError:
        raise ToolError(f"{what} failed: the answer was not JSON: {_IF_IT_FAILS}") from None


# ------------------------------------------------------------------ web_search, web_fetch
class SearchHit(TypedDict):
    title: str
    url: str
    snippet: str


class WebSearchResult(TypedDict):
    results: list[SearchHit]


# the library's automatic choice first; when it finds nothing, each backend by name, as "auto" can
# stop before it reaches the one backend that is answering; then "auto" twice more, as a throttled
# address gets an answer from it in about two tries of three while every named backend refuses
SEARCH_BACKENDS = ("auto", "yahoo", "duckduckgo", "brave", "mojeek", "startpage", "auto", "auto")


async def web_search(query: str, max_results: int = 10) -> WebSearchResult:
    """Search the web (with the ddgs library, which asks several search backends). Returns titles,
    URLs and snippets.

    The library chooses the backends first; when that finds nothing, each backend is asked by name
    in turn, and then the library chooses twice more, as backends often refuse or answer nothing
    while another one, or a later try, gives results. An empty list
    means none of them found anything (a backend that timed out counts as finding nothing); a
    search in which every one failed with another error (no connection, say) is an error.
    ``max_results`` is at most 20. The library's ``DDGS_PROXY`` environment variable is honoured.

    Unreliable: the backends are free and now and then all refuse, so an empty list does not show
    that nothing exists. On an empty list or an error, search once more with a shorter or reworded
    query; if that gives nothing either, use another source (``wikipedia``, or ``web_fetch`` on an
    address you know) or report that the search was unavailable. Never make results up."""
    from ddgs import DDGS
    from ddgs.exceptions import TimeoutException

    def search() -> list[dict[str, Any]]:
        errors: list[Exception] = []  # of the backends that failed with an error, not "No results found."
        for backend in SEARCH_BACKENDS:
            try:
                return DDGS().text(query, backend=backend, max_results=max(1, min(max_results, 20)))
            except TimeoutException:  # a slow backend: the next one is asked
                continue
            except Exception as exc:  # the library raises its own exception types
                if "no results found" not in str(exc).lower():
                    errors.append(exc)
        if len(errors) < len(SEARCH_BACKENDS):  # some backend found nothing, without an error
            return []
        raise ToolError(f"search failed: {type(errors[-1]).__name__}: {errors[-1]}: "
                        f"{_IF_IT_FAILS}") from errors[-1]

    results: list[SearchHit] = []
    for hit in await asyncio.to_thread(search):
        url = hit.get("href") or hit.get("url") or ""
        if url.startswith(("http://", "https://")):
            results.append({"title": hit.get("title", ""), "url": url, "snippet": hit.get("body", "")})
    return {"results": results}


# content types that are text even though they are not text/*: JSON and XML APIs (Atom, RSS), CSV, YAML
_TEXT_LIKE = ("json", "xml", "csv", "yaml", "javascript")
_FETCH_FORMATS = ("text", "markdown", "html")


class WebFetchResult(TypedDict):
    url: str
    status: int
    title: str
    text: str


async def web_fetch(url: str, format: str = "text", *, context: ToolContext) -> WebFetchResult:
    """Fetch a web page and return it. ``format`` is ``text`` (readable text, the default),
    ``markdown`` or ``html`` (the page's source). At most the first 10 MB of the page is read,
    counted after a gzip or deflate body is decoded; a page sent in any other content encoding is
    refused. Its text is capped at 40 000 characters. Link-local and cloud-metadata addresses are refused;
    localhost and private network addresses are reachable."""
    from bs4 import BeautifulSoup

    url = _check_url(url)
    if format not in _FETCH_FORMATS:
        raise ToolError(f"unknown format '{format}': use one of {', '.join(_FETCH_FORMATS)}")
    body = bytearray()
    async with _network(context, "fetch") as client:
        # identity asked for; a compressed answer anyway is inflated a bounded piece at a time, so the
        # cap holds for the decoded page (a small gzip can inflate to gigabytes)
        async with client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as resp:
            encoding = resp.headers.get("content-encoding", "identity").strip().lower()
            if encoding in ("gzip", "x-gzip", "deflate"):
                inflate: Any = zlib.decompressobj(zlib.MAX_WBITS | 32)  # gzip or zlib header
            elif encoding not in ("", "identity"):
                raise ToolError(f"{url} answered with content encoding '{encoding}', which web_fetch "
                                "does not decode: use download_file to save the raw bytes")
            else:
                inflate = None
            async for raw in resp.aiter_raw(_CHUNK):
                try:
                    body += inflate.decompress(raw, WEB_FETCH_BYTES + 1 - len(body)) if inflate else raw
                except zlib.error as exc:
                    raise ToolError(f"{url} sent a broken {encoding} body ({exc}): try again") from None
                if len(body) > WEB_FETCH_BYTES:
                    break
    cut = len(body) > WEB_FETCH_BYTES
    del body[WEB_FETCH_BYTES:]
    page = body.decode(resp.encoding or "utf-8", errors="replace")
    content_type = resp.headers.get("content-type", "")
    if "html" in content_type:
        soup = BeautifulSoup(page, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else ""
        if format == "html":
            text = page
        elif format == "markdown":
            text = html_text_to_markdown(page)
        else:
            for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                tag.decompose()
            text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    elif content_type.startswith("text/") or any(k in content_type for k in _TEXT_LIKE):
        title, text = "", page
    else:
        title, text = "", f"[non-text content: {content_type}, {len(body)}{'+' if cut else ''} bytes]"
    text = _truncate(text, WEB_FETCH_CHARS)
    if cut:
        text += f"\n[the page was cut at {WEB_FETCH_BYTES:,} bytes: only its start was read]"
    return {"url": str(resp.url), "status": resp.status_code, "title": title, "text": text}


# ------------------------------------------------------------------ download_file
class DownloadResult(TypedDict):
    path: str
    bytes: int
    content_type: str


async def download_file(url: str, path: str, max_mb: float = 200, *, context: ToolContext) -> DownloadResult:
    """Download a URL to a workspace file (replacing it), streaming to disk. A file larger than
    ``max_mb`` megabytes (default 200) is refused: the download stops and no file is left."""
    url = _check_url(url)
    if max_mb <= 0:
        raise ToolError("max_mb must be above 0: pass the largest download to accept, in megabytes")
    limit = int(max_mb * 1024 * 1024)
    too_big = (f"the file is larger than max_mb={max_mb:g}: raise max_mb if you really want "
               "a file that large")
    dest = context.path(path)
    if dest.is_dir():
        raise ToolError(f"{path} is a folder: give a file name")
    size = 0
    with part_file(dest) as partial:
        async with _network(context, "download", total=False) as client:
            async with client.stream("GET", url) as resp:
                if resp.status_code >= 400:
                    raise ToolError(f"download failed: HTTP {resp.status_code} from {url}: "
                                    "check the URL")
                declared = resp.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > limit:
                    raise ToolError(too_big)
                with partial.open("wb") as out:
                    async for chunk in resp.aiter_bytes(_CHUNK):
                        size += len(chunk)
                        if size > limit:
                            raise ToolError(too_big)
                        out.write(chunk)
                content_type = resp.headers.get("content-type", "")
    return {"path": path, "bytes": size, "content_type": content_type}


# ------------------------------------------------------------------ http_request
_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")
_ENV_REF = re.compile(r"\$\{(\w+)\}|\$(\w+)")


class HttpResult(TypedDict):
    status: int
    headers: dict[str, str]  # as a JSON object
    json: Any  # the body, when it is JSON (and under 20 000 characters), else null
    text: str | None  # the body otherwise (capped at 20 000 characters), else null


def _json_object(text: str, what: str) -> dict[str, Any]:
    example = '{"Accept": "text/csv"}'
    try:
        value = _json.loads(text)
    except ValueError as exc:
        raise ToolError(f"{what} is not valid JSON: write it as a JSON object such as {example}") from exc
    if not isinstance(value, dict):
        raise ToolError(f"{what} must be a JSON object: write it such as {example}")
    return value


def _substitute_env(headers: dict[str, Any]) -> tuple[dict[str, str], set[str]]:
    """Header values with ``$NAME`` and ``${NAME}`` replaced from the environment, and the names of the
    headers that were changed. Each value used (other than that of an ordinary variable such as
    ``HOME``, see runlog.register_env_secret) is registered as a secret, so it never reaches the run
    record. A value with a control character (a trailing newline, say) is refused: it could inject
    headers, and the HTTP library would put it in its error message."""
    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        value = os.environ.get(name)
        if value is None:
            raise ToolError(f"environment variable {name} is not set: set it before the run, "
                            f"or remove ${name} from the header")
        if any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ToolError(f"environment variable {name} holds a control character (a newline, "
                            "say): remove it, e.g. strip the trailing newline of a key read from a file")
        register_env_secret(name, value)
        return value

    out, changed = {}, set()
    for key, value in headers.items():
        new = _ENV_REF.sub(replace, str(value))
        out[str(key)] = new
        if new != str(value):
            changed.add(str(key).lower())
    return out, changed


_REDIRECTS = (301, 302, 303, 307, 308)
_MAX_REDIRECTS = 10


def _origin(url: Any) -> tuple[str, str, int | None]:
    return url.scheme, url.host, url.port or {"http": 80, "https": 443}.get(url.scheme)


async def _send_following(client: Any, method: str, url: str, headers: dict[str, str],
                          secret_names: set[str], kwargs: dict[str, Any]) -> Any:
    """Send a request and follow redirects by hand, so that headers filled from the environment are
    dropped when a redirect changes scheme, host or port (httpx would send them on)."""
    import httpx

    current = httpx.URL(url)
    for _ in range(_MAX_REDIRECTS + 1):
        resp = await client.request(method, current, headers=headers, **kwargs)
        location = resp.headers.get("location")
        if resp.status_code not in _REDIRECTS or not location:
            return resp
        target = current.join(location)
        if _origin(target) != _origin(current):
            headers = {k: v for k, v in headers.items()
                       if k.lower() not in secret_names and k.lower() != "authorization"}
        if resp.status_code == 303 or (resp.status_code in (301, 302) and method == "POST"):
            method, kwargs = "GET", {}
        current = target
    raise ToolError(f"too many redirects (over {_MAX_REDIRECTS}): check the URL")


async def http_request(method: str, url: str, headers: str | None = None, json: str | None = None,
                       body: str | None = None, *, context: ToolContext) -> HttpResult:
    """Send an HTTP request and return ``{status, headers, json, text}``. ``headers`` and ``json`` are
    JSON text (an object, and any JSON value). A header value may contain ``$NAME``, replaced by the
    environment variable NAME (an API key, say); the value is hidden in logs, in the response and in
    error messages, and is not sent on when a redirect leads to another scheme, host or port. Give
    only one of ``json`` (sent as JSON) and ``body`` (sent as is). A 4xx or 5xx status is returned, not
    raised. The body comes back as ``json`` when it is JSON of under 20 000 characters, else as
    ``text``."""
    url = _check_url(url)
    method = method.upper()
    if method not in _METHODS:
        raise ToolError(f"unknown method '{method}': use one of {', '.join(_METHODS)}")
    if json is not None and body is not None:
        raise ToolError("give only one of json and body: json is sent as JSON, body as is")
    sent_headers, secret_names = (_substitute_env(_json_object(headers, "headers"))
                                  if headers is not None else ({}, set()))
    kwargs: dict[str, Any] = {}
    if json is not None:
        try:
            kwargs["json"] = _json.loads(json)
        except ValueError as exc:
            raise ToolError("json is not valid JSON: write the request body as JSON text") from exc
    elif body is not None:
        kwargs["content"] = body.encode()
    try:
        async with _network(context, "request", follow=not secret_names, guard=False) as client:
            if secret_names:
                resp = await _send_following(client, method, url, sent_headers, secret_names, kwargs)
            else:
                resp = await client.request(method, url, headers=sent_headers, **kwargs)
    except ToolError as exc:  # the HTTP library may quote a header value in its message
        raise ToolError(redact(str(exc), secrets_in_environment())) from None
    result: HttpResult = {"status": resp.status_code, "headers": dict(resp.headers), "json": None,
                          "text": None}
    text = resp.text
    if "json" in resp.headers.get("content-type", "") and len(text) <= MAX_OUTPUT_CHARS:
        try:
            result["json"] = _json.loads(text)
        except ValueError:
            pass
    if result["json"] is None:
        result["text"] = _truncate(text)
    return redact(result, secrets_in_environment())  # a server may echo a header back


# ------------------------------------------------------------------ browser
_BROWSER_ACTIONS = ("open", "click", "type", "text", "screenshot")
_NO_BROWSER = ("the browser is not installed: run `playwright install chromium` "
               "(the Python package comes with py-orc[browser])")


class BrowserResult(TypedDict):
    url: str
    title: str
    text: str | None  # the page's text (or the selector's), for action text
    screenshot: str | None  # the PNG's workspace path, for action screenshot


async def _launch(context: ToolContext, pw_api: Any) -> None:
    playwright = await pw_api.async_playwright().start()
    try:
        browser = await playwright.chromium.launch()
    except pw_api.Error as exc:
        await playwright.stop()
        if "playwright install" in str(exc) or "Executable doesn't exist" in str(exc):
            raise ToolError(_NO_BROWSER) from exc
        raise ToolError(f"the browser did not start: {str(exc).splitlines()[0]}: "
                        "run `playwright install chromium`") from exc
    except BaseException:
        await playwright.stop()
        raise
    # service workers could fetch outside the routes below
    page = await (await browser.new_context(service_workers="block")).new_page()
    page.set_default_timeout(context.fetch_timeout * 1000)

    async def guard(route: Any) -> None:
        """Abort any request (page loads, clicks, scripts, sub-resources) to a refused address."""
        parts = urllib.parse.urlsplit(route.request.url)
        if parts.scheme in ("http", "https", "ws", "wss"):
            try:
                await _refuse_metadata_host(parts.hostname or "")
            except ToolError:
                await route.abort("blockedbyclient")
                return
        await route.continue_()

    await page.context.route("**/*", guard)
    context.browser.update(playwright=playwright, browser=browser, page=page)


async def _check_frames(page: Any) -> None:
    """Refuse when the page or any of its frames is at a refused address."""
    for frame_url in [page.url, *(f.url for f in page.frames)]:
        parts = urllib.parse.urlsplit(frame_url)
        if parts.scheme in ("http", "https"):
            await _refuse_metadata_host(parts.hostname or "")


async def _settle(page: Any, pw_api: Any, context: ToolContext) -> None:
    """Wait for the page's network activity to calm down, but never fail or wait long for it."""
    with contextlib.suppress(pw_api.Error):
        await page.wait_for_load_state("networkidle", timeout=min(context.fetch_timeout, 5) * 1000)


async def browser(action: str, url: str | None = None, selector: str | None = None,
                  text: str | None = None, output: str | None = None, *,
                  context: ToolContext) -> BrowserResult:
    """Drive one real (headless Chromium) browser that stays open for the whole run, so pages that
    build their content with JavaScript can be read. ``action`` is ``open`` (go to ``url``), ``click``
    (the CSS ``selector``), ``type`` (``text`` into the field ``selector``), ``text`` (the page's
    visible text, or the ``selector``'s; capped at 20 000 characters) or ``screenshot`` (a PNG saved to
    ``output``, a ``.png`` file name). A ``url`` given with any action opens that page first. Returns
    the page's ``url`` and ``title`` after the action. Needs the ``browser`` extra and
    `playwright install chromium`."""
    if action not in _BROWSER_ACTIONS:
        raise ToolError(f"unknown action '{action}': use one of {', '.join(_BROWSER_ACTIONS)}")
    if url is not None:
        url = _check_url(url)
        await _refuse_metadata_host(urllib.parse.urlsplit(url).hostname or "")
    needs = {"open": ("url", url), "click": ("selector", selector), "type": ("selector", selector),
             "screenshot": ("output", output)}
    if action in needs and needs[action][1] is None:
        raise ToolError(f"action {action} needs {needs[action][0]}: pass it")
    if action == "type" and text is None:
        raise ToolError("action type needs text: pass the text to type")
    if action == "screenshot" and Path(output or "").suffix.lower() != ".png":
        raise ToolError(f"output '{output}' must be a .png file name: name the screenshot like shot.png")
    shot = _named_output(context, output) if output is not None and action == "screenshot" else None
    pw_api = lazy_import("playwright.async_api", "browser", "driving a browser")
    async with context.browser_lock:
        if not context.browser and url is None:
            raise ToolError(f"no page is open: give url (or use action open) before {action}")
        if not context.browser:
            await _launch(context, pw_api)
        page = context.browser["page"]
        try:
            if url is not None:
                await page.goto(url, wait_until="load")
                await _settle(page, pw_api, context)
            if action == "click":
                await page.click(selector)
                await _settle(page, pw_api, context)
            elif action == "type":
                await page.fill(selector, text)
            await _check_frames(page)  # before reading anything: a redirect is not routed again
            result_text = None
            if action == "text":
                locator = page.locator(selector) if selector else page.locator("body")
                result_text = _truncate(await locator.first.inner_text())
            png = await page.screenshot() if shot is not None else None  # in memory until checked
            result = {"url": page.url, "title": await page.title(), "text": result_text,
                      "screenshot": output if shot is not None else None}
            await _check_frames(page)  # and again after: the page may have navigated while it was read
            if shot is not None:  # only now is a file (perhaps one already there) written
                with part_file(shot) as partial:
                    partial.write_bytes(png)
            return result
        except pw_api.Error as exc:
            what = f" on '{selector}'" if selector and action in ("click", "type", "text") else ""
            raise ToolError(f"browser {action}{what} failed: {str(exc).splitlines()[0]}: check the "
                            "selector against the page (action text shows it) and the URL") from exc


# ------------------------------------------------------------------ weather
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_CANDIDATES = 30  # places of the name to choose among by the region after the comma
_WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog",
        48: "rime fog", 51: "light drizzle", 53: "drizzle", 55: "dense drizzle",
        56: "freezing drizzle", 57: "dense freezing drizzle", 61: "light rain", 63: "rain",
        65: "heavy rain", 66: "freezing rain", 67: "heavy freezing rain", 71: "light snow",
        73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light rain showers", 81: "rain showers",
        82: "violent rain showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
        96: "thunderstorm with hail", 99: "thunderstorm with heavy hail"}


class WeatherDay(TypedDict):
    date: str
    high_c: float
    low_c: float
    precip_probability: float | None  # percent; null when the forecast has none
    precip_mm: float
    summary: str


class WeatherResult(TypedDict):
    place: str
    latitude: float
    longitude: float
    days: list[WeatherDay]


_US_STATES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california",
    "co": "colorado", "ct": "connecticut", "de": "delaware", "dc": "district of columbia",
    "fl": "florida", "ga": "georgia", "hi": "hawaii", "id": "idaho", "il": "illinois", "in": "indiana",
    "ia": "iowa", "ks": "kansas", "ky": "kentucky", "la": "louisiana", "me": "maine", "md": "maryland",
    "ma": "massachusetts", "mi": "michigan", "mn": "minnesota", "ms": "mississippi", "mo": "missouri",
    "mt": "montana", "ne": "nebraska", "nv": "nevada", "nh": "new hampshire", "nj": "new jersey",
    "nm": "new mexico", "ny": "new york", "nc": "north carolina", "nd": "north dakota", "oh": "ohio",
    "ok": "oklahoma", "or": "oregon", "pa": "pennsylvania", "ri": "rhode island",
    "sc": "south carolina", "sd": "south dakota", "tn": "tennessee", "tx": "texas", "ut": "utah",
    "vt": "vermont", "va": "virginia", "wa": "washington", "wv": "west virginia", "wi": "wisconsin",
    "wy": "wyoming", "pr": "puerto rico"}


# Common ways to write a country after a comma, as the geocoder's country code.
_COUNTRY_ALIASES = {"uk": "gb", "great britain": "gb", "britain": "gb", "usa": "us", "america": "us",
                    "united states of america": "us"}


def _qualifier(part: str) -> str:
    """``part`` (the text after a comma) lower case, with a country's common spelling (``U.K.``,
    ``USA``, ``Great Britain``) turned into its two-letter code and dots dropped from abbreviations."""
    text = " ".join(part.lower().split())
    bare = text.replace(".", "")
    return _COUNTRY_ALIASES.get(bare, bare if len(bare) == 2 else text)


def _place_label(spot: dict[str, Any]) -> str:
    return ", ".join(str(spot[k]) for k in ("name", "admin1", "country") if spot.get(k))


def _fits(candidate: dict[str, Any], qualifier: str) -> bool:
    """Whether ``qualifier`` (a part after the comma, lower case) names the candidate's region or
    country: its name or the start of it (``Île-de-France`` for ``Île-de-France Region``), a country
    code, or a US state's abbreviation."""
    names = [str(candidate.get(k) or "").lower() for k in ("admin1", "admin2", "country")]
    code = str(candidate.get("country_code") or "").lower()
    if code == "us" and _US_STATES.get(qualifier) == names[0]:
        return True
    return (qualifier == code
            or any(name == qualifier or name.startswith(qualifier + " ") for name in names if name))


def _best_match(place: str, candidates: list[dict[str, Any]], qualifiers: list[str]) -> dict[str, Any]:
    """The first (best-known) candidate that every part after the comma in ``place`` fits; a
    ToolError listing the candidates when none does."""
    for candidate in candidates:
        if all(_fits(candidate, q) for q in qualifiers):
            return candidate
    known = "; ".join(dict.fromkeys(_place_label(c) for c in candidates[:10]))
    raise ToolError(f"no place called '{place}' was found (places of that name: {known}): give one of "
                    "these regions or countries after the comma")


async def weather(place: str, days: int = 3, *, context: ToolContext) -> WeatherResult:
    """Daily weather forecast for a place (Open-Meteo, no key needed): ``place`` is a name such as
    ``Boston, MA`` or ``Paris, France``; ``days`` is 1 to 16 (default 3). Temperatures are in degrees
    Celsius, precipitation in mm and its probability in percent.

    What follows a comma (a region, a US state or its abbreviation, a country, its code or a
    common spelling such as UK or USA) picks the place among those of that name; without it, the
    best-known one is taken. A region that fits none of them is an error that lists them.

    Unreliable: the free service now and then stalls, and the call then fails with a timeout. Call
    again once; if that fails too, report that the forecast is unavailable. Never make one up."""
    if not 1 <= days <= 16:
        raise ToolError("days must be between 1 and 16: the forecast covers at most 16 days")
    name, *rest = (part.strip() for part in place.split(","))
    qualifiers = [_qualifier(part) for part in rest if part.strip()]
    found = (await _get_json(context, GEOCODING_URL, "place lookup", name=name, count=GEOCODING_CANDIDATES,
                             language="en")).get("results") or []
    if not found:
        raise ToolError(f"no place called '{place}' was found: try the city name alone, "
                        "or add the country")
    spot = _best_match(place, found, qualifiers)
    daily = (await _get_json(
        context, FORECAST_URL, "forecast", latitude=spot["latitude"], longitude=spot["longitude"],
        timezone="auto", forecast_days=days,
        daily="temperature_2m_max,temperature_2m_min,precipitation_probability_max,"
              "precipitation_sum,weather_code"))["daily"]
    rows: list[WeatherDay] = [
        {"date": date, "high_c": daily["temperature_2m_max"][i], "low_c": daily["temperature_2m_min"][i],
         "precip_probability": daily["precipitation_probability_max"][i],
         "precip_mm": daily["precipitation_sum"][i],
         "summary": _WMO.get(daily["weather_code"][i], f"weather code {daily['weather_code'][i]}")}
        for i, date in enumerate(daily["time"])]
    return {"place": _place_label(spot), "latitude": spot["latitude"], "longitude": spot["longitude"],
            "days": rows}


# ------------------------------------------------------------------ stock_quote
# Yahoo Finance's public chart endpoint: no key, unofficial and rate limited, prices may be delayed
STOCK_SOURCE = "Yahoo Finance (query1.finance.yahoo.com/v8/finance/chart)"


class StockQuoteResult(TypedDict):
    symbol: str
    price: float
    currency: str
    time: str  # of the price, ISO 8601 UTC
    source: str


async def stock_quote(symbol: str, *, context: ToolContext) -> StockQuoteResult:
    """Latest price of a stock, ETF or index (``AAPL``, ``MSFT``, ``^GSPC``) from Yahoo Finance's public
    data, no key needed. The price may be delayed by a few minutes.

    Unreliable: the data source is unofficial and rate limited, so a call can fail though the symbol
    is right. Call again once; if that fails too, report that the quote is unavailable. Never make
    a price up."""
    if not re.fullmatch(r"[A-Za-z0-9.^=\-]{1,20}", symbol):
        raise ToolError(f"'{symbol}' is not a ticker symbol: pass a symbol such as AAPL")
    async with _network(context, "quote") as client:
        resp = await client.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol.upper()}",
                                params={"range": "1d", "interval": "1d"})
    if resp.status_code == 404:
        raise ToolError(f"no quote for symbol '{symbol}': check the ticker (use the exchange suffix "
                        "for non-US stocks, e.g. SAP.DE)")
    if resp.status_code >= 400:
        raise ToolError(f"quote failed: HTTP {resp.status_code} from Yahoo Finance: {_IF_IT_FAILS}")
    try:
        meta = resp.json()["chart"]["result"][0]["meta"]
        price, moment = float(meta["regularMarketPrice"]), int(meta["regularMarketTime"])
    except (ValueError, KeyError, IndexError, TypeError):
        raise ToolError(f"no quote for symbol '{symbol}': check the ticker") from None
    when = datetime.datetime.fromtimestamp(moment, datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"symbol": str(meta.get("symbol", symbol.upper())), "price": price,
            "currency": str(meta.get("currency", "")), "time": when, "source": STOCK_SOURCE}


# ------------------------------------------------------------------ news_headlines
DEFAULT_FEEDS = [
    "https://feeds.bbci.co.uk/news/rss.xml",
    "https://feeds.npr.org/1001/rss.xml",
    "https://www.theguardian.com/world/rss",
]


class NewsItem(TypedDict):
    title: str
    link: str
    published: str  # ISO 8601 UTC, or "" when the feed gives no date
    source: str  # the feed's title


class NewsResult(TypedDict):
    items: list[NewsItem]


async def _read_feed(context: ToolContext, feed_url: str) -> list[tuple[float, NewsItem]]:
    feedparser = lazy_import("feedparser", "research", "reading RSS feeds")
    async with _network(context, "feed fetch") as client:
        resp = await client.get(feed_url)
    if resp.status_code >= 400:
        raise ToolError(f"feed {feed_url} failed: HTTP {resp.status_code}")
    parsed = await asyncio.to_thread(feedparser.parse, resp.content)
    if not parsed.entries:
        raise ToolError(f"feed {feed_url} has no entries: it is not an RSS or Atom feed")
    source = str(parsed.feed.get("title") or urllib.parse.urlsplit(feed_url).netloc)
    items = []
    for entry in parsed.entries:
        moved = entry.get("published_parsed") or entry.get("updated_parsed")
        stamp = datetime.datetime(*moved[:6], tzinfo=datetime.UTC) if moved else None
        items.append((stamp.timestamp() if stamp else 0.0, {
            "title": str(entry.get("title", "")).strip(), "link": str(entry.get("link", "")),
            "published": stamp.strftime("%Y-%m-%dT%H:%M:%SZ") if stamp else "", "source": source}))
    return items


async def news_headlines(feeds: list[str] | None = None, query: str | None = None, limit: int = 20, *,
                         context: ToolContext) -> NewsResult:
    """Latest headlines, newest first, from RSS or Atom feeds (default: BBC News, NPR and The Guardian's
    world news). ``query`` keeps only items whose title contains it (any case); ``limit`` is 1 to 100.
    A feed that fails is skipped as long as another one works."""
    if not 1 <= limit <= 100:
        raise ToolError("limit must be between 1 and 100: ask for fewer headlines")
    urls = [_check_url(feed_url) for feed_url in feeds or DEFAULT_FEEDS]
    outcomes = await asyncio.gather(*(_read_feed(context, u) for u in urls), return_exceptions=True)
    failures = [o for o in outcomes if isinstance(o, ToolError)]
    unexpected = [o for o in outcomes if isinstance(o, BaseException) and not isinstance(o, ToolError)]
    if unexpected:
        raise unexpected[0]
    if len(failures) == len(urls):
        raise ToolError(f"no feed could be read: {'; '.join(str(f) for f in failures)}")
    items = [pair for o in outcomes if not isinstance(o, BaseException) for pair in o]
    if query:
        items = [(t, i) for t, i in items if query.lower() in i["title"].lower()]
    items.sort(key=lambda pair: -pair[0])
    return {"items": [item for _, item in items[:limit]]}


# ------------------------------------------------------------------ wikipedia
class WikiResult(TypedDict):
    title: str | None
    url: str | None
    extract: str | None  # the page's introduction, for a title lookup (capped at 20 000 characters)
    results: list[dict[str, str]] | None  # [{title, url, description}], for a search


async def wikipedia(title: str | None = None, search: str | None = None, language: str = "en", *,
                    context: ToolContext) -> WikiResult:
    """Look up Wikipedia (MediaWiki API). Give exactly one of ``title`` (the page's whole introduction,
    before its first heading, as ``{title, url, extract}``) or ``search`` (up to 10 pages as
    ``{results: [{title, url, description}]}``). ``language`` is the Wikipedia's code (``en``, ``fr`` ...)."""
    if (title is None) == (search is None):
        raise ToolError("give exactly one of title and search: a page title to read, or words to find")
    if not re.fullmatch(r"[a-z]{2,3}(-[a-z]{2,8})?", language):
        raise ToolError(f"'{language}' is not a language code: use a Wikipedia code such as en or fr")
    host = f"https://{language}.wikipedia.org"
    if search is not None:
        data = await _get_json(context, f"{host}/w/rest.php/v1/search/page", "Wikipedia search",
                               q=search, limit=10)
        pages = [{"title": p["title"], "url": f"{host}/wiki/{urllib.parse.quote(p['key'])}",
                  "description": p.get("description") or ""} for p in data.get("pages", [])]
        return {"title": None, "url": None, "extract": None, "results": pages}
    data = await _get_json(context, f"{host}/w/api.php", "Wikipedia lookup", action="query",
                           prop="extracts|info", exintro=1, explaintext=1, redirects=1, inprop="url",
                           format="json", formatversion=2, titles=title)
    page = (data.get("query", {}).get("pages") or [{"missing": True}])[0]
    if page.get("missing") or page.get("invalid"):
        raise ToolError(f"no page titled '{title}' on the {language} Wikipedia: use search to find "
                        "the exact title")
    return {"title": page["title"], "extract": _truncate(page.get("extract", "")),
            "url": page["fullurl"], "results": None}


TOOLS = [tool_from_function(fn.__name__, fn) for fn in (
    web_search, web_fetch, download_file, http_request, browser, weather, stock_quote, news_headlines,
    wikipedia)]


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "browser": ("browser",),
    "web_fetch": ("documents",),
    "news_headlines": ("research",),
}
