"""Web and API tools, run for real: public services (marked network), a local HTTP server and a real
Chromium (skipped when playwright or its browser is not installed)."""

import asyncio
import http.server
import json
import threading
import time

import pytest

from orchestrator import load_pipeline, run
from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError

NEW_TOOLS = ["download_file", "http_request", "browser", "weather", "stock_quote", "news_headlines",
             "wikipedia"]


async def call(ctx, tool, **args):
    return await BUILTIN_TOOLS[tool].fn(ctx, **args)


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(tmp_path)


def _gzip_bomb() -> bytes:
    import gzip
    import io

    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=9) as f:
        block = b"\0" * 1_000_000
        for _ in range(200):
            f.write(block)
    return buffer.getvalue()


GZIP_BOMB = _gzip_bomb()


class _Echo(http.server.BaseHTTPRequestHandler):
    """Answers every request with the method, path, headers and body it received as JSON, and serves
    /big (3 MB, no Content-Length), /huge (40 MB, no Content-Length), /to-metadata (a redirect to the
    cloud metadata address), /sized (3 MB with Content-Length) and /page (HTML that builds its
    text with JavaScript)."""

    def log_message(self, *args):
        pass

    def _send(self, body: bytes, content_type: str, length: bool = True):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        if length:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle(self):
        size = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(size).decode() if size else ""
        if self.path == "/big":
            return self._send(b"x" * 3_000_000, "application/octet-stream", length=False)
        if self.path == "/huge":  # 40 MB, no Content-Length
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            try:
                for _ in range(40):
                    self.wfile.write(b"y" * 1_000_000)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return None
        if self.path == "/gzip-bomb":  # a 200 KB gzip body that inflates to 200 MB
            type(self).seen_encoding = self.headers.get("Accept-Encoding")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(GZIP_BOMB)))
            self.end_headers()
            try:
                self.wfile.write(GZIP_BOMB)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return None
        if self.path == "/script-fetches-metadata":
            html = ("<html><head><title>waiting</title></head><body><script>"
                    "fetch('http://169.254.169.254/latest/meta-data/')"
                    ".then(() => document.title = 'reached', () => document.title = 'blocked')"
                    "</script></body></html>")
            return self._send(html.encode(), "text/html")
        if self.path == "/sw.js":
            return self._send(b"self.addEventListener('fetch', () => {});", "text/javascript")
        if self.path == "/registers-a-service-worker":
            html = ("<html><head><title>waiting</title></head><body><script>"
                    "navigator.serviceWorker.register('/sw.js');"
                    "navigator.serviceWorker.ready.then(() => document.title = 'active')"
                    "</script></body></html>")
            return self._send(html.encode(), "text/html")
        if self.path == "/to-metadata":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if self.path.startswith("/to-ipv6-loopback?port="):  # see the browser redirect test
            self.send_response(302)
            self.send_header("Location", f"http://[::1]:{self.path.split('=')[1]}/page")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if self.path == "/sized":
            return self._send(b"x" * 3_000_000, "application/octet-stream")
        if self.path == "/page":
            html = ("<html><head><title>JS page</title></head><body><p id=a>static</p>"
                    "<button id=b onclick=\"document.getElementById('a').textContent='clicked'\">go</button>"
                    "<input id=i oninput=\"document.getElementById('a').textContent=this.value\">"
                    "<script>document.body.appendChild(Object.assign(document.createElement('h1'),"
                    "{textContent:'Built by JavaScript'}))</script></body></html>")
            return self._send(html.encode(), "text/html")
        reply = {"method": self.command, "path": self.path, "headers": dict(self.headers), "body": body}
        self._send(json.dumps(reply).encode(), "application/json")

    do_GET = do_POST = do_PUT = do_DELETE = _handle


@pytest.fixture(scope="module")
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Echo)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def test_tools_are_registered_and_http_request_is_a_code_tool():
    for name in NEW_TOOLS:
        assert name in BUILTIN_TOOLS, name
    assert "http_request" in CODE_TOOLS
    assert CODE_TOOLS.isdisjoint(set(NEW_TOOLS) - {"http_request"})
    assert BUILTIN_TOOLS["web_fetch"].parameters["properties"]["format"]["type"] == ["string", "null"]


# ------------------------------------------------------------------ web_fetch
def test_web_fetch_formats(ctx, server):
    text = asyncio.run(call(ctx, "web_fetch", url=f"{server}/page"))
    html = asyncio.run(call(ctx, "web_fetch", url=f"{server}/page", format="html"))
    md = asyncio.run(call(ctx, "web_fetch", url=f"{server}/page", format="markdown"))
    print(text, html, md, sep="\n")
    assert text["title"] == "JS page" and "static" in text["text"] and "<p" not in text["text"]
    assert "<p id=a>static</p>" in html["text"]
    assert "static" in md["text"] and "<p" not in md["text"] and "script" not in md["text"].lower()


def test_web_fetch_rejects_an_unknown_format(ctx, server):
    with pytest.raises(ToolError, match="format"):
        asyncio.run(call(ctx, "web_fetch", url=f"{server}/page", format="pdf"))


def test_web_fetch_stops_reading_a_huge_body_at_its_byte_cap(ctx, server):
    from orchestrator.tools.web import WEB_FETCH_BYTES

    began = time.monotonic()
    result = asyncio.run(call(ctx, "web_fetch", url=f"{server}/huge"))
    print(result["text"][-300:], time.monotonic() - began)
    assert WEB_FETCH_BYTES < 40_000_000
    assert result["status"] == 200 and result["text"].startswith("yyyy")
    assert f"cut at {WEB_FETCH_BYTES:,} bytes" in result["text"][-200:]
    small = asyncio.run(call(ctx, "web_fetch", url=f"{server}/big"))
    assert "cut at" not in small["text"]


@pytest.mark.parametrize("tool, args", [
    ("web_fetch", {}),
    ("download_file", {"path": "x.bin"}),
])
@pytest.mark.parametrize("url", [
    "http://169.254.169.254/latest/meta-data/",
    "http://[fd00:ec2::254]/latest/meta-data/",
    "http://metadata.google.internal/computeMetadata/v1/",
    "http://[::ffff:169.254.169.254]/",
])
def test_web_tools_refuse_link_local_and_cloud_metadata_addresses(ctx, tool, args, url):
    began = time.monotonic()
    with pytest.raises(ToolError, match="link-local or cloud-metadata address"):
        asyncio.run(call(ctx, tool, url=url, **args))
    assert time.monotonic() - began < 5  # refused before any connection is tried


def test_web_fetch_refuses_a_redirect_to_the_metadata_address(ctx, server):
    with pytest.raises(ToolError, match="link-local or cloud-metadata address"):
        asyncio.run(call(ctx, "web_fetch", url=f"{server}/to-metadata"))
    # localhost stays reachable (only link-local and metadata addresses are refused)
    assert asyncio.run(call(ctx, "web_fetch", url=f"{server}/x"))["status"] == 200


@pytest.mark.parametrize("url, message", [
    ("http://example.com\\@169.254.169.254/", "backslashes"),
    ("http://example.com /x", "spaces"),
    ("http://example.com/\x00", "control characters"),
    ("http://example.com/\n", "control characters"),
    ("http://user:pw@example.com/", "user name or password"),
    ("http://169.254.169.254@example.com/", "user name or password"),
    ("http:///nohost", "no host"),
])
def test_urls_that_parsers_could_read_two_ways_are_refused(ctx, url, message):
    for tool, args in (("web_fetch", {}), ("download_file", {"path": "x.bin"})):
        with pytest.raises(ToolError, match=message):
            asyncio.run(call(ctx, tool, url=url, **args))


def test_clients_get_the_url_rebuilt_from_its_checked_parts():
    from orchestrator.tools.web import _check_url

    assert _check_url("http://Example.COM:8080/a/b?q=1&r=2#frag") == "http://example.com:8080/a/b?q=1&r=2#frag"
    assert _check_url("https://[::1]:9/x") == "https://[::1]:9/x"


@pytest.mark.parametrize("url", [
    "http://100.100.100.200/latest/meta-data/",  # Alibaba Cloud
    "http://192.0.0.192/opc/v2/instance/",  # Oracle Cloud
    "http://[fd20:ce::254]/computeMetadata/v1/",  # GCP over IPv6
    "http://[64:ff9b::a9fe:a9fe]/",  # NAT64 of 169.254.169.254
    "http://[2002:a9fe:a9fe::]/",  # 6to4 of 169.254.169.254
    "http://[::a9fe:a9fe]/",  # IPv4-compatible 169.254.169.254
])
def test_metadata_addresses_of_other_clouds_and_embedded_ipv4_are_refused(ctx, url):
    with pytest.raises(ToolError, match="link-local or cloud-metadata address"):
        asyncio.run(call(ctx, "web_fetch", url=url))


def test_a_host_that_does_not_resolve_is_refused(ctx):
    with pytest.raises(ToolError, match="cannot look up the host no-such-host.invalid"):
        asyncio.run(call(ctx, "web_fetch", url="http://no-such-host.invalid/"))


def test_web_fetch_byte_cap_bounds_the_decoded_size_of_a_gzip_bomb(ctx, server):
    import tracemalloc

    from orchestrator.tools.web import WEB_FETCH_BYTES

    tracemalloc.start()
    try:
        result = asyncio.run(call(ctx, "web_fetch", url=f"{server}/gzip-bomb"))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(f"bomb {len(GZIP_BOMB)} bytes, peak {peak / 1e6:.1f} MB", result["text"][-120:])
    assert _Echo.seen_encoding == "identity"
    assert f"cut at {WEB_FETCH_BYTES:,} bytes" in result["text"]
    assert peak < 4 * WEB_FETCH_BYTES  # the 200 MB the body inflates to is never held


def test_browser_aborts_a_script_request_to_the_metadata_address(ctx, server):
    _playwright_or_skip()

    async def scenario():
        try:
            await call(ctx, "browser", action="open", url=f"{server}/script-fetches-metadata")
            for _ in range(50):
                title = (await call(ctx, "browser", action="text"))["title"]
                if title != "waiting":
                    return title
                await asyncio.sleep(0.1)
            return title
        finally:
            await ctx.close()

    assert asyncio.run(scenario()) == "blocked"


def test_browser_refuses_content_after_a_redirect_to_a_refused_address(tmp_path, server, monkeypatch):
    """Playwright does not route a redirect again, so the page's final address is checked before its
    content is read. The redirect goes to a page really served at [::1] (the metadata address cannot be
    served in a test), with ::1 refused for the test; the first address, 127.0.0.1, is allowed."""
    import ipaddress
    import socket

    from orchestrator.tools import web

    _playwright_or_skip()

    class _V6(http.server.ThreadingHTTPServer):
        address_family = socket.AF_INET6

    v6 = _V6(("::1", 0), _Echo)
    threading.Thread(target=v6.serve_forever, daemon=True).start()
    ctx = ToolContext(tmp_path, fetch_timeout=10)

    async def scenario(url):
        try:
            return await call(ctx, "browser", action="text", url=url)
        finally:
            await ctx.close()

    try:
        url = f"{server}/to-ipv6-loopback?port={v6.server_port}"
        reached = asyncio.run(scenario(url))  # not refused yet: the redirect is followed
        assert reached["url"].startswith("http://[::1]:") and "Built by JavaScript" in reached["text"]
        monkeypatch.setattr(web, "_BLOCKED_NETWORKS", [*web._BLOCKED_NETWORKS,
                                                       ipaddress.ip_network("::1/128")])
        with pytest.raises(ToolError) as exc:
            asyncio.run(scenario(url))
    finally:
        v6.shutdown()
        v6.server_close()
    print(exc.value)
    assert str(exc.value).startswith("::1 is a link-local or cloud-metadata address")


class _Unlocks(http.server.BaseHTTPRequestHandler):
    """For the screenshot test, on 127.0.0.1. /start is a page with a field: when a screenshot hides
    the field's caret (Playwright sets its style), the page adds a frame that is redirected to the
    [::1] server and starts loading a font that /held-font keeps back until /release is asked for.
    The screenshot waits for that font, so the frame is at [::1] by the time it is taken."""

    v6_port = 0
    seen: list
    released: threading.Event

    def log_message(self, *args):
        pass

    def _reply(self, status: int, body: bytes = b"", content_type: str = "text/html", **headers):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        type(self).seen.append(self.path)
        if self.path == "/start":
            return self._reply(200, (
                b"<html><head><title>start</title></head><body><input id=i>"
                b"<script>const i = document.getElementById('i');"
                b"new MutationObserver((_, observer) => { observer.disconnect();"
                b" const face = new FontFace('held', 'url(/held-font)'); document.fonts.add(face);"
                b" face.load().catch(() => {});"
                b" document.body.appendChild(Object.assign(document.createElement('iframe'),"
                b" {src: '/to-v6'})); }).observe(i, {attributes: true, attributeFilter: ['style']});"
                b"</script></body></html>"))
        if self.path == "/to-v6":
            return self._reply(302, Location=f"http://[::1]:{self.v6_port}/framed")
        if self.path == "/held-font":
            type(self).released.wait(15)
            return self._reply(200, b"not really a font", "font/woff2")
        if self.path == "/release":
            type(self).released.set()
            return self._reply(200, b"ok", "text/plain")
        return self._reply(404)


class _Framed(http.server.BaseHTTPRequestHandler):
    """On [::1]: a page that, once it runs, asks the 127.0.0.1 server to let the font through."""

    v4_port = 0

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = (f"<html><body>framed<script>fetch('http://127.0.0.1:{self.v4_port}/release',"
                "{mode: 'no-cors'})</script></body></html>").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_a_refused_screenshot_leaves_an_existing_file_as_it_was(tmp_path, server, monkeypatch):
    """The page passes the check before the screenshot and is refused only by the check after it (a
    frame redirected to [::1], blocked here, arrives while the screenshot is taken): the screenshot
    is held in memory and written only once every check has passed, so the file already there is
    left as it was and no other file is left behind."""
    import ipaddress
    import socket

    from orchestrator.tools import web

    _playwright_or_skip()

    class _V6(http.server.ThreadingHTTPServer):
        address_family = socket.AF_INET6

    v4_handler = type("Unlocks", (_Unlocks,), {"seen": [], "released": threading.Event()})
    v4 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), v4_handler)
    v6_handler = type("Framed", (_Framed,), {"v4_port": v4.server_port})
    v6 = _V6(("::1", 0), v6_handler)
    v4_handler.v6_port = v6.server_port
    for srv in (v4, v6):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    ctx = ToolContext(tmp_path, fetch_timeout=10)
    (tmp_path / "shot.png").write_bytes(b"an older screenshot")

    async def scenario(url):
        try:
            return await call(ctx, "browser", action="screenshot", url=url, output="shot.png")
        finally:
            await ctx.close()

    monkeypatch.setattr(web, "_BLOCKED_NETWORKS", [*web._BLOCKED_NETWORKS, ipaddress.ip_network("::1/128")])
    try:
        with pytest.raises(ToolError, match=r"^::1 is a link-local or cloud-metadata address") as refused:
            asyncio.run(scenario(f"http://127.0.0.1:{v4.server_port}/start"))
        print(refused.value, v4_handler.seen, sep="\n")
        assert v4_handler.seen[:1] == ["/start"] and "/held-font" in v4_handler.seen, \
            "the screenshot was being taken, so the check before it had passed"
        assert v4_handler.released.is_set(), "the [::1] frame was loaded before the screenshot was taken"
        assert (tmp_path / "shot.png").read_bytes() == b"an older screenshot"
        assert [p.name for p in tmp_path.iterdir()] == ["shot.png"], "no part file is left behind"
        written = asyncio.run(scenario(f"{server}/page"))
    finally:
        for srv in (v4, v6):
            srv.shutdown()
            srv.server_close()
    print(written)
    assert written["screenshot"] == "shot.png"
    assert (tmp_path / "shot.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_the_address_actually_connected_to_is_checked(ctx, server, monkeypatch):
    """The name passes the check (192.0.2.1, a documentation address), but the connection goes to
    127.0.0.1 (here through a proxy, as DNS rebinding would send it): with 127.0.0.0/8 blocked for the
    test, the answer is refused before its body is read."""
    import ipaddress

    from orchestrator.tools import web

    monkeypatch.setenv("HTTP_PROXY", server)  # the echo server answers the proxied request
    monkeypatch.setenv("NO_PROXY", "")
    assert asyncio.run(call(ctx, "web_fetch", url="http://192.0.2.1/x"))["status"] == 200  # reached
    monkeypatch.setattr(web, "_BLOCKED_NETWORKS", [*web._BLOCKED_NETWORKS,
                                                   ipaddress.ip_network("127.0.0.0/8")])
    with pytest.raises(ToolError, match="192.0.2.1 is a link-local or cloud-metadata address"):
        asyncio.run(call(ctx, "web_fetch", url="http://192.0.2.1/x"))


def test_browser_blocks_service_workers(ctx, server):
    """A blocked worker never becomes active (with workers allowed, Chromium activates this one within
    a second and the page's title turns to 'active'), so after 3 s the page is still waiting."""
    _playwright_or_skip()

    async def scenario():
        try:
            await call(ctx, "browser", action="open", url=f"{server}/registers-a-service-worker")
            await asyncio.sleep(3)
            return (await call(ctx, "browser", action="text"))["title"]
        finally:
            await ctx.close()

    assert asyncio.run(scenario()) == "waiting"


def test_browser_screenshot_must_be_a_png(ctx, server):
    """Checked before the browser starts, so it holds without playwright installed."""
    (ctx.workspace / "notes.txt").write_text("keep me")
    with pytest.raises(ToolError, match="must be a .png file name"):
        asyncio.run(call(ctx, "browser", action="screenshot", url=f"{server}/page", output="notes.txt"))
    assert (ctx.workspace / "notes.txt").read_text() == "keep me"


def test_browser_refuses_the_metadata_address(ctx):
    with pytest.raises(ToolError, match="link-local or cloud-metadata address"):
        asyncio.run(call(ctx, "browser", action="open", url="http://169.254.169.254/"))


# ------------------------------------------------------------------ download_file
def test_download_file_streams_to_the_workspace(ctx, server):
    result = asyncio.run(call(ctx, "download_file", url=f"{server}/sized", path="dl/big.bin", max_mb=10))
    print(result)
    assert result == {"path": "dl/big.bin", "bytes": 3_000_000, "content_type": "application/octet-stream"}
    assert (ctx.workspace / "dl/big.bin").stat().st_size == 3_000_000


@pytest.mark.parametrize("route", ["/big", "/sized"])
def test_download_file_cap_aborts_and_leaves_no_file(ctx, server, route):
    with pytest.raises(ToolError, match="max_mb"):
        asyncio.run(call(ctx, "download_file", url=f"{server}{route}", path="big.bin", max_mb=1))
    assert list(ctx.workspace.iterdir()) == [], "neither the file nor a partial file may be left"


def test_download_file_refuses_a_path_outside_the_workspace(ctx, server):
    with pytest.raises(ToolError, match="outside the workspace"):
        asyncio.run(call(ctx, "download_file", url=f"{server}/sized", path="../x.bin"))


@pytest.mark.network
def test_download_file_arxiv_pdf(ctx):
    result = asyncio.run(call(ctx, "download_file", url="https://arxiv.org/pdf/1706.03762", path="a.pdf"))
    print(result)
    assert result["bytes"] > 100_000 and "pdf" in result["content_type"]
    assert (ctx.workspace / "a.pdf").read_bytes()[:5] == b"%PDF-"


@pytest.mark.network
def test_download_file_cap_on_a_real_larger_file(ctx):
    with pytest.raises(ToolError, match="max_mb"):
        asyncio.run(call(ctx, "download_file", url="https://arxiv.org/pdf/1706.03762", path="a.pdf",
                         max_mb=0.05))
    assert not (ctx.workspace / "a.pdf").exists()


# ------------------------------------------------------------------ http_request
def test_http_request_local_roundtrip(ctx, server):
    result = asyncio.run(call(ctx, "http_request", method="post", url=f"{server}/x?a=1",
                              headers='{"X-Mine": "yes"}', json='{"k": [1, 2]}'))
    print(result)
    assert result["status"] == 200
    assert result["json"]["method"] == "POST" and json.loads(result["json"]["body"]) == {"k": [1, 2]}
    assert result["json"]["headers"]["X-Mine"] == "yes"
    assert result["json"]["headers"]["Content-Type"] == "application/json"
    assert result["text"] is None


def test_http_request_plain_body_returns_text(ctx, server):
    result = asyncio.run(call(ctx, "http_request", method="PUT", url=f"{server}/x", body="hello"))
    assert result["json"]["body"] == "hello"
    page = asyncio.run(call(ctx, "http_request", method="GET", url=f"{server}/page"))
    assert "Built by JavaScript" in page["text"] and page["json"] is None


def test_http_request_substitutes_env_and_redacts_the_echo(ctx, server, monkeypatch):
    monkeypatch.setenv("WEBTEST_CREDENTIAL", "s3cret-value-12345")
    result = asyncio.run(call(ctx, "http_request", method="GET", url=f"{server}/x",
                              headers='{"Authorization": "Bearer $WEBTEST_CREDENTIAL"}'))
    print(result)
    assert "s3cret-value-12345" not in json.dumps(result), "the server echoed it; it must not reach the model"
    assert result["json"]["headers"]["Authorization"] == "Bearer [redacted:WEBTEST_CREDENTIAL]"


@pytest.mark.parametrize("name, value", [("HOME", "/home/folder-of-the-test"), ("USER", "user-of-the-test"),
                                         ("LC_TIME", "en_GB.UTF-8"), ("LC_MESSAGES", "de_DE.UTF-8")])
def test_http_request_does_not_hide_ordinary_variables(ctx, server, monkeypatch, name, value):
    """$HOME, $USER and the LC_* locale variables are not secrets: hiding them would turn every home
    path in the record into [redacted:HOME] (the rule MCP env: values follow too)."""
    monkeypatch.setenv(name, value)
    result = asyncio.run(call(ctx, "http_request", method="GET", url=f"{server}/x",
                              headers=json.dumps({"X-Ordinary": f"${name}/x"})))
    print(result["json"]["headers"])
    assert result["json"]["headers"]["X-Ordinary"] == f"{value}/x"


def test_http_request_missing_env_var_is_an_error(ctx, server, monkeypatch):
    monkeypatch.delenv("WEBTEST_NOT_SET", raising=False)
    with pytest.raises(ToolError, match="WEBTEST_NOT_SET"):
        asyncio.run(call(ctx, "http_request", method="GET", url=f"{server}/x",
                         headers='{"X": "$WEBTEST_NOT_SET"}'))


@pytest.mark.parametrize("args, match", [
    ({"method": "FETCH"}, "method"),
    ({"method": "GET", "headers": "not json"}, "headers"),
    ({"method": "GET", "headers": "[1]"}, "headers"),
    ({"method": "POST", "json": "{"}, "json"),
    ({"method": "POST", "json": "1", "body": "x"}, "one of"),
])
def test_http_request_bad_arguments(ctx, server, args, match):
    with pytest.raises(ToolError, match=match):
        asyncio.run(call(ctx, "http_request", url=f"{server}/x", **args))


def test_secret_value_never_reaches_events_jsonl(tmp_path, server, monkeypatch):
    """A real pipeline run: the substituted value (from a variable not named *_KEY) is in no event."""
    monkeypatch.setenv("WEBTEST_CREDENTIAL", "s3cret-value-12345")
    (tmp_path / "p.yaml").write_text(f"""
name: secret-run
steps:
  - id: call
    tool: http_request
    args:
      method: GET
      url: {server}/echo
      headers: '{{"Authorization": "Bearer $WEBTEST_CREDENTIAL"}}'
outputs:
  status: $call.status
""")
    result = run(load_pipeline(tmp_path / "p.yaml"), runs_dir=tmp_path / "runs", echo=None)
    events = (result.run_dir / "events.jsonl").read_text()
    print(events)
    assert result.outputs["status"] == 200
    assert "s3cret-value-12345" not in events
    assert "[redacted:WEBTEST_CREDENTIAL]" in events


@pytest.mark.network
def test_http_request_httpbin_post_echoes_json(ctx):
    result = asyncio.run(call(ctx, "http_request", method="POST", url="https://httpbin.org/post",
                              json='{"hello": "world"}'))
    print(result)
    assert result["status"] == 200 and result["json"]["json"] == {"hello": "world"}


@pytest.mark.network
@pytest.mark.parametrize("tool, args", [
    ("http_request", {"method": "GET"}),
    ("web_fetch", {}),
    ("download_file", {"path": "x.bin"}),
])
def test_stalled_connection_times_out_with_tool_error(tmp_path, tool, args):
    """Review Focus 4: a host that never answers raises ToolError after fetch_timeout; never hangs."""
    ctx = ToolContext(tmp_path, fetch_timeout=2)
    began = time.monotonic()
    # the error also tells the model what to do: one more call, then another source or "unavailable"
    with pytest.raises(ToolError, match="timed out.*call again once.*never make one up") as caught:
        asyncio.run(call(ctx, tool, url="https://10.255.255.1", **args))
    print(caught.value)
    assert time.monotonic() - began < 10


@pytest.mark.parametrize("tool", ["web_search", "weather", "stock_quote"])
def test_unreliable_tools_say_so_and_what_to_do_on_failure(tool):
    """The description a model is given names the tool as unreliable and says what to do when it
    fails: call again, then report the result as unavailable, and never invent it."""
    description = BUILTIN_TOOLS[tool].description
    print(description)
    assert "Unreliable:" in description
    assert "once" in description and "unavailable" in description and "Never make" in description


# ------------------------------------------------------------------ browser
def _playwright_or_skip():
    pytest.importorskip("playwright", reason="playwright is not installed (extra 'browser')")


def test_browser_open_click_type_text_screenshot(ctx, server):
    _playwright_or_skip()

    async def scenario():
        try:
            opened = await call(ctx, "browser", action="open", url=f"{server}/page")
            text = await call(ctx, "browser", action="text")
            await call(ctx, "browser", action="click", selector="#b")
            clicked = await call(ctx, "browser", action="text", selector="#a")
            await call(ctx, "browser", action="type", selector="#i", text="typed here")
            typed = await call(ctx, "browser", action="text", selector="#a")
            shot = await call(ctx, "browser", action="screenshot", output="shots/p.png")
            return opened, text, clicked, typed, shot
        finally:
            await ctx.close()

    opened, text, clicked, typed, shot = asyncio.run(scenario())
    print(opened, text, clicked, typed, shot, sep="\n")
    assert opened["title"] == "JS page" and opened["url"] == f"{server}/page"
    assert "Built by JavaScript" in text["text"]
    assert clicked["text"] == "clicked" and typed["text"] == "typed here"
    assert shot["screenshot"] == "shots/p.png"
    assert (ctx.workspace / "shots/p.png").read_bytes()[:4] == b"\x89PNG"
    assert ctx.browser == {}, "ctx.close() must close the browser"


def test_browser_errors_are_tool_errors(tmp_path, server):
    _playwright_or_skip()
    ctx = ToolContext(tmp_path, fetch_timeout=3)

    async def scenario():
        try:
            with pytest.raises(ToolError, match="action"):
                await call(ctx, "browser", action="dance")
            with pytest.raises(ToolError, match="url"):
                await call(ctx, "browser", action="click", selector="#b")  # nothing open yet
            await call(ctx, "browser", action="open", url=f"{server}/page")
            with pytest.raises(ToolError, match="selector"):
                await call(ctx, "browser", action="click")
            with pytest.raises(ToolError, match="no-such"):
                await call(ctx, "browser", action="click", selector="#no-such")
            with pytest.raises(ToolError, match="outside the workspace"):
                await call(ctx, "browser", action="screenshot", output="../x.png")
        finally:
            await ctx.close()

    asyncio.run(scenario())


JS_PAGE = "https://quotes.toscrape.com/js/"  # a scraping-practice page whose quotes JavaScript builds
JS_MARKER = "by Albert Einstein"  # only in the rendered page; the raw HTML has just the data


def _reachable_or_skip(ctx):
    """Skip only when the site cannot be reached or answers 5xx; any other answer is a test failure."""
    try:
        status = asyncio.run(call(ctx, "http_request", method="GET", url=JS_PAGE))["status"]
    except ToolError as exc:
        pytest.skip(f"{JS_PAGE} is unreachable: {exc}")
    if status >= 500:
        pytest.skip(f"{JS_PAGE} answers {status}")


@pytest.mark.network
def test_web_fetch_raw_page_lacks_the_javascript_built_text(ctx):
    _reachable_or_skip(ctx)
    for fmt in ("text", "html"):
        page = asyncio.run(call(ctx, "web_fetch", url=JS_PAGE, format=fmt))
        assert page["status"] == 200 and "Quotes to Scrape" in page["title"] + page["text"]
        assert JS_MARKER not in page["text"], f"format {fmt}: the marker must only exist after rendering"


@pytest.mark.network
def test_browser_runs_the_javascript_curl_misses(ctx):
    _playwright_or_skip()
    _reachable_or_skip(ctx)

    async def scenario():
        try:
            return await call(ctx, "browser", action="text", url=JS_PAGE)
        finally:
            await ctx.close()

    result = asyncio.run(scenario())
    print(result["title"], result["text"][:300])
    assert JS_MARKER in result["text"]


# ------------------------------------------------------------------ APIs
@pytest.mark.network
def test_weather_boston(ctx):
    result = asyncio.run(call(ctx, "weather", place="Boston, MA", days=3))
    print(result)
    assert abs(result["latitude"] - 42.36) < 0.2 and abs(result["longitude"] + 71.06) < 0.2
    assert len(result["days"]) == 3
    day = result["days"][0]
    assert set(day) == {"date", "high_c", "low_c", "precip_probability", "precip_mm", "summary"}
    assert day["high_c"] >= day["low_c"] and day["summary"]


@pytest.mark.network
def test_weather_state_picks_the_right_boston(ctx):
    result = asyncio.run(call(ctx, "weather", place="Boston, England", days=1))
    assert 52 < result["latitude"] < 53.5  # Boston, Lincolnshire


@pytest.mark.network
@pytest.mark.parametrize(("place", "expected"), [
    ("Hanover, NH", "Hanover, New Hampshire, United States"),
    ("Springfield, IL", "Springfield, Illinois, United States"),
    ("Paris, TX", "Paris, Texas, United States"),
    ("Paris, France", "Paris, Île-de-France Region, France"),
    ("Hanover, Germany", "Hanover, Lower Saxony, Germany"),
    ("Hanover, New Hampshire", "Hanover, New Hampshire, United States"),
    ("Boston, MA", "Boston, Massachusetts, United States"),
    ("London, UK", "London, England, United Kingdom"),
    ("London, U.K.", "London, England, United Kingdom"),
    ("London, Great Britain", "London, England, United Kingdom"),
    ("Cambridge, UK", "Cambridge, England, United Kingdom"),
    ("Cambridge, England", "Cambridge, England, United Kingdom"),
])
def test_weather_place_follows_the_region_after_the_comma(ctx, place, expected):
    """What follows the comma (a US state's abbreviation or name, a region or a country) picks among
    the places of that name."""
    result = asyncio.run(call(ctx, "weather", place=place, days=1))
    print(place, "->", result["place"], result["latitude"], result["longitude"])
    assert result["place"] == expected


@pytest.mark.network
@pytest.mark.parametrize("country", ["USA", "U.S.", "U.S.A.", "US", "United States", "America"])
def test_weather_us_country_forms(ctx, country):
    result = asyncio.run(call(ctx, "weather", place=f"Portland, {country}", days=1))
    print(country, "->", result["place"])
    assert result["place"].endswith(", United States") and result["place"].startswith("Portland")


@pytest.mark.network
def test_weather_region_that_fits_no_place_is_refused(ctx):
    """A region no place of that name is in is an error that lists the places found, not another
    place."""
    with pytest.raises(ToolError) as e:
        asyncio.run(call(ctx, "weather", place="Hanover, Atlantis", days=1))
    print(e.value)
    assert "Atlantis" in str(e.value) and "Hanover, New Hampshire, United States" in str(e.value)


@pytest.mark.network
def test_weather_unknown_place_and_bad_days(ctx):
    with pytest.raises(ToolError, match="place"):
        asyncio.run(call(ctx, "weather", place="Qzxvvrrq Nowhereville 8812"))
    with pytest.raises(ToolError, match="days"):
        asyncio.run(call(ctx, "weather", place="Boston", days=40))


@pytest.mark.network
def test_stock_quote_aapl(ctx):
    result = asyncio.run(call(ctx, "stock_quote", symbol="AAPL"))
    print(result)
    assert result["symbol"] == "AAPL" and result["price"] > 0 and result["currency"] == "USD"
    assert result["time"].startswith("20") and result["source"]


@pytest.mark.network
def test_stock_quote_unknown_symbol(ctx):
    with pytest.raises(ToolError, match="symbol"):
        asyncio.run(call(ctx, "stock_quote", symbol="ZZZZNOTASYMBOL99"))


@pytest.mark.network
def test_news_headlines_default_feeds_and_query(ctx):
    items = asyncio.run(call(ctx, "news_headlines", limit=30))["items"]
    print(len(items), items[:2])
    assert items and all({"title", "link", "published", "source"} <= set(i) for i in items)
    assert len(items) <= 30 and all(i["link"].startswith("http") for i in items)
    word = max(items[0]["title"].split(), key=len).strip(".,:;'\"")
    hits = asyncio.run(call(ctx, "news_headlines", query=word, limit=30))["items"]
    assert hits and all(word.lower() in h["title"].lower() for h in hits)


@pytest.mark.network
def test_news_headlines_custom_feed_and_failure(ctx):
    items = asyncio.run(call(ctx, "news_headlines", feeds=["https://feeds.bbci.co.uk/news/rss.xml"],
                             limit=5))["items"]
    assert 0 < len(items) <= 5
    with pytest.raises(ToolError, match="feed"):
        asyncio.run(call(ctx, "news_headlines", feeds=["https://example.com/"]))


@pytest.mark.network
def test_wikipedia_title_and_search(ctx):
    page = asyncio.run(call(ctx, "wikipedia", title="Python (programming language)"))
    print(page["url"], page["extract"][:200])
    assert "Guido" in page["extract"] and page["url"].startswith("https://en.wikipedia.org/wiki/")
    found = asyncio.run(call(ctx, "wikipedia", search="Guido van Rossum"))
    assert found["results"][0]["title"] == "Guido van Rossum" and found["results"][0]["url"]
    fr = asyncio.run(call(ctx, "wikipedia", title="Paris", language="fr"))
    assert fr["url"].startswith("https://fr.wikipedia.org/")


@pytest.mark.network
def test_wikipedia_errors(ctx):
    with pytest.raises(ToolError, match="one of"):
        asyncio.run(call(ctx, "wikipedia"))
    with pytest.raises(ToolError, match="no page"):
        asyncio.run(call(ctx, "wikipedia", title="Qzxv vrrq 8812 wplk ttzz"))
    with pytest.raises(ToolError, match="language"):
        asyncio.run(call(ctx, "wikipedia", title="Paris", language="../evil"))
    empty = asyncio.run(call(ctx, "wikipedia", search="qzxvvrrq8812wplkttzz0093"))
    assert empty["results"] == [] and empty["extract"] is None


# ------------------------------------------------------------------ fix round 1: leaks
class _Recorder(http.server.BaseHTTPRequestHandler):
    """Records the headers of each request; /redir?to=URL answers 302 to URL, anything else 200."""

    seen: list  # set per server class

    def log_message(self, *args):
        pass

    def do_GET(self):
        type(self).seen.append((self.path, dict(self.headers)))
        if self.path.startswith("/redir?to="):
            self.send_response(302)
            self.send_header("Location", self.path.split("to=", 1)[1])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = b"landed"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def two_servers():
    servers = []
    for _ in range(2):
        handler = type("Rec", (_Recorder,), {"seen": []})
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append((srv, handler))
    yield [(f"http://127.0.0.1:{s.server_port}", h) for s, h in servers]
    for s, _ in servers:
        s.shutdown()
        s.server_close()


def test_substituted_headers_are_not_sent_to_another_origin_on_redirect(ctx, two_servers, monkeypatch):
    (first, first_rec), (second, second_rec) = two_servers
    monkeypatch.setenv("WEBTEST_REDIR_SECRET_VALUE", "redirect-secret-98765")
    result = asyncio.run(call(ctx, "http_request", method="GET", url=f"{first}/redir?to={second}/final",
                              headers='{"X-Api-Key": "$WEBTEST_REDIR_SECRET_VALUE", "X-Plain": "ok"}'))
    print(result, first_rec.seen, second_rec.seen, sep="\n")
    assert first_rec.seen[0][1]["X-Api-Key"] == "redirect-secret-98765"
    assert result["status"] == 200 and result["text"] == "landed"
    assert second_rec.seen and second_rec.seen[0][0] == "/final"
    assert "redirect-secret-98765" not in json.dumps(second_rec.seen)
    assert second_rec.seen[0][1].get("X-Plain") == "ok", "only the substituted headers are dropped"


def test_substituted_headers_stay_on_a_same_origin_redirect(ctx, two_servers, monkeypatch):
    (first, first_rec), _ = two_servers
    monkeypatch.setenv("WEBTEST_REDIR_SECRET_VALUE", "redirect-secret-98765")
    asyncio.run(call(ctx, "http_request", method="GET", url=f"{first}/redir?to={first}/final",
                     headers='{"X-Api-Key": "$WEBTEST_REDIR_SECRET_VALUE"}'))
    assert [p for p, _ in first_rec.seen] == [f"/redir?to={first}/final", "/final"]
    assert first_rec.seen[1][1]["X-Api-Key"] == "redirect-secret-98765"


def test_header_value_with_control_characters_is_refused_without_echoing_it(ctx, server, monkeypatch):
    monkeypatch.setenv("WEBTEST_NEWLINE_VALUE", "s3cret-with-newline\nX-Injected: 1")
    with pytest.raises(ToolError, match="WEBTEST_NEWLINE_VALUE") as raised:
        asyncio.run(call(ctx, "http_request", method="GET", url=f"{server}/x",
                         headers='{"Authorization": "Bearer $WEBTEST_NEWLINE_VALUE"}'))
    assert "s3cret-with-newline" not in str(raised.value)


def test_errors_after_substitution_contain_no_secret(ctx, monkeypatch):
    monkeypatch.setenv("WEBTEST_ERR_VALUE", "err-secret-value-4242")
    with pytest.raises(ToolError) as raised:  # nothing listens on port 1
        asyncio.run(call(ctx, "http_request", method="GET", url="http://127.0.0.1:1/err-secret-value-4242",
                         headers='{"Authorization": "Bearer $WEBTEST_ERR_VALUE"}'))
    print(raised.value, raised.value.__cause__)
    assert "err-secret-value-4242" not in str(raised.value)
    assert raised.value.__cause__ is None, "the original exception text must not travel with the error"


def test_registered_secret_never_reaches_the_run_record(tmp_path):
    """The registry itself (not a tool's own redaction): a value of a variable not named *_KEY."""
    from orchestrator.runlog import RunLog, register_secret

    register_secret("WEBTEST_REGISTRY_ONLY", "registry-only-value-777")
    with RunLog(tmp_path, echo=None) as log:
        log.event("tool_call", detail={"x": ["a registry-only-value-777 b"]})
    text = (tmp_path / "events.jsonl").read_text()
    assert "registry-only-value-777" not in text and "[redacted:WEBTEST_REGISTRY_ONLY]" in text


def test_download_file_never_writes_through_a_part_symlink(ctx, server, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "victim.txt"
    outside.write_text("untouched")
    (ctx.workspace / "big.bin.part").symlink_to(outside)
    result = asyncio.run(call(ctx, "download_file", url=f"{server}/sized", path="big.bin", max_mb=10))
    assert result["bytes"] == 3_000_000
    assert outside.read_text() == "untouched"
    assert (ctx.workspace / "big.bin").stat().st_size == 3_000_000
    assert sorted(p.name for p in ctx.workspace.iterdir()) == ["big.bin", "big.bin.part"], \
        "no temporary file may be left beside the download"


def test_an_answer_whose_connected_address_is_unknown_is_refused():
    """Fail closed: a response that carries no connection (so no address to check) is refused."""
    import httpx

    from orchestrator.tools.web import _guard_response

    response = httpx.Response(200, request=httpx.Request("GET", "http://example.org/"), text="hi")
    with pytest.raises(ToolError, match="example.org connected to could not be verified"):
        asyncio.run(_guard_response(response))
