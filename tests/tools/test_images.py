"""view_image, image encoding, and how sessions send attached images: real image files drawn with
Pillow, real tool calls and real provider sessions (no requests are sent)."""

import asyncio
import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from orchestrator.agent import AgentEnv, _call_tool
from orchestrator.providers import ToolCall, ToolResult, accepts_images, open_session
from orchestrator.runlog import RunLog
from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError
from orchestrator.tools.images import MAX_SIDE, encoded_image


def draw(path: Path, size: tuple[int, int], fmt: str = "PNG") -> Path:
    img = Image.new("RGB", size, "white")
    ImageDraw.Draw(img).text((10, 10), "orchestrator 42", fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, fmt)
    return path


def vision_ctx(tmp_path: Path, **kw) -> ToolContext:
    (tmp_path / "ws").mkdir(exist_ok=True)
    return ToolContext(tmp_path / "ws", **{"model": "anthropic:claude-haiku-5-5",
                                           "model_accepts_images": True, **kw})


def view(ctx: ToolContext, path: str):
    return asyncio.run(BUILTIN_TOOLS["view_image"].fn(ctx, path=path))


def decoded(data: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(data)))


def test_registered_and_not_code():
    spec = BUILTIN_TOOLS["view_image"]
    print(spec.parameters)
    assert "view_image" not in CODE_TOOLS
    assert list(spec.parameters["properties"]) == ["path"]


def test_view_image_returns_size(tmp_path):
    ctx = vision_ctx(tmp_path)
    file = draw(ctx.workspace / "pics" / "a.png", (300, 120))
    result = view(ctx, "pics/a.png")
    print(result, ctx.attach_images)
    assert result == {"path": "pics/a.png", "width": 300, "height": 120, "attached": True}
    assert ctx.attach_images == [file.resolve()]


def test_view_image_reports_the_original_size_of_a_large_image(tmp_path):
    ctx = vision_ctx(tmp_path)
    draw(ctx.workspace / "big.png", (4000, 1000))
    result = view(ctx, "big.png")
    print(result)
    assert (result["width"], result["height"]) == (4000, 1000)


def test_view_image_refuses_a_model_without_images(tmp_path):
    ctx = vision_ctx(tmp_path, model="lmstudio:text-only", model_accepts_images=False)
    draw(ctx.workspace / "a.png", (50, 50))
    with pytest.raises(ToolError) as exc:
        view(ctx, "a.png")
    print(exc.value)
    assert str(exc.value).startswith("model lmstudio:text-only does not accept images; use a vision "
                                     "model such as ")
    assert ctx.attach_images == []


def test_view_image_outside_an_agent_step_is_refused(tmp_path):
    ctx = vision_ctx(tmp_path, model="", model_accepts_images=False)
    draw(ctx.workspace / "a.png", (50, 50))
    with pytest.raises(ToolError, match="only in agent steps"):
        view(ctx, "a.png")


@pytest.mark.parametrize("path, message", [
    ("missing.png", "no such file"),
    ("notes.txt", "not an image"),
    ("../outside.png", "outside the workspace"),
])
def test_view_image_bad_paths(tmp_path, path, message):
    ctx = vision_ctx(tmp_path)
    (ctx.workspace / "notes.txt").write_text("not a picture")
    draw(tmp_path / "outside.png", (20, 20))
    with pytest.raises(ToolError, match=message) as exc:
        view(ctx, path)
    print(exc.value)
    assert ctx.attach_images == []


def test_small_png_is_sent_as_is(tmp_path):
    file = draw(tmp_path / "a.png", (200, 100))
    media_type, data = encoded_image(file)
    assert media_type == "image/png"
    assert base64.b64decode(data) == file.read_bytes()


@pytest.mark.parametrize("size, fmt, media_type", [
    ((3000, 1000), "PNG", "image/png"),
    ((1000, 3136), "JPEG", "image/jpeg"),
    ((300, 200), "BMP", "image/png"),  # not sendable as is: converted
    ((2000, 2000), "TIFF", "image/png"),
])
def test_large_or_unsendable_images_are_converted(tmp_path, size, fmt, media_type):
    file = draw(tmp_path / f"a.{fmt.lower()}", size, fmt)
    got_type, data = encoded_image(file)
    img = decoded(data)
    print(fmt, size, "->", got_type, img.format, img.size)
    assert got_type == media_type and img.format == media_type.split("/")[1].upper()
    assert max(img.size) == min(MAX_SIDE, max(size))
    assert abs(img.size[0] / img.size[1] - size[0] / size[1]) < 0.01


def _results(tmp_path: Path) -> list[ToolResult]:
    a = draw(tmp_path / "a.png", (40, 30))
    b = draw(tmp_path / "b.jpg", (30, 40), "JPEG")
    return [ToolResult(ToolCall("t1", "view_image", {"path": "a.png"}), '{"attached": true}', images=[a]),
            ToolResult(ToolCall("t2", "read_file", {"path": "x"}), "text"),
            ToolResult(ToolCall("t3", "view_image", {"path": "b.jpg"}), '{"attached": true}', images=[b])]


def test_anthropic_session_sends_images_after_the_tool_results(tmp_path):
    session = open_session("anthropic:claude-haiku-5-5", "system", [])
    session.add_tool_results(_results(tmp_path))
    results, images = session.messages
    assert [b["tool_use_id"] for b in results["content"]] == ["t1", "t2", "t3"]
    assert images["role"] == "user"
    print(json.dumps(session.transcript(), indent=1))
    blocks = images["content"]
    assert [b["type"] for b in blocks] == ["text", "image", "text", "image"]
    assert "a.png" in blocks[0]["text"] and "b.jpg" in blocks[2]["text"]
    assert blocks[1]["source"]["type"] == "base64" and blocks[1]["source"]["media_type"] == "image/png"
    assert blocks[3]["source"]["media_type"] == "image/jpeg"
    assert decoded(blocks[1]["source"]["data"]).size == (40, 30)
    logged = session.transcript()[1]["content"][1]["source"]["data"]
    assert logged.endswith("base64 chars>") and len(logged) < 40


def test_openai_session_sends_images_as_data_urls_after_the_tool_messages(tmp_path):
    session = open_session("lmstudio:any-vlm", "system", [])
    session.add_tool_results(_results(tmp_path))
    roles = [m["role"] for m in session.messages]
    assert roles == ["system", "tool", "tool", "tool", "user"]
    parts = session.messages[-1]["content"]
    print([p["type"] for p in parts])
    assert [p["type"] for p in parts] == ["text", "image_url", "text", "image_url"]
    url = parts[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert decoded(url.split(",", 1)[1]).size == (40, 30)
    assert parts[3]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    logged = session.transcript()[-1]["content"][1]["image_url"]["url"]
    print(logged)
    assert logged.startswith("data:image/png;base64,<") and len(logged) < 60


def test_openai_responses_session_sends_images_as_input_image_items(tmp_path):
    session = open_session("openai:gpt-6-luna", "system", [])
    session.add_tool_results(_results(tmp_path))
    kinds = [m.get("type", m.get("role")) for m in session.items]
    assert kinds == ["function_call_output", "function_call_output", "function_call_output", "user"]
    assert [m["call_id"] for m in session.items[:3]] == ["t1", "t2", "t3"]
    parts = session.items[-1]["content"]
    print([p["type"] for p in parts])
    assert [p["type"] for p in parts] == ["input_text", "input_image", "input_text", "input_image"]
    assert parts[1]["image_url"].startswith("data:image/png;base64,") and parts[1]["detail"] == "auto"
    assert decoded(parts[1]["image_url"].split(",", 1)[1]).size == (40, 30)
    assert parts[3]["image_url"].startswith("data:image/jpeg;base64,")
    logged = session.transcript()[-1]["content"][1]["image_url"]
    assert logged.startswith("data:image/png;base64,<") and len(logged) < 60


def test_no_images_no_extra_message(tmp_path):
    session = open_session("lmstudio:any", "system", [])
    session.add_tool_results([ToolResult(ToolCall("t", "read_file", {}), "text")])
    assert [m["role"] for m in session.messages] == ["system", "tool"]


def test_each_tool_call_returns_only_its_own_images(tmp_path):
    """The agent loop gives every call its own list, so parallel calls (and parallel steps sharing
    the run's context) cannot send each other's images; a failed call sends none."""
    ctx = vision_ctx(tmp_path)
    a = draw(ctx.workspace / "a.png", (10, 10))
    b = draw(ctx.workspace / "b.png", (10, 10))
    env = AgentEnv(resolve_model=None, tools=BUILTIN_TOOLS, tool_context=ctx,
                   log=RunLog(tmp_path / "run", echo=None), usage=None, base_dir=tmp_path)
    specs = {"view_image": BUILTIN_TOOLS["view_image"]}
    calls = [ToolCall("1", "view_image", {"path": "a.png"}), ToolCall("2", "view_image", {"path": "b.png"}),
             ToolCall("3", "view_image", {"path": "missing.png"})]

    async def round_():
        return await asyncio.gather(*[_call_tool(env, ctx, specs, c, "s") for c in calls])

    results = asyncio.run(round_())
    print([(r.content, r.images) for r in results])
    assert [r.images for r in results] == [[a.resolve()], [b.resolve()], []]
    assert results[2].is_error
    assert ctx.attach_images == []  # the shared context is untouched


def write_config(tmp_path, monkeypatch, text):
    path = tmp_path / "providers.yaml"
    path.write_text(text)
    monkeypatch.setenv("ORCHESTRATOR_PROVIDERS", str(path))


def test_accepts_images_defaults_and_config(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, """
lmstudio: {base_url: 'http://127.0.0.1:9/v1', images: {my-vlm: true}}
openai: {images: {gpt-old-text: false}}
anthropic: {images: {claude-old-text: false}}
gpu: {base_url: 'http://127.0.0.1:9/v1', images: {seer: true}}
""")
    assert accepts_images("anthropic:claude-haiku-5-5") is True
    assert accepts_images("anthropic:claude-old-text") is False
    assert accepts_images("openai:gpt-6-luna") is True
    assert accepts_images("openai:gpt-old-text") is False
    assert accepts_images("lmstudio:my-vlm") is True
    assert accepts_images("lmstudio:unknown") is False  # LM Studio unreachable at that address
    assert accepts_images("gpu:seer") is True and accepts_images("gpu:other") is False
    assert accepts_images("nosuch:model") is False


def test_bad_images_setting_is_reported(tmp_path, monkeypatch):
    from orchestrator.providers import ProviderError, provider_configs
    write_config(tmp_path, monkeypatch, "lmstudio: {images: {my-vlm: yes-please}}\n")
    with pytest.raises(ProviderError, match="images must map model names to true or false"):
        provider_configs()


def test_lm_studio_vlm_type_means_images():
    import httpx

    from orchestrator.providers import BUILTIN_PROVIDERS
    base = BUILTIN_PROVIDERS["lmstudio"].base_url.removesuffix("/v1")
    try:
        served = httpx.get(base + "/api/v0/models", timeout=3).json()["data"]
    except (httpx.HTTPError, KeyError, ValueError):
        pytest.skip("LM Studio is not running")
    print([(m["id"], m.get("type")) for m in served])
    for m in served:
        assert accepts_images(f"lmstudio:{m['id']}") is (m.get("type") == "vlm")


def test_transcript_logs_encrypted_reasoning_by_length():
    session = open_session("openai:gpt-6-luna", "system", [])
    session.items += [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "x" * 6988}]
    logged = session.transcript()[1]
    print(logged)
    assert logged["encrypted_content"] == "[encrypted reasoning: 6988 chars]"
    assert session.items[0]["encrypted_content"] == "x" * 6988
