"""view_image, image encoding, and how sessions send attached images: real image files drawn with
Pillow, real tool calls and real provider sessions (no requests are sent)."""

import asyncio
import base64
import io
import json
import os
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


# ---------------------------------------------------------------- image_edit, ocr, generate_image
def call(name: str, ctx: ToolContext, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


def workspace(tmp_path: Path) -> ToolContext:
    (tmp_path / "ws").mkdir(exist_ok=True)
    return ToolContext(tmp_path / "ws")


def ocr_png(path: Path) -> Path:
    """'orchestrator 42' drawn large, in a real TrueType font if the machine has one."""
    from PIL import ImageFont

    fonts = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"]
    found = next((f for f in fonts if Path(f).exists()), None)
    font = ImageFont.truetype(found, 72) if found else ImageFont.load_default(size=72)
    img = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(img).text((30, 50), "orchestrator 42", fill="black", font=font)
    img.save(path)
    return path


def need_tesseract():
    from orchestrator.tools.core import system_program

    try:
        system_program("tesseract", brew="tesseract", apt="tesseract-ocr", conda="tesseract")
    except ToolError:
        pytest.skip("tesseract is not installed")


def test_new_tools_registered_and_not_code():
    for name in ("image_edit", "ocr", "generate_image"):
        print(name, BUILTIN_TOOLS[name].parameters["properties"])
        assert name not in CODE_TOOLS
    assert list(BUILTIN_TOOLS["image_edit"].parameters["properties"]) == [
        "path", "output", "resize", "crop", "rotate", "format"]
    assert list(BUILTIN_TOOLS["ocr"].parameters["properties"]) == ["path", "language"]
    assert list(BUILTIN_TOOLS["generate_image"].parameters["properties"]) == [
        "prompt", "output", "model", "size"]


def test_image_edit_resize_crop_rotate(tmp_path):
    ctx = workspace(tmp_path)
    draw(ctx.workspace / "a.png", (300, 120))
    assert call("image_edit", ctx, path="a.png", output="r.png", resize=[100, 50]) == {
        "output": "r.png", "width": 100, "height": 50}
    assert call("image_edit", ctx, path="a.png", output="c.png", crop=[10, 20, 110, 70])["width"] == 100
    out = call("image_edit", ctx, path="a.png", output="o.png", rotate=90)
    print(out)
    assert (out["width"], out["height"]) == (120, 300)
    out = call("image_edit", ctx, path="a.png", output="o45.png", rotate=45)  # expand=True grows the canvas
    assert 290 <= out["width"] <= 300 and 290 <= out["height"] <= 300  # (300+120)/sqrt(2), about 297
    with Image.open(ctx.workspace / "r.png") as img:
        assert img.size == (100, 50)


def test_image_edit_applies_crop_then_resize_then_rotate(tmp_path):
    ctx = workspace(tmp_path)
    draw(ctx.workspace / "a.png", (300, 120))
    out = call("image_edit", ctx, path="a.png", output="x.png", crop=[0, 0, 200, 100], resize=[40, 20],
               rotate=90)
    assert out == {"output": "x.png", "width": 20, "height": 40}


def test_image_edit_format_from_extension_or_argument(tmp_path):
    ctx = workspace(tmp_path)
    draw(ctx.workspace / "a.png", (50, 50))
    call("image_edit", ctx, path="a.png", output="b.jpg")
    with Image.open(ctx.workspace / "b.jpg") as img:
        assert img.format == "JPEG"
    call("image_edit", ctx, path="a.png", output="c.img", format="webp")
    with Image.open(ctx.workspace / "c.img") as img:
        assert img.format == "WEBP"
    call("image_edit", ctx, path="a.png", output="d.png", format="JPEG")  # the argument wins
    with Image.open(ctx.workspace / "d.png") as img:
        assert img.format == "JPEG"


def test_image_edit_transparent_image_to_jpeg(tmp_path):
    ctx = workspace(tmp_path)
    Image.new("RGBA", (20, 20), (255, 0, 0, 128)).save(ctx.workspace / "t.png")
    call("image_edit", ctx, path="t.png", output="t.jpg")
    with Image.open(ctx.workspace / "t.jpg") as img:
        assert img.format == "JPEG" and img.mode == "RGB"


def test_image_edit_in_place_is_allowed_and_other_outputs_keep_the_input(tmp_path):
    ctx = workspace(tmp_path)
    draw(ctx.workspace / "a.png", (200, 100))
    call("image_edit", ctx, path="a.png", output="copy.png", resize=[10, 10])
    with Image.open(ctx.workspace / "a.png") as img:
        assert img.size == (200, 100)
    assert call("image_edit", ctx, path="a.png", output="a.png", resize=[20, 10])["width"] == 20
    with Image.open(ctx.workspace / "a.png") as img:
        assert img.size == (20, 10)


@pytest.mark.parametrize("args, message", [
    ({"crop": [0, 0, 301, 100]}, "crop"),
    ({"crop": [50, 0, 50, 100]}, "crop"),
    ({"crop": [-1, 0, 10, 10]}, "crop"),
    ({"crop": [0, 0, 10]}, "crop"),
    ({"resize": [0, 10]}, "resize"),
    ({"resize": [10]}, "resize"),
    ({"resize": [100000, 100000]}, "resize"),
    ({"format": "nonsense"}, "format"),
])
def test_image_edit_bad_arguments(tmp_path, args, message):
    ctx = workspace(tmp_path)
    draw(ctx.workspace / "a.png", (300, 100))
    with pytest.raises(ToolError, match=message) as err:
        call("image_edit", ctx, path="a.png", output="out.png", **args)
    print(err.value)
    assert not (ctx.workspace / "out.png").exists()


def test_a_folder_given_as_a_file_is_named_as_a_folder(tmp_path):
    ctx = workspace(tmp_path)
    (ctx.workspace / "pics").mkdir()
    with pytest.raises(ToolError, match="pics is a folder.*list_files"):
        call("image_edit", ctx, path="pics", output="o.png")


def test_image_edit_bad_files(tmp_path):
    ctx = workspace(tmp_path)
    (ctx.workspace / "t.txt").write_text("not an image")
    draw(ctx.workspace / "a.png", (10, 10))
    with pytest.raises(ToolError, match="no such file"):
        call("image_edit", ctx, path="missing.png", output="o.png")
    with pytest.raises(ToolError, match="not an image"):
        call("image_edit", ctx, path="t.txt", output="o.png")
    with pytest.raises(ToolError, match="outside the workspace"):
        call("image_edit", ctx, path="a.png", output="../o.png")
    with pytest.raises(ToolError, match="format"):
        call("image_edit", ctx, path="a.png", output="o.unknownext")


@pytest.mark.parametrize("size", [(10_000, 10_000), (20_000, 10_000)])  # warning range, then error range
def test_image_edit_refuses_decompression_bombs(tmp_path, size):
    ctx = workspace(tmp_path)
    Image.new("1", size).save(ctx.workspace / "bomb.png")  # a few KB on disk, 100+ million pixels
    with pytest.raises(ToolError, match="too many pixels") as err:
        call("image_edit", ctx, path="bomb.png", output="o.png", resize=[10, 10])
    print(err.value)
    assert not (ctx.workspace / "o.png").exists()


def test_ocr_reads_text_from_an_image(tmp_path):
    need_tesseract()
    ctx = workspace(tmp_path)
    ocr_png(ctx.workspace / "t.png")
    result = call("ocr", ctx, path="t.png")
    print(result)
    assert "42" in result["text"]
    assert "orchestrator" in result["text"].lower()


def test_ocr_without_tesseract_says_how_to_install_it(tmp_path, monkeypatch):
    ctx = workspace(tmp_path)
    ocr_png(ctx.workspace / "t.png")
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(ToolError, match="brew install tesseract.*apt-get install -y tesseract-ocr.*conda"):
        call("ocr", ctx, path="t.png")


def test_ocr_errors(tmp_path):
    need_tesseract()
    ctx = workspace(tmp_path)
    ocr_png(ctx.workspace / "t.png")
    (ctx.workspace / "t.txt").write_text("x")
    with pytest.raises(ToolError, match="no such file"):
        call("ocr", ctx, path="missing.png")
    with pytest.raises(ToolError, match="not an image"):
        call("ocr", ctx, path="t.txt")
    with pytest.raises(ToolError, match="language") as err:
        call("ocr", ctx, path="t.png", language="zzz_not_a_language")
    print(err.value)
    with pytest.raises(ToolError, match="language"):
        call("ocr", ctx, path="t.png", language="eng; rm -rf /")


def test_generate_image_needs_a_key(tmp_path, monkeypatch):
    ctx = workspace(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ToolError, match="HF_TOKEN.*OPENAI_API_KEY") as err:
        call("generate_image", ctx, prompt="a red circle", output="o.png")
    print(err.value)
    with pytest.raises(ToolError, match="OPENAI_API_KEY"):
        call("generate_image", ctx, prompt="a red circle", output="o.png", model="openai:gpt-image-2")
    with pytest.raises(ToolError, match="HF_TOKEN"):
        call("generate_image", ctx, prompt="a red circle", output="o.png",
             model="black-forest-labs/FLUX.1-schnell")
    assert not (ctx.workspace / "o.png").exists()


@pytest.mark.parametrize("args, message", [
    ({"size": "big"}, "size"),
    ({"size": "0x512"}, "size"),
    ({"prompt": "  "}, "prompt"),
    ({"output": "o.unknownext"}, "format"),
    ({"output": "../o.png"}, "outside the workspace"),
])
def test_generate_image_bad_arguments(tmp_path, monkeypatch, args, message):
    ctx = workspace(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_not_a_real_token_0000")  # arguments are checked before any request
    with pytest.raises(ToolError, match=message):
        call("generate_image", ctx, **{"prompt": "a cat", "output": "o.png", **args})


def test_generate_image_refuses_bytes_that_are_not_an_image():
    from orchestrator.tools.images import _decoded

    with pytest.raises(ToolError, match="not an image"):
        _decoded(b"<html>quota exceeded</html>", "the provider")


@pytest.mark.live
@pytest.mark.network
def test_generate_image_live(tmp_path):
    if not (os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY")):
        pytest.skip("neither HF_TOKEN nor OPENAI_API_KEY is set")
    ctx = workspace(tmp_path)
    ctx.fetch_timeout = 240
    result = call("generate_image", ctx, prompt="a simple red circle on a white background",
                  output="gen.png", size="512x512")
    print(result)
    assert result["output"] == "gen.png" and result["model"]
    with Image.open(ctx.workspace / "gen.png") as img:
        img.verify()


# ---------------------------------------------------------------- formats that need Ghostscript
EPS = (b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 100 100\n%%EndComments\n"
       b"newpath 0 0 moveto 100 0 lineto 100 100 lineto closepath fill\nshowpage\n")


def test_eps_is_refused_and_ghostscript_never_runs(tmp_path, monkeypatch):
    ctx = workspace(tmp_path)
    (ctx.workspace / "x.eps").write_bytes(EPS)
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))  # no gs (and no tesseract) to run
    with pytest.raises(ToolError, match="not an image in a supported format.*PNG") as err:
        call("image_edit", ctx, path="x.eps", output="o.png")
    print(err.value)
    assert not (ctx.workspace / "o.png").exists()
    with pytest.raises(ToolError, match="not an image in a supported format"):
        call("view_image", vision_ctx(tmp_path), path="x.eps")
    from orchestrator.tools.images import _decoded

    with pytest.raises(ToolError, match="not an image"):
        _decoded(EPS, "the provider")


def test_ocr_refuses_eps_with_a_tool_error(tmp_path):
    need_tesseract()
    ctx = workspace(tmp_path)
    (ctx.workspace / "x.eps").write_bytes(EPS)
    with pytest.raises(ToolError, match="not an image in a supported format"):
        call("ocr", ctx, path="x.eps")


@pytest.mark.parametrize("degrees", [float("nan"), float("inf")])
def test_image_edit_refuses_non_finite_rotation(tmp_path, degrees):
    ctx = workspace(tmp_path)
    draw(ctx.workspace / "a.png", (20, 20))
    with pytest.raises(ToolError, match="finite"):
        call("image_edit", ctx, path="a.png", output="o.png", rotate=degrees)


@pytest.mark.parametrize("model", ["https://evil.example/model", "http://evil.example/m", "owner/name/extra",
                                   "../x", "openai:https://evil.example/m", "openai:a/b", "openai:"])
def test_generate_image_model_cannot_be_a_url(tmp_path, monkeypatch, model):
    ctx = workspace(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_dummy_token_for_the_test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-key-for-the-test")
    with pytest.raises(ToolError, match="bad .*model") as err:  # refused before any request is made
        call("generate_image", ctx, prompt="a cat", output="o.png", model=model)
    print(err.value)
    assert "dummy" not in str(err.value)


@pytest.mark.parametrize("name", ["HF_TOKEN", "OPENAI_API_KEY"])
def test_generate_image_refuses_a_key_with_control_characters(tmp_path, monkeypatch, name):
    ctx = workspace(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv(name, "secretvalue12345\r\nX-Evil: 1")
    model = "openai:gpt-image-2" if name == "OPENAI_API_KEY" else None
    with pytest.raises(ToolError, match=f"{name} contains control characters") as err:
        call("generate_image", ctx, prompt="a cat", output="o.png", model=model)
    assert "secretvalue" not in str(err.value)


@pytest.mark.network
@pytest.mark.parametrize("name, model", [("HF_TOKEN", None), ("OPENAI_API_KEY", "openai:gpt-image-2")])
def test_generate_image_errors_never_contain_the_key(tmp_path, monkeypatch, name, model):
    ctx = workspace(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    dummy = "dummy-key-0123456789abcdef"
    monkeypatch.setenv(name, "  " + dummy + " ")  # surrounding whitespace is stripped
    with pytest.raises(ToolError) as err:  # a real request: the provider refuses the dummy key
        call("generate_image", ctx, prompt="a cat", output="o.png", model=model, size="256x256")
    print(err.value)
    assert dummy not in str(err.value)


def test_generate_image_unreachable_hub_is_a_tool_error(tmp_path, unreachable_hub_error):
    """huggingface_hub 2.x raises httpx's ConnectError (not an OSError) when the Hub cannot be reached:
    it must come back as a ToolError."""
    pytest.importorskip("huggingface_hub")
    out = unreachable_hub_error("generate_image", {"prompt": "a cat", "output": "cat.png"}, tmp_path)
    assert out.startswith("orchestrator.tools.core.ToolError Hugging Face image generation failed")
    assert "network" in out and not (tmp_path / "cat.png").exists()
