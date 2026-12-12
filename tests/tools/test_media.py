"""transcribe, video_frames, video_edit, describe_video and generate_video: real ffmpeg, real media made
in each test (ffmpeg testsrc and sine, macOS `say`, Pillow-drawn frames), the real faster-whisper model
and, for the live tests, a real vision model and the real Hugging Face endpoint."""

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from orchestrator.providers import open_session
from orchestrator.tools import BUILTIN_TOOLS, CODE_TOOLS, ToolContext, ToolError
from orchestrator.tools.media import MAX_FRAMES

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def call(name: str, ctx: ToolContext, **args):
    return asyncio.run(BUILTIN_TOOLS[name].fn(ctx, **args))


def err(name: str, ctx: ToolContext, **args) -> str:
    with pytest.raises(ToolError) as exc:
        call(name, ctx, **args)
    print(exc.value)
    return str(exc.value)


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "ws").mkdir()
    return ToolContext(tmp_path / "ws", shell_timeout=120)


def ffmpeg(*args: str) -> None:
    out = subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", *args],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def sample_video(path: Path, seconds: int = 4, size: str = "320x240", audio: bool = True) -> Path:
    """A real video: ffmpeg's testsrc pattern (and a sine tone)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    audio_args = ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"] if audio else ["-an"]
    ffmpeg("-f", "lavfi", "-i", f"testsrc=duration={seconds}:size={size}:rate=10", *audio_args,
           "-pix_fmt", "yuv420p", str(path))
    return path


def big_font(size: int):
    for name in ("Arial.ttf", "Helvetica.ttc", "DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def video_of_text(path: Path, text: str, seconds: int = 4) -> Path:
    """A video whose every frame shows ``text`` in large black letters (this machine's ffmpeg has no
    drawtext, so the frames are drawn with Pillow and encoded by ffmpeg)."""
    frames = path.parent / f".{path.stem}-frames"
    frames.mkdir(parents=True)
    for i in range(seconds):
        img = Image.new("RGB", (640, 360), "white")
        ImageDraw.Draw(img).text((200, 80), text, fill="black", font=big_font(200))
        img.save(frames / f"f{i}.png")
    ffmpeg("-framerate", "1", "-i", str(frames / "f%d.png"), "-pix_fmt", "yuv420p", str(path))
    shutil.rmtree(frames)
    return path


def duration_of(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json",
                          str(path)], capture_output=True, text=True, check=True)
    return float(json.loads(out.stdout)["format"]["duration"])


def is_png(path: Path) -> bool:
    with Image.open(path) as img:
        img.verify()
        return img.format == "PNG"


# ------------------------------------------------------------------------- registration
def test_registered_and_not_code():
    for name in ("transcribe", "video_frames", "video_edit", "describe_video", "generate_video"):
        spec = BUILTIN_TOOLS[name]
        print(name, spec.parameters["properties"].keys(), spec.optional)
        assert name not in CODE_TOOLS
        assert "context" not in spec.parameters["properties"]
    assert list(BUILTIN_TOOLS["video_frames"].parameters["properties"]) == [
        "path", "output_dir", "every_seconds", "times", "max_frames"]
    assert list(BUILTIN_TOOLS["video_edit"].parameters["properties"]) == [
        "action", "path", "output", "start", "end", "paths"]
    assert list(BUILTIN_TOOLS["transcribe"].parameters["properties"]) == ["path", "model", "language"]
    assert list(BUILTIN_TOOLS["describe_video"].parameters["properties"]) == ["path", "question", "frames"]
    assert list(BUILTIN_TOOLS["generate_video"].parameters["properties"]) == [
        "prompt", "output", "model", "seconds"]


# ------------------------------------------------------------------------- video_frames
def test_video_frames_every_seconds(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=4)
    result = call("video_frames", ctx, path="clip.mp4", output_dir="frames", every_seconds=1.0)
    print(result)
    assert len(result["frames"]) == 4
    for name in result["frames"]:
        assert name.startswith("frames/") and is_png(ctx.workspace / name)
    assert len(set(result["frames"])) == 4


def test_video_frames_replace_a_planted_link_instead_of_writing_through_it(ctx, tmp_path):
    sample_video(ctx.workspace / "clip.mp4", seconds=2)
    outside = tmp_path / "outside.txt"
    outside.write_text("precious")
    (ctx.workspace / "frames").mkdir()
    (ctx.workspace / "frames" / "frame_0001.png").symlink_to(outside)
    result = call("video_frames", ctx, path="clip.mp4", output_dir="frames", times=[0.5])
    frame = ctx.workspace / "frames" / "frame_0001.png"
    print(result, sorted(p.name for p in frame.parent.iterdir()))
    assert outside.read_text() == "precious"
    assert not frame.is_symlink() and frame.read_bytes().startswith(b"\x89PNG")
    assert sorted(p.name for p in frame.parent.iterdir()) == ["frame_0001.png"], "no part file left"


def test_video_frames_at_times(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=4)
    result = call("video_frames", ctx, path="clip.mp4", output_dir="f", times=[0.0, 1.5, 3.2])
    print(result)
    assert len(result["frames"]) == 3
    assert all(is_png(ctx.workspace / n) for n in result["frames"])
    # testsrc draws a running counter, so frames at different times differ
    data = [(ctx.workspace / n).read_bytes() for n in result["frames"]]
    assert len(set(data)) == 3


def test_video_frames_last_frame_of_a_video_with_few_frames(ctx):
    video_of_text(ctx.workspace / "slow.mp4", "42", seconds=4)  # four frames, one second each
    result = call("video_frames", ctx, path="slow.mp4", output_dir="f", times=[0.2, 3.5, 4.0])
    print(result)
    assert len(result["frames"]) == 3 and all(is_png(ctx.workspace / n) for n in result["frames"])


def test_video_frames_default_spreads_max_frames_over_the_video(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=4)
    result = call("video_frames", ctx, path="clip.mp4", output_dir="f", max_frames=5)
    print(result)
    assert len(result["frames"]) == 5


def test_video_frames_refuses_more_than_max_frames(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=4)
    message = err("video_frames", ctx, path="clip.mp4", output_dir="f", every_seconds=0.1, max_frames=5)
    assert "max_frames" in message and "every_seconds" in message
    assert not (ctx.workspace / "f").exists() or not list((ctx.workspace / "f").iterdir())
    assert "max_frames" in err("video_frames", ctx, path="clip.mp4", output_dir="f", times=[0, 1, 2],
                               max_frames=2)
    assert str(MAX_FRAMES) in err("video_frames", ctx, path="clip.mp4", output_dir="f",
                                  max_frames=MAX_FRAMES + 1)
    assert "max_frames" in err("video_frames", ctx, path="clip.mp4", output_dir="f", max_frames=0)


def test_video_frames_bad_arguments(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=2)
    assert "either" in err("video_frames", ctx, path="clip.mp4", output_dir="f", every_seconds=1.0,
                           times=[0.5])
    assert "every_seconds" in err("video_frames", ctx, path="clip.mp4", output_dir="f", every_seconds=0)
    assert "every_seconds" in err("video_frames", ctx, path="clip.mp4", output_dir="f",
                                  every_seconds=float("nan"))
    assert "times" in err("video_frames", ctx, path="clip.mp4", output_dir="f", times=[5.0])
    assert "times" in err("video_frames", ctx, path="clip.mp4", output_dir="f", times=[-1.0])
    assert "times" in err("video_frames", ctx, path="clip.mp4", output_dir="f", times=[])
    assert "outside the workspace" in err("video_frames", ctx, path="clip.mp4", output_dir="../out")
    (ctx.workspace / "taken").write_text("x")
    assert "not a folder" in err("video_frames", ctx, path="clip.mp4", output_dir="taken")


def test_video_frames_tiny_every_seconds_is_refused_before_any_list_is_built(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=2)
    for step in (1e-320, 1e-6, 5e-324):
        message = err("video_frames", ctx, path="clip.mp4", output_dir="f", every_seconds=step)
        assert "max_frames" in message and "raise every_seconds" in message and "times" in message


def test_video_frames_output_dir_with_percent_is_refused(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=2)
    assert "'%'" in err("video_frames", ctx, path="clip.mp4", output_dir="f%03d")
    assert not (ctx.workspace / "f%03d").exists()


def test_video_frames_does_not_overwrite_an_input_named_in_another_case(ctx):
    sample_video(ctx.workspace / "src.mp4", seconds=2)
    (ctx.workspace / "f").mkdir()
    shutil.copy(ctx.workspace / "src.mp4", ctx.workspace / "f" / "Frame_0001.png")
    before = (ctx.workspace / "f" / "Frame_0001.png").read_bytes()
    assert "overwritten" in err("video_frames", ctx, path="f/Frame_0001.png", output_dir="f", times=[0.5])
    assert (ctx.workspace / "f" / "Frame_0001.png").read_bytes() == before


def test_video_frames_does_not_overwrite_its_own_input(ctx):
    sample_video(ctx.workspace / "f" / "frame_0001.png.mp4", seconds=2)
    shutil.copy(ctx.workspace / "f" / "frame_0001.png.mp4", ctx.workspace / "f" / "frame_0001.png")
    before = (ctx.workspace / "f" / "frame_0001.png").read_bytes()
    assert "overwritten" in err("video_frames", ctx, path="f/frame_0001.png", output_dir="f", times=[0.5])
    assert (ctx.workspace / "f" / "frame_0001.png").read_bytes() == before


def test_inputs_must_be_regular_files_in_the_workspace(ctx, tmp_path):
    (ctx.workspace / "dir.mp4").mkdir()
    assert "no such file" in err("video_frames", ctx, path="dir.mp4", output_dir="f")
    assert "no such file" in err("video_frames", ctx, path="missing.mp4", output_dir="f")
    assert "outside the workspace" in err("video_frames", ctx, path="../x.mp4", output_dir="f")
    outside = sample_video(tmp_path / "outside.mp4", seconds=1)
    (ctx.workspace / "link.mp4").symlink_to(outside)
    assert "outside the workspace" in err("video_frames", ctx, path="link.mp4", output_dir="f")
    if hasattr(os, "mkfifo"):
        os.mkfifo(ctx.workspace / "pipe.mp4")
        assert "no such file" in err("video_frames", ctx, path="pipe.mp4", output_dir="f")


def test_not_media_is_refused(ctx):
    (ctx.workspace / "notes.mp4").write_text("this is not a video")
    message = err("video_frames", ctx, path="notes.mp4", output_dir="f")
    assert "not a video or audio file" in message or "cannot read" in message


def test_playlist_and_concat_files_cannot_reach_other_files_or_protocols(ctx, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET")
    sample_video(ctx.workspace / "clip.mp4", seconds=1)
    evil = {
        "list.ffconcat": f"ffconcat version 1.0\nfile '{secret}'\n",
        "list.m3u8": f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{secret}\n#EXT-X-ENDLIST\n",
        "net.m3u8": "#EXTM3U\n#EXTINF:1,\nhttp://127.0.0.1:9/x.ts\n#EXT-X-ENDLIST\n",
        "stream.sdp": "v=0\nm=video 5004 RTP/AVP 96\nc=IN IP4 127.0.0.1\n",
    }
    for name, text in evil.items():
        (ctx.workspace / name).write_text(text)
        message = err("video_frames", ctx, path=name, output_dir="f")
        assert "TOP SECRET" not in message
        assert "not a video or audio file" in message or "cannot read" in message
    assert not list((ctx.workspace / "f").glob("*")) if (ctx.workspace / "f").exists() else True


def test_a_filename_that_looks_like_a_protocol_is_just_a_name(ctx):
    sample_video(ctx.workspace / "real.mp4", seconds=2)
    shutil.copy(ctx.workspace / "real.mp4", ctx.workspace / "concat:real.mp4|real.mp4")
    shutil.copy(ctx.workspace / "real.mp4", ctx.workspace / "-n.mp4")
    for name in ("concat:real.mp4|real.mp4", "-n.mp4"):
        result = call("video_frames", ctx, path=name, output_dir="f", times=[0.5])
        print(name, result)
        assert len(result["frames"]) == 1 and is_png(ctx.workspace / result["frames"][0])
    out = call("video_edit", ctx, action="trim", path="real.mp4", output="concat:out.mp4", end=1.0)
    assert out["output"] == "concat:out.mp4" and (ctx.workspace / "concat:out.mp4").is_file()
    assert abs(out["duration"] - 1.0) < 0.3
    assert not (ctx.workspace / "out.mp4").exists()


def test_missing_ffmpeg_names_the_install_commands(ctx, monkeypatch):
    sample_video(ctx.workspace / "clip.mp4", seconds=1)
    monkeypatch.setenv("PATH", str(ctx.workspace))
    message = err("video_frames", ctx, path="clip.mp4", output_dir="f")
    assert "brew install ffmpeg" in message and "apt-get install -y ffmpeg" in message
    assert "conda install ffmpeg" in message


# ------------------------------------------------------------------------- video_edit
def test_trim(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=4)
    result = call("video_edit", ctx, action="trim", path="clip.mp4", output="cut/part.mp4",
                  start=1.0, end=3.0)
    print(result)
    assert result["output"] == "cut/part.mp4"
    assert abs(result["duration"] - 2.0) < 0.3
    assert abs(duration_of(ctx.workspace / "cut/part.mp4") - result["duration"]) < 0.05
    # start only runs to the end; end only starts at 0
    assert abs(call("video_edit", ctx, action="trim", path="clip.mp4", output="b.mp4",
                    start=3.0)["duration"] - 1.0) < 0.3
    assert abs(call("video_edit", ctx, action="trim", path="clip.mp4", output="c.mp4",
                    end=1.0)["duration"] - 1.0) < 0.3


def test_trim_errors(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=4)
    assert "start" in err("video_edit", ctx, action="trim", path="clip.mp4", output="o.mp4",
                          start=3.0, end=1.0)
    assert "start" in err("video_edit", ctx, action="trim", path="clip.mp4", output="o.mp4", start=9.0)
    assert "end" in err("video_edit", ctx, action="trim", path="clip.mp4", output="o.mp4", end=99.0)
    assert "start" in err("video_edit", ctx, action="trim", path="clip.mp4", output="o.mp4",
                          start=float("inf"))
    assert "needs start or end" in err("video_edit", ctx, action="trim", path="clip.mp4", output="o.mp4")
    assert not (ctx.workspace / "o.mp4").exists()


def test_extract_audio(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=3)
    result = call("video_edit", ctx, action="extract_audio", path="clip.mp4", output="sound.wav")
    print(result)
    assert abs(result["duration"] - 3.0) < 0.3
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of",
                              "csv=p=0", str(ctx.workspace / "sound.wav")], capture_output=True, text=True)
    assert streams.stdout.strip() == "audio"


def test_extract_audio_without_audio_track(ctx):
    sample_video(ctx.workspace / "silent.mp4", seconds=2, audio=False)
    message = err("video_edit", ctx, action="extract_audio", path="silent.mp4", output="s.wav")
    assert "no audio" in message
    assert not (ctx.workspace / "s.wav").exists()


def test_concat(ctx):
    sample_video(ctx.workspace / "a.mp4", seconds=2)
    sample_video(ctx.workspace / "b.mp4", seconds=3, size="160x120")  # another size: scaled to a's
    sample_video(ctx.workspace / "c.mp4", seconds=1)
    result = call("video_edit", ctx, action="concat", path="a.mp4", paths=["b.mp4", "c.mp4"],
                  output="all.mp4")
    print(result)
    assert abs(result["duration"] - 6.0) < 0.5
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                           "stream=width,height", "-of", "csv=p=0", str(ctx.workspace / "all.mp4")],
                          capture_output=True, text=True).stdout.strip()
    assert size == "320,240"


def test_concat_video_only_and_mixed(ctx):
    sample_video(ctx.workspace / "a.mp4", seconds=2, audio=False)
    sample_video(ctx.workspace / "b.mp4", seconds=2)  # one has sound, one has not: the result is silent
    result = call("video_edit", ctx, action="concat", path="a.mp4", paths=["b.mp4"], output="x.mp4")
    assert abs(result["duration"] - 4.0) < 0.5


def test_concat_errors(ctx, tmp_path):
    sample_video(ctx.workspace / "a.mp4", seconds=1)
    (ctx.workspace / "t.txt").write_text("hello")
    assert "paths" in err("video_edit", ctx, action="concat", path="a.mp4", output="o.mp4")
    assert "paths" in err("video_edit", ctx, action="concat", path="a.mp4", paths=[], output="o.mp4")
    assert "no such file" in err("video_edit", ctx, action="concat", path="a.mp4", paths=["zz.mp4"],
                                 output="o.mp4")
    assert "not a video or audio file" in err("video_edit", ctx, action="concat", path="a.mp4",
                                              paths=["t.txt"], output="o.mp4")
    assert "outside the workspace" in err("video_edit", ctx, action="concat", path="a.mp4",
                                          paths=["../a.mp4"], output="o.mp4")
    assert "at most" in err("video_edit", ctx, action="concat", path="a.mp4", paths=["a.mp4"] * 40,
                            output="o.mp4")
    assert "same file" in err("video_edit", ctx, action="concat", path="a.mp4", paths=["a.mp4"],
                              output="a.mp4")


def test_concat_filenames_are_not_parsed_as_filter_or_list_syntax(ctx):
    names = ["we'ird [x];y,z.mp4", "sp ace\\back.mp4"]
    for name in names:
        sample_video(ctx.workspace / name, seconds=1)
    result = call("video_edit", ctx, action="concat", path=names[0], paths=[names[1]], output="o k.mp4")
    assert abs(result["duration"] - 2.0) < 0.4


def test_video_edit_bad_arguments(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=2)
    assert "action" in err("video_edit", ctx, action="explode", path="clip.mp4", output="o.mp4")
    assert "output" in err("video_edit", ctx, action="trim", path="clip.mp4", output="o.m3u8", end=1.0)
    assert "output" in err("video_edit", ctx, action="trim", path="clip.mp4", output="o", end=1.0)
    assert "output" in err("video_edit", ctx, action="extract_audio", path="clip.mp4", output="o.mp4")
    assert "same file" in err("video_edit", ctx, action="trim", path="clip.mp4", output="clip.mp4", end=1.0)
    assert "outside the workspace" in err("video_edit", ctx, action="trim", path="clip.mp4",
                                          output="../o.mp4", end=1.0)
    (ctx.workspace / "d.mp4").mkdir()
    assert "folder" in err("video_edit", ctx, action="trim", path="clip.mp4", output="d.mp4", end=1.0)
    assert not any(p.name.endswith(".part.mp4") for p in ctx.workspace.iterdir())


def test_video_edit_replaces_an_existing_output_whole(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=4)
    (ctx.workspace / "o.mp4").write_text("old")
    call("video_edit", ctx, action="trim", path="clip.mp4", output="o.mp4", end=1.0)
    assert duration_of(ctx.workspace / "o.mp4") < 2


# ------------------------------------------------------------------------- transcribe
def say_wav(path: Path, text: str) -> Path:
    if shutil.which("say") is None:
        pytest.skip("macOS say not available")
    out = subprocess.run(["say", "-o", str(path), "--data-format=LEI16@16000", text],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return path


@pytest.mark.network
def test_transcribe_say_wav(ctx):
    say_wav(ctx.workspace / "fox.wav", "the quick brown fox")
    result = call("transcribe", ctx, path="fox.wav")
    print(result)
    assert "quick brown fox" in result["text"].lower()
    assert result["segments"] and set(result["segments"][0]) == {"start", "end", "text"}
    assert 0 <= result["segments"][0]["start"] < result["segments"][-1]["end"] < 10
    assert result["truncated"] is False


@pytest.mark.network
def test_transcribe_with_a_language_and_from_video(ctx):
    say_wav(ctx.workspace / "fox.wav", "the quick brown fox")
    ffmpeg("-f", "lavfi", "-i", "testsrc=duration=3:size=160x120:rate=10", "-i",
           str(ctx.workspace / "fox.wav"), "-shortest", "-pix_fmt", "yuv420p",
           str(ctx.workspace / "fox.mp4"))
    result = call("transcribe", ctx, path="fox.mp4", language="en")
    print(result)
    assert "quick brown fox" in result["text"].lower()


@pytest.mark.network
def test_transcribe_refuses_a_concat_list_that_reaches_outside_the_workspace(ctx, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    say_wav(outside / "secret.wav", "the secret password is swordfish")
    (ctx.workspace / "escape").symlink_to(outside)
    (ctx.workspace / "sym.mp4").write_text("ffconcat version 1.0\nfile 'escape/secret.wav'\n")
    message = err("transcribe", ctx, path="sym.mp4", model="tiny")
    assert "swordfish" not in message
    assert "cannot transcribe" in message


def test_transcribe_refuses_audio_over_the_length_cap_while_decoding(ctx, monkeypatch):
    from orchestrator.tools import media

    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "30", str(ctx.workspace / "long.flac"))
    monkeypatch.setattr(media, "MAX_TRANSCRIBE_SECONDS", 5)
    message = err("transcribe", ctx, path="long.flac", model="tiny")
    assert "over" in message and "video_edit" in message
    assert media.MAX_TRANSCRIBE_SECONDS == 5


def test_transcribe_decoding_stops_at_the_deadline(ctx):
    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "30", str(ctx.workspace / "long.flac"))
    ctx.shell_timeout = 0.0
    assert "timed out" in err("transcribe", ctx, path="long.flac", model="tiny")


def test_transcribe_bad_arguments(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=1)
    for bad in ("https://evil.example/model", "/etc", "../model", "a/b/c", "owner/", "-x", ""):
        message = err("transcribe", ctx, path="clip.mp4", model=bad)
        assert "model" in message and "faster-whisper" in message
    assert "language" in err("transcribe", ctx, path="clip.mp4", language="english; rm")
    assert "no such file" in err("transcribe", ctx, path="nope.wav")
    assert "outside the workspace" in err("transcribe", ctx, path="../nope.wav")


@pytest.mark.network
def test_transcribe_text_file_is_not_audio(ctx):
    (ctx.workspace / "t.wav").write_text("not audio at all")
    message = err("transcribe", ctx, path="t.wav", model="tiny")
    assert "t.wav" in message and "audio" in message


# ------------------------------------------------------------------------- describe_video
def test_describe_video_needs_a_vision_model(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=2)
    assert "agent steps" in err("describe_video", ctx, path="clip.mp4", question="what is this?")
    ctx.model = "lmstudio:text-only"
    message = err("describe_video", ctx, path="clip.mp4", question="what is this?")
    assert message.startswith("model lmstudio:text-only does not accept images; use a vision model")


def test_describe_video_bad_arguments(ctx):
    sample_video(ctx.workspace / "clip.mp4", seconds=2)
    ctx.model, ctx.model_accepts_images = "anthropic:claude-haiku-5-5", True
    assert "question" in err("describe_video", ctx, path="clip.mp4", question="  ")
    assert "frames" in err("describe_video", ctx, path="clip.mp4", question="q", frames=0)
    assert "frames" in err("describe_video", ctx, path="clip.mp4", question="q", frames=500)
    assert "no such file" in err("describe_video", ctx, path="x.mp4", question="q")


@pytest.mark.parametrize("model", ["anthropic:claude-haiku-5-5", "openai:gpt-6-luna", "hf:Qwen/Qwen3-VL"])
def test_sessions_put_images_in_the_user_message(tmp_path, model, monkeypatch):
    """Every session type can send a user message with images (no request is sent here)."""
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"):
        monkeypatch.setenv(key, "test-key-not-used")
    frame = tmp_path / "frame.png"
    Image.new("RGB", (8, 8), "red").save(frame)
    session = open_session(model, "system", [])
    session.add_user("what is in the picture?", images=[frame])
    transcript = json.dumps(session.transcript())
    print(transcript[:600])
    assert "what is in the picture?" in transcript and "frame.png" in transcript
    assert "base64" in transcript


@pytest.mark.live
def test_describe_video_live(ctx, lmstudio_vision_model):
    video_of_text(ctx.workspace / "forty-two.mp4", "42", seconds=4)
    ctx.model, ctx.model_accepts_images = lmstudio_vision_model, True
    ctx.shell_timeout = 300
    result = call("describe_video", ctx, path="forty-two.mp4",
                  question="Which number is written on the screen? Answer with the number.", frames=3)
    print(result)
    assert "42" in result["answer"]
    assert not list((ctx.workspace / ".scratch").rglob("*.png"))  # the frames are cleaned up


# ------------------------------------------------------------------------- generate_video
def test_generate_video_bad_arguments(ctx, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_not_a_real_token")
    assert "prompt" in err("generate_video", ctx, prompt=" ", output="v.mp4")
    assert "seconds" in err("generate_video", ctx, prompt="a cat", output="v.mp4", seconds=0)
    assert "seconds" in err("generate_video", ctx, prompt="a cat", output="v.mp4", seconds=1000)
    assert "seconds" in err("generate_video", ctx, prompt="a cat", output="v.mp4", seconds=float("nan"))
    assert "model" in err("generate_video", ctx, prompt="a cat", output="v.mp4",
                          model="https://evil.example/x")
    assert "model" in err("generate_video", ctx, prompt="a cat", output="v.mp4", model="plain")
    assert "output" in err("generate_video", ctx, prompt="a cat", output="v.m3u8")
    assert "outside the workspace" in err("generate_video", ctx, prompt="a cat", output="../v.mp4")
    (ctx.workspace / "d.mp4").mkdir()
    assert "folder" in err("generate_video", ctx, prompt="a cat", output="d.mp4")


def test_generate_video_needs_hf_token(ctx, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    message = err("generate_video", ctx, prompt="a cat", output="v.mp4")
    assert "HF_TOKEN" in message
    monkeypatch.setenv("HF_TOKEN", "bad\ntoken")
    assert "control characters" in err("generate_video", ctx, prompt="a cat", output="v.mp4")
    assert "bad" not in err("generate_video", ctx, prompt="a cat", output="v.mp4").replace("bad model", "")


def test_generate_video_maps_http_errors():
    import httpx
    from huggingface_hub import errors

    from orchestrator.tools.images import hf_inference_error

    def failure(status: int):
        request = httpx.Request("POST", "https://router.huggingface.co/x")
        return errors.HfHubHTTPError(f"HTTP {status} hf_secret_value",
                                     response=httpx.Response(status, request=request))

    message = str(hf_inference_error(failure(402), "video generation", 60))
    print(message)
    assert "402" in message and "credits" in message and "hf_secret_value" not in message
    for status, word in ((401, "HF_TOKEN"), (403, "token"), (404, "model"), (429, "wait")):
        assert word in str(hf_inference_error(failure(status), "video generation", 60))


# ------------------------------------------------------------------ generate_video, local path
LOCAL_ARGS = dict(prompt="a red ball bouncing on a wooden floor", output="v.mp4")


def test_local_video_selection():
    from orchestrator.tools.media import LOCAL_VIDEO_MODEL, _is_local_video

    assert _is_local_video("local") and _is_local_video(LOCAL_VIDEO_MODEL)
    assert not _is_local_video(None)  # local is never chosen silently
    assert not _is_local_video("Wan-AI/Wan2.2-TI2V-5B")  # the hosted default
    assert not _is_local_video("owner/other")


def test_local_video_frames_round_to_4k_plus_1():
    from orchestrator.tools.media import _local_frames

    assert _local_frames(2) == 49 and _local_frames(1) == 25 and _local_frames(5) == 121
    assert _local_frames(0.01) == 5  # at least a few frames
    for seconds in (0.3, 0.77, 1.3, 2.9, 4.4, 5):
        assert (_local_frames(seconds) - 1) % 4 == 0


def test_local_video_default_timeout_passes_the_check(monkeypatch):
    """The default limits pass the check on a GPU machine. Free memory is this machine's state at the
    moment, so its thresholds are 0 here; the memory refusal has its own test."""
    pytest.importorskip("torch")
    from orchestrator.tools import media
    from orchestrator.tools.media import _check_local_video, _local_device

    monkeypatch.setattr(media, "MIN_LOCAL_VIDEO_GB", 0)
    monkeypatch.setattr(media, "MIN_LOCAL_VIDEO_VRAM_GB", 0)

    default = ToolContext(Path("."))  # what a pipeline run gets: 300 s
    assert default.shell_timeout == 300
    if _local_device() is None:
        pytest.skip("no GPU here")
    print("device:", _check_local_video(default, 2))  # raises if the timeout were refused


def test_local_video_refuses_more_than_cap(ctx):
    ctx.shell_timeout = 3600
    assert "seconds" in err("generate_video", ctx, model="local", seconds=6, **LOCAL_ARGS)


def test_local_video_device_check_is_real():
    pytest.importorskip("torch")
    from orchestrator.tools.media import _local_device

    device = _local_device()
    print("device:", device)
    assert device in ("mps", "cuda", None)


def test_local_video_refuses_without_gpu(ctx):
    pytest.importorskip("torch")
    from orchestrator.tools.media import _local_device

    if _local_device() is not None:
        pytest.skip("this computer has a GPU (MPS or CUDA), so the no-GPU refusal cannot happen here")
    ctx.shell_timeout = 3600
    assert "needs a GPU" in err("generate_video", ctx, model="local", **LOCAL_ARGS)


def test_local_video_refuses_low_memory(ctx, monkeypatch):
    pytest.importorskip("torch")
    from orchestrator.tools import media
    from orchestrator.tools.media import _local_device

    if _local_device() is None:
        pytest.skip("no GPU here: the GPU refusal comes before the memory check")
    ctx.shell_timeout = 3600
    monkeypatch.setattr(media, "MIN_LOCAL_VIDEO_GB", 1_000_000)  # more than any computer has (MPS)
    monkeypatch.setattr(media, "MIN_LOCAL_VIDEO_VRAM_GB", 1_000_000)  # (CUDA)
    message = err("generate_video", ctx, model="local", **LOCAL_ARGS)
    assert "memory" in message and "free" in message
    if _local_device() == "cuda":
        pytest.skip("on CUDA the threshold is MIN_LOCAL_VIDEO_VRAM_GB, tested only on MPS here")


def test_local_video_refuses_folder_shadowing_the_repo(ctx, monkeypatch):
    pytest.importorskip("torch")
    from orchestrator.tools import media
    from orchestrator.tools.media import _local_device

    if _local_device() is None:
        pytest.skip("no GPU here: the GPU refusal comes before the folder check")
    ctx.shell_timeout = 3600
    monkeypatch.setattr(media, "MIN_LOCAL_VIDEO_GB", 0)  # this test is about the folder only
    monkeypatch.setattr(media, "MIN_LOCAL_VIDEO_VRAM_GB", 0)
    (ctx.workspace / "Wan-AI" / "Wan2.2-TI2V-5B-Diffusers").mkdir(parents=True)
    monkeypatch.chdir(ctx.workspace)
    assert "folder" in err("generate_video", ctx, model="local", **LOCAL_ARGS)


@pytest.mark.network
def test_local_video_pinned_revision_exists_on_the_hub():
    hub = pytest.importorskip("huggingface_hub")
    from orchestrator.tools.hf import pinned_safetensors_model
    from orchestrator.tools.media import LOCAL_VIDEO_DOWNLOAD_MB, LOCAL_VIDEO_MODEL, LOCAL_VIDEO_REVISION

    sha = pinned_safetensors_model(hub, LOCAL_VIDEO_MODEL, "test", LOCAL_VIDEO_DOWNLOAD_MB,
                                   LOCAL_VIDEO_REVISION)
    assert sha == LOCAL_VIDEO_REVISION


@pytest.mark.live
def test_generate_video_local_live(ctx):
    if os.environ.get("ORCHESTRATOR_TEST_VIDEO_LOCAL") != "1":
        pytest.skip("set ORCHESTRATOR_TEST_VIDEO_LOCAL=1 to run Wan 2.2 5B on this computer "
                    "(about 10 minutes, 31 GB of memory)")
    import time

    ctx.shell_timeout = 3600
    started = time.monotonic()
    result = call("generate_video", ctx, model="local", seconds=2, **LOCAL_ARGS)
    print(result, f"{time.monotonic() - started:.0f} s")
    assert result["model"] == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    assert result["revision"] == "b8fff7315c768468a5333511427288870b2e9635"
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height,nb_read_frames,codec_name",
                          "-show_entries", "format=duration", "-of", "json",
                          str(ctx.workspace / "v.mp4")], capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    print(info)
    stream = info["streams"][0]
    assert (stream["width"], stream["height"]) == (832, 480)
    assert int(stream["nb_read_frames"]) == 49
    assert abs(float(info["format"]["duration"]) - 49 / 24) < 0.2


@pytest.mark.live
@pytest.mark.network
def test_generate_video_live(ctx):
    if os.environ.get("ORCHESTRATOR_TEST_VIDEO") != "1":
        pytest.skip("set ORCHESTRATOR_TEST_VIDEO=1 to generate a real video (costs Hugging Face credits)")
    if not os.environ.get("HF_TOKEN"):
        pytest.skip("HF_TOKEN is not set")
    ctx.fetch_timeout = 600
    try:
        result = call("generate_video", ctx, prompt="a red ball rolling on a white floor",
                      output="gen.mp4", seconds=2)
    except ToolError as exc:
        print(exc)
        if "HTTP 402" in str(exc):
            pytest.skip(f"Hugging Face account is out of Inference credits: {exc}")
        raise
    print(result)
    assert result["output"] == "gen.mp4" and result["model"]
    assert duration_of(ctx.workspace / "gen.mp4") > 0


def test_generate_video_unreachable_hub_is_a_tool_error(ctx, unreachable_hub_error):
    """huggingface_hub 2.x raises httpx's ConnectError (not an OSError) when the Hub cannot be reached:
    it must come back as a ToolError."""
    pytest.importorskip("huggingface_hub")
    out = unreachable_hub_error("generate_video", {"prompt": "a cat", "output": "cat.mp4"}, ctx.workspace)
    assert out.startswith("orchestrator.tools.core.ToolError Hugging Face video generation failed")
    assert "network" in out and not (ctx.workspace / "cat.mp4").exists()


@pytest.mark.network
def test_local_video_without_downloaded_weights_says_how_to_download(ctx, monkeypatch, tmp_path):
    """The local path never downloads the 32 GiB of weights itself: with an empty Hugging Face cache it
    stops with the exact command that downloads them."""
    pytest.importorskip("torch")
    constants = pytest.importorskip("huggingface_hub.constants")
    from orchestrator.tools import media
    from orchestrator.tools.media import _local_device

    if _local_device() is None:
        pytest.skip("no GPU here: the GPU refusal comes before the cache check")
    empty = tmp_path / "hf-home"
    monkeypatch.setenv("HF_HOME", str(empty))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(empty / "hub"))  # read at import
    monkeypatch.setattr(media, "MIN_LOCAL_VIDEO_GB", 0)  # this test is about the cache only
    monkeypatch.setattr(media, "MIN_LOCAL_VIDEO_VRAM_GB", 0)
    message = err("generate_video", ctx, model="local", **LOCAL_ARGS)
    assert ("hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --revision "
            "b8fff7315c768468a5333511427288870b2e9635") in message
    assert "32 GiB" in message
    assert not any(empty.rglob("*.safetensors"))


@pytest.mark.network
def test_transcribe_refuses_a_model_over_the_size_cap_before_downloading(ctx, monkeypatch, tmp_path):
    """A model id names any Hub repo: its files are sized on the Hub before any download."""
    pytest.importorskip("faster_whisper")
    constants = pytest.importorskip("huggingface_hub.constants")
    from orchestrator.tools import media

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))  # nothing cached
    monkeypatch.setattr(media, "TRANSCRIBE_MODEL_MB", 1)
    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", str(ctx.workspace / "a.flac"))
    message = err("transcribe", ctx, path="a.flac", model="Systran/faster-whisper-tiny")
    assert "over the 1 MB limit" in message
    assert not any((tmp_path / "hub").rglob("model.bin"))


def test_transcribe_is_bounded_as_a_whole_even_when_the_hub_stalls(ctx, monkeypatch, tmp_path):
    """A Hub that accepts the connection and never answers: the call still ends at the time limit."""
    import socket
    import time

    pytest.importorskip("faster_whisper")
    constants = pytest.importorskip("huggingface_hub.constants")
    stall = socket.socket()
    stall.bind(("127.0.0.1", 0))
    stall.listen(8)
    monkeypatch.setattr(constants, "ENDPOINT", f"http://127.0.0.1:{stall.getsockname()[1]}")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))  # nothing cached
    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", str(ctx.workspace / "a.flac"))
    ctx.shell_timeout = 3

    async def scenario():
        began = time.monotonic()
        try:
            with pytest.raises(ToolError, match="timed out") as exc:
                await BUILTIN_TOOLS["transcribe"].fn(ctx, path="a.flac", model="Systran/faster-whisper-tiny")
            return exc.value, time.monotonic() - began
        finally:
            stall.close()  # lets the worker thread's request fail, so the event loop can shut down

    message, took = asyncio.run(scenario())
    print(message, f"{took:.1f} s")
    assert took < 10
