"""Audio and video tools: transcribe speech, cut frames and clips out of a video, ask a vision model
about a video, and make a video from a prompt.

ffmpeg and ffprobe run with a fixed argument list; only workspace files reach them. Every input and
output is named ``file:<absolute path>`` with ``-protocol_whitelist file,pipe``, so a file name can
never select a protocol (``concat:``, ``http:``, ``subfile:``), and ``-format_whitelist`` limits the
demuxers to ordinary media containers, so a playlist (HLS, ``ffconcat``, SDP) that names other files
or hosts is refused. No tool here runs code: none is a code tool.
"""

from __future__ import annotations

import asyncio
import fnmatch
import gc
import json
import math
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from .._lazy import lazy_import
from .core import (
    ToolContext,
    ToolError,
    ToolSpec,
    _truncate,
    part_file,
    run_process,
    system_program,
    tool_from_function,
)
from .files import _existing_file
from .images import VISION_MODELS, _clean_secret, hf_inference_error
from .research import HUB_ID

_FFMPEG = {"brew": "ffmpeg", "apt": "ffmpeg", "conda": "ffmpeg"}
# demuxers a media file may use: containers and raw streams, never playlists, concat lists or SDP
FORMATS = ("mov,matroska,webm,avi,flv,mpegts,mpeg,ogg,wav,mp3,flac,aac,asf,gif,h264,hevc,m4v,ac3,eac3,"
           "aiff,amr,caf,ivf,mpegvideo,w64,wv,au,ape,dts,mjpeg")
VIDEO_OUTPUTS = (".mp4", ".mkv", ".webm", ".mov", ".avi")
AUDIO_OUTPUTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac")
MAX_FRAMES = 64
MAX_DESCRIBE_FRAMES = 16
MAX_CONCAT_CLIPS = 16
MAX_FRAME_WIDTH = 4096
MAX_OUTPUT_BYTES = 500_000_000  # ffmpeg stops writing a clip or a sound file at this size
MAX_VIDEO_SECONDS = 10.0
VIDEO_FPS = 16  # frames per second asked of a video model (a provider may use its own)
VIDEO_TIMEOUT = 600.0  # video generation takes minutes
MAX_TRANSCRIBE_SECONDS = 2 * 3600  # longer audio is refused while it is decoded
TRANSCRIBE_RATE = 16000
MAX_TRANSCRIPT_CHARS = 8_000  # the text and the segments each carry it: both fit in 20 000
HF_VIDEO_MODEL = "Wan-AI/Wan2.2-TI2V-5B"  # served by fal-ai and wavespeed on HF Inference
# the local video path: Wan 2.2 5B in diffusers format, run on the GPU of this computer
LOCAL_VIDEO_MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
# the commit that was tried and checked; a later upstream commit does not run until this is changed
LOCAL_VIDEO_REVISION = "b8fff7315c768468a5333511427288870b2e9635"
LOCAL_VIDEO_FILES = ["*.json", "*.safetensors", "*.txt", "*.model"]  # weights and configs; no pickle, no code
LOCAL_VIDEO_FPS = 24
LOCAL_VIDEO_SIZE = (480, 832)  # height, width (multiples of 32); 512x320 came out with artifacts
LOCAL_VIDEO_STEPS = 25
LOCAL_VIDEO_GUIDANCE = 5.0
LOCAL_VIDEO_NEGATIVE = "blurry, low quality, static"
MAX_LOCAL_VIDEO_SECONDS = 5.0
LOCAL_VIDEO_TIMEOUT = 1800.0  # a call may run this long; a 2 s clip took about 11 minutes on an M2 Max
MIN_LOCAL_VIDEO_GB = 36.0  # free memory needed before loading (MPS: unified memory): the run peaked at 31 GB
MIN_LOCAL_VIDEO_VRAM_GB = 24.0  # free GPU memory needed on CUDA: an estimate from the bf16 weights, not tried
LOCAL_VIDEO_DOWNLOAD_MB = 40_000  # the weights are 32 GiB
LOCAL_VIDEO_DOWNLOAD_COMMAND = f"hf download {LOCAL_VIDEO_MODEL} --revision {LOCAL_VIDEO_REVISION}"
TRANSCRIBE_MODEL_MB = 4000  # a Whisper model whose files are larger is refused (large-v3 is about 3 GB)
WHISPER_FILES = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]
_LANGUAGE = re.compile(r"[a-z]{2,3}")
_WHISPER_SIZE = re.compile(r"[a-z0-9][a-z0-9.\-]*")
MODEL_HELP = ("use a faster-whisper model size such as tiny, base, small, medium or large-v3, or a "
              "Hugging Face model id 'owner/name'")


# ---------------------------------------------------------------------------- ffmpeg helpers
def _input(file: Path) -> list[str]:
    """ffmpeg input arguments for ``file``: only the file and pipe protocols, only media demuxers."""
    return ["-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS, "-i", f"file:{file}"]


def _message(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return lines[-1][:300] if lines else "no message"


async def _ffmpeg(context: ToolContext, args: list[str], what: str) -> None:
    program = system_program("ffmpeg", **_FFMPEG)
    result = await run_process([program, "-nostdin", "-y", "-hide_banner", "-loglevel", "error", *args],
                               context.workspace, context.shell_timeout)
    if result["timed_out"]:
        raise ToolError(f"ffmpeg timed out after {context.shell_timeout:.0f}s while {what}: use a "
                        "shorter clip or raise the step's shell timeout")
    if result["exit_code"] != 0:
        raise ToolError(f"ffmpeg failed while {what}: {_message(result['stderr'])}: check the input "
                        "files and the output name")


async def _probe(context: ToolContext, file: Path, name: str) -> dict[str, Any]:
    """``{duration, video: (width, height) or None, audio: bool}`` of a media file; anything that is
    not an ordinary media container (see :data:`FORMATS`) is a ToolError."""
    program = system_program("ffprobe", **_FFMPEG)
    result = await run_process(
        [program, "-v", "error", "-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS,
         "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json",
         f"file:{file}"], context.workspace, context.shell_timeout)
    try:
        info = json.loads(result["stdout"])
        streams = info["streams"]
        if result["exit_code"] != 0 or not isinstance(streams, list):
            raise ValueError
    except (ValueError, KeyError):
        raise ToolError(f"{name} is not a video or audio file ffmpeg can read: check that it is a "
                        "complete media file (mp4, mkv, webm, mov, avi, wav, mp3 ...)") from None
    video = next(((s.get("width"), s.get("height")) for s in streams if s.get("codec_type") == "video"
                  and s.get("width") and s.get("height")), None)
    try:
        duration = float(info.get("format", {}).get("duration"))
        if not math.isfinite(duration) or duration < 0:
            raise ValueError
    except (TypeError, ValueError):
        raise ToolError(f"cannot tell how long {name} is: re-encode it with video_edit or ffmpeg "
                        "first") from None
    return {"duration": duration, "video": video, "audio": any(s.get("codec_type") == "audio"
                                                              for s in streams)}


def _output_file(context: ToolContext, output: str, allowed: tuple[str, ...]) -> Path:
    dest = context.path(output)
    if dest.suffix.lower() not in allowed:
        raise ToolError(f"output '{output}' must end in {', '.join(allowed)}: the extension picks the "
                        "format")
    if dest.is_dir():
        raise ToolError(f"{output} is a folder: give a file name")
    return dest


def _finite(value: float, name: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        raise ToolError(f"{name} must be a finite number of seconds")
    return float(value)


# ---------------------------------------------------------------------------- video_frames
class VideoFramesResult(TypedDict):
    frames: list[str]


def _frame_times(duration: float, every_seconds: float | None, times: list[float] | None,
                 max_frames: int) -> list[float]:
    if every_seconds is not None and times is not None:
        raise ToolError("give either every_seconds or times, not both")
    if times is not None:
        if not times:
            raise ToolError("times is empty: list the seconds to take frames at")
        found = [_finite(t, "times") for t in times]
        if min(found) < 0 or max(found) > duration:
            raise ToolError(f"times must be between 0 and {duration:.2f} (the video's length in "
                            "seconds)")
    elif every_seconds is not None:
        step = _finite(every_seconds, "every_seconds")
        if step <= 0:
            raise ToolError("every_seconds must be above 0")
        ratio = duration / step
        count = math.ceil(ratio) if math.isfinite(ratio) else math.inf
        if count > max_frames:
            shown = f"{count} frames" if math.isfinite(count) else "too many frames"
            raise ToolError(f"every_seconds={step:g} would give {shown} from this {duration:.1f} s "
                            f"video, over max_frames={max_frames}: raise every_seconds (at least "
                            f"{duration / max_frames:.3g}), or pass times")
        found = [i * step for i in range(count)] or [0.0]
    else:
        found = [(i + 0.5) * duration / max_frames for i in range(max_frames)]
    if len(found) > max_frames:
        raise ToolError(f"{len(found)} times is over max_frames={max_frames}: pass fewer times or raise "
                        "max_frames")
    return found


async def _extract_frames(context: ToolContext, file: Path, duration: float, times: list[float],
                          folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    scale = f"scale=w='min(iw,{MAX_FRAME_WIDTH})':h=-1"
    made: list[Path] = []
    try:
        for i, t in enumerate(times):
            frame = folder / f"frame_{i + 1:04d}.png"
            at = max(0.0, min(t, duration - 0.05))  # a seek at the very end can find no frame
            await _ffmpeg(context, ["-ss", f"{at:.3f}", *_input(file), "-frames:v", "1", "-vf", scale,
                                    "-fs", str(MAX_OUTPUT_BYTES), f"file:{frame}"],
                          f"taking the frame at {t:g} s")
            if not frame.is_file() and t >= duration - 1:
                # the last frame of a video with few frames ends before the seek point; keep the last
                # one decoded from the final seconds
                await _ffmpeg(context, ["-ss", f"{max(0.0, duration - 5):.3f}", *_input(file), "-vf",
                                        scale, "-update", "1", "-fs", str(MAX_OUTPUT_BYTES),
                                        f"file:{frame}"], f"taking the last frame (at {t:g} s)")
            if not frame.is_file():
                raise ToolError(f"ffmpeg found no frame at {t:g} s: ask for a time inside the video")
            made.append(frame)
    except BaseException:
        for frame in made:
            frame.unlink(missing_ok=True)
        raise
    return made


async def _video_file(context: ToolContext, path: str) -> tuple[Path, float]:
    file = _existing_file(context, path)
    info = await _probe(context, file, path)
    if info["video"] is None:
        raise ToolError(f"{path} has no video track: use a video file")
    return file, info["duration"]


async def video_frames(path: str, output_dir: str, every_seconds: float | None = None,
                       times: list[float] | None = None, max_frames: int = 32, *,
                       context: ToolContext) -> VideoFramesResult:
    """Save frames of a video in the workspace as PNG files ``frame_0001.png`` ... in the folder
    ``output_dir`` (made if needed; same-named files are replaced). Choose the frames with
    ``every_seconds`` (one at 0, every_seconds, 2 x every_seconds ...) or ``times`` (a list of seconds);
    with neither, ``max_frames`` frames are spread evenly over the whole video. A request for more than
    ``max_frames`` frames is refused; ``max_frames`` is at most 64. Frames wider than 4096 px are scaled
    down. Returns the frame paths in order. Needs ffmpeg."""
    if not isinstance(max_frames, int) or isinstance(max_frames, bool) or not 1 <= max_frames <= MAX_FRAMES:
        raise ToolError(f"max_frames must be a whole number from 1 to {MAX_FRAMES}")
    if "%" in output_dir:
        raise ToolError("output_dir may not contain '%': ffmpeg reads it as a file name pattern; "
                        "rename the folder")
    folder = context.path(output_dir)
    if folder.exists() and not folder.is_dir():
        raise ToolError(f"{output_dir} is not a folder: give a folder name")
    file, duration = await _video_file(context, path)
    # samefile and IGNORECASE: the default macOS filesystem ignores case
    if folder.is_dir() and file.parent.samefile(folder) and re.fullmatch(
            r"frame_\d{4}\.png", file.name, re.IGNORECASE):
        raise ToolError(f"{path} would be overwritten by the frames: move it, or choose another "
                        "output_dir")
    chosen = _frame_times(duration, every_seconds, times, max_frames)
    made = await _extract_frames(context, file, duration, chosen, folder)
    return {"frames": [str(f.relative_to(context.workspace.resolve())) for f in made]}


# ---------------------------------------------------------------------------- video_edit
class VideoEditResult(TypedDict):
    output: str
    duration: float


def _trim_window(start: float | None, end: float | None, duration: float) -> tuple[float, float | None]:
    if start is None and end is None:
        raise ToolError("trim needs start or end: give the seconds to cut from, to, or both")
    first = _finite(start, "start") if start is not None else 0.0
    last = _finite(end, "end") if end is not None else None
    if not 0 <= first < duration:
        raise ToolError(f"start must be from 0 to below {duration:.2f} (the length in seconds)")
    if last is not None and not first < last <= duration + 0.01:
        raise ToolError(f"end must be above start and at most {duration:.2f} (the length in seconds)")
    return first, last


def _concat_graph(infos: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """The concat filter graph for the clips, and the ``-map`` arguments. Videos are scaled and padded
    to the first clip's size; sound is kept only when every clip has it."""
    count = len(infos)
    with_video = [i["video"] is not None for i in infos]
    if any(with_video) and not all(with_video):
        raise ToolError("concat cannot mix clips with and without video: join only videos, or only "
                        "audio files")
    video = all(with_video)
    audio = all(i["audio"] for i in infos)
    if not video and not audio:
        raise ToolError("the clips have no video and no sound: nothing to join")
    parts: list[str] = []
    labels = ""
    if video:
        width, height = infos[0]["video"]
        width, height = width - width % 2, height - height % 2
    for n in range(count):
        if video:
            parts.append(f"[{n}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
                         f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25,format=yuv420p[v{n}]")
            labels += f"[v{n}]"
        if audio:
            parts.append(f"[{n}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[a{n}]")
            labels += f"[a{n}]"
    out = ("[v]" if video else "") + ("[a]" if audio else "")
    parts.append(f"{labels}concat=n={count}:v={int(video)}:a={int(audio)}{out}")
    maps = [arg for label in ("[v]", "[a]") if label in out for arg in ("-map", label)]
    return ";".join(parts), maps


async def video_edit(action: str, path: str, output: str, start: float | None = None,
                     end: float | None = None, paths: list[str] | None = None, *,
                     context: ToolContext) -> VideoEditResult:
    """Cut, convert or join media in the workspace with ffmpeg; returns the ``output`` path and its
    length in seconds. ``action`` is "trim" (the part of ``path`` from ``start`` to ``end`` seconds,
    either may be left out), "extract_audio" (the sound of a video; ``output`` must be .wav, .mp3, .m4a,
    .flac, .ogg, .opus or .aac) or "concat" (``path`` followed by each of ``paths``, at most 16 clips in
    all; videos are scaled to the first clip's size and the sound is kept only if every clip has it).
    A video ``output`` ends in .mp4, .mkv, .webm, .mov or .avi, which picks the format; an existing
    ``output`` is replaced whole, and it may not be one of the inputs. Output files stop at 500 MB."""
    if action not in ("trim", "extract_audio", "concat"):
        raise ToolError(f"unknown action '{action}': use trim, extract_audio or concat")
    allowed = AUDIO_OUTPUTS if action == "extract_audio" else VIDEO_OUTPUTS + AUDIO_OUTPUTS
    dest = _output_file(context, output, allowed)
    names = [path, *(paths or [])] if action == "concat" else [path]
    if action == "concat":
        if not paths:
            raise ToolError("concat needs paths: list the other clips to join after path")
        if len(names) > MAX_CONCAT_CLIPS:
            raise ToolError(f"concat takes at most {MAX_CONCAT_CLIPS} clips: join them in several steps")
    files = [_existing_file(context, name) for name in names]
    if dest in files:
        raise ToolError(f"output {output} is the same file as an input: choose another name")
    infos = [await _probe(context, f, n) for f, n in zip(files, names, strict=True)]
    limit = ["-fs", str(MAX_OUTPUT_BYTES)]
    if action == "trim":
        first, last = _trim_window(start, end, infos[0]["duration"])
        window = ["-ss", f"{first:.3f}"] if first else []
        args = [*window, *_input(files[0]), *(["-t", f"{last - first:.3f}"] if last is not None else []),
                "-sn", "-dn", *limit]
    elif action == "extract_audio":
        if not infos[0]["audio"]:
            raise ToolError(f"{path} has no audio track: nothing to extract")
        args = [*_input(files[0]), "-vn", *limit]
    else:
        graph, maps = _concat_graph(infos)
        args = [*(a for f in files for a in _input(f)), "-filter_complex", graph, *maps, *limit]
    with part_file(dest, f".part{dest.suffix}") as partial:  # ffmpeg picks the format by the suffix
        await _ffmpeg(context, [*args, f"file:{partial}"], f"running {action}")
        result_info = await _probe(context, partial, output)
    return {"output": output, "duration": round(result_info["duration"], 3)}


# ---------------------------------------------------------------------------- transcribe
class Segment(TypedDict):
    start: float
    end: float
    text: str


class TranscribeResult(TypedDict):
    text: str
    segments: list[Segment]
    truncated: bool


def _whisper_files(hub: Any, repo: str) -> str:
    """The folder of the Whisper model ``repo`` in the Hugging Face cache: the cached copy when there
    is one, else the current commit, downloaded (only the files the model needs)."""
    try:
        return hub.snapshot_download(repo, allow_patterns=WHISPER_FILES, local_files_only=True)
    except hub.errors.LocalEntryNotFoundError:
        pass
    try:
        info = hub.model_info(repo, files_metadata=True)
    except Exception as exc:  # the Hub library raises its own and httpx's exception types
        raise ToolError(f"cannot download the model {repo} from Hugging Face: {_message(str(exc))}: "
                        "check the model name and the network") from None
    size = sum(s.size or 0 for s in info.siblings or []
               if any(fnmatch.fnmatch(s.rfilename, pattern) for pattern in WHISPER_FILES))
    if size > TRANSCRIBE_MODEL_MB * 1024 * 1024:
        raise ToolError(f"the model {repo} is {size / 1024 / 1024:.0f} MB, over the {TRANSCRIBE_MODEL_MB} "
                        "MB limit: pick a smaller model")
    try:
        return hub.snapshot_download(repo, revision=info.sha, allow_patterns=WHISPER_FILES)
    except Exception as exc:  # the Hub library raises its own and httpx's exception types
        raise ToolError(f"cannot download the model {repo} from Hugging Face: {_message(str(exc))}: "
                        "check the model name and the network") from None


def _decode_audio(file: Path, deadline: float) -> Any:
    """The sound of ``file`` as 16 kHz mono float32 samples, decoded here (not by faster-whisper) so
    that only the file protocol and ordinary media containers (:data:`FORMATS`) can be opened: a
    playlist or concat list that names other files is refused. The samples are counted as they are
    decoded (a container's own length can lie), so audio over ``MAX_TRANSCRIBE_SECONDS`` or past the
    ``deadline`` stops the decoding."""
    av = lazy_import("av", "audio", "transcribing speech")
    import numpy as np

    options = {"protocol_whitelist": "file,pipe", "format_whitelist": FORMATS}
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=TRANSCRIBE_RATE)
    limit = int(MAX_TRANSCRIBE_SECONDS * TRANSCRIBE_RATE)
    chunks: list[Any] = []
    total = 0

    def keep(frames: list[Any]) -> None:
        nonlocal total
        for f in frames:
            chunk = f.to_ndarray().reshape(-1)
            total += len(chunk)
            if total > limit:
                raise ToolError(f"{file.name} is over {MAX_TRANSCRIBE_SECONDS / 3600:g} hours of sound: "
                                "cut it into shorter parts with video_edit and transcribe each")
            chunks.append(chunk)

    with av.open(f"file:{file}", mode="r", options=options) as container:
        if not container.streams.audio:
            raise ToolError(f"{file.name} has no audio track: use a file with sound")
        for frame in container.decode(audio=0):
            if time.monotonic() > deadline:
                raise ToolError("transcription timed out while reading the audio: use a shorter clip "
                                "or raise the step's shell timeout")
            keep(resampler.resample(frame))
        keep(resampler.resample(None))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _transcribe(file: Path, repo: str, language: str | None, deadline: float) -> tuple[list[Segment], bool]:
    hub = lazy_import("huggingface_hub", "audio", "transcribing speech")
    whisper = lazy_import("faster_whisper", "audio", "transcribing speech")
    samples = _decode_audio(file, deadline)
    folder = _whisper_files(hub, repo)
    model = whisper.WhisperModel(folder, device="auto", compute_type="int8")
    segments: list[Segment] = []
    size = 0
    found, _info = model.transcribe(samples, language=language)
    for seg in found:
        if time.monotonic() > deadline:
            raise ToolError("transcription timed out: use a shorter clip or raise the step's shell "
                            "timeout")
        text = seg.text.strip()
        if size + len(text) > MAX_TRANSCRIPT_CHARS:
            return segments, True
        size += len(text) + 1
        segments.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": text})
    return segments, False


async def transcribe(path: str, model: str = "base", language: str | None = None, *,
                     context: ToolContext) -> TranscribeResult:
    """Write down the speech in an audio or video file with faster-whisper, running on this computer.
    ``model`` is a faster-whisper size ("tiny", "base" (default), "small", "medium", "large-v3",
    "turbo" ...; bigger is slower and more accurate) or a Hugging Face model id "owner/name" in
    CTranslate2 format; the first use downloads it into the Hugging Face cache (a model over 4000 MB is
    refused). ``language`` is a code
    such as "en" (default: detected). Returns ``text``, the ``segments`` with their start and end in
    seconds, and ``truncated`` when the first 8000 characters were not all of it (transcribe a shorter
    clip, cut out with video_edit, to read the rest). Silence gives an empty text."""
    file = _existing_file(context, path)
    if language is not None and not _LANGUAGE.fullmatch(language):
        raise ToolError(f"bad language '{language}': use a Whisper language code such as en or de")
    repo = _whisper_repo(model)
    deadline = time.monotonic() + context.shell_timeout
    try:
        async with asyncio.timeout(context.shell_timeout):  # the download and model load too
            segments, truncated = await asyncio.to_thread(_transcribe, file, repo, language, deadline)
    except ToolError:
        raise
    except TimeoutError:
        raise ToolError(f"transcription timed out after {context.shell_timeout:g} s: use a shorter clip "
                        "(cut one out with video_edit) or a smaller model") from None
    except Exception as exc:  # PyAV, CTranslate2 and the Hub library raise their own exception types
        raise ToolError(f"cannot transcribe {path}: {_message(str(exc))}: check that it is an audio or "
                        "video file with sound") from None
    return {"text": " ".join(s["text"] for s in segments), "segments": segments, "truncated": truncated}


def _whisper_repo(model: str) -> str:
    """The Hub repository of a faster-whisper model name or id."""
    if HUB_ID.fullmatch(model):
        return model
    if _WHISPER_SIZE.fullmatch(model):
        sizes = lazy_import("faster_whisper.utils", "audio", "transcribing speech")._MODELS
        if model in sizes:
            return sizes[model]
        raise ToolError(f"unknown model '{model}': {MODEL_HELP} (sizes: {', '.join(sizes)})")
    raise ToolError(f"bad model '{model}': {MODEL_HELP}")


# ---------------------------------------------------------------------------- describe_video
class DescribeVideoResult(TypedDict):
    answer: str


async def describe_video(path: str, question: str, frames: int = 8, *,
                         context: ToolContext) -> DescribeVideoResult:
    """Answer a question about a video: ``frames`` frames spread evenly over it (1 to 16, default 8)
    are shown, with the time of each, to the model of the step that calls this tool, and its reply is
    returned as ``answer``. The model must accept images (see view_image) and sees only the frames
    and the question, not the conversation; it reads no sound (use transcribe for speech). Each call
    sends the frames to the model's provider and may cost money. Needs ffmpeg."""
    if not context.model:
        raise ToolError("describe_video works only in agent steps, where it asks the step's model")
    if not context.model_accepts_images:
        raise ToolError(f"model {context.model} does not accept images; use a vision model such as "
                        f"{VISION_MODELS}")
    if not question.strip():
        raise ToolError("question is empty: say what you want to know about the video")
    if not isinstance(frames, int) or isinstance(frames, bool) or not 1 <= frames <= MAX_DESCRIBE_FRAMES:
        raise ToolError(f"frames must be a whole number from 1 to {MAX_DESCRIBE_FRAMES}")
    file, duration = await _video_file(context, path)
    times = [(i + 0.5) * duration / frames for i in range(frames)]
    from ..providers import ProviderError, open_session  # not at the top: providers imports the tools

    scratch = context.path(f".scratch/run/video-{uuid.uuid4().hex[:8]}")
    try:
        images = await _extract_frames(context, file, duration, times, scratch)
        lines = "\n".join(f"{image.name}: at {t:.1f} s" for image, t in zip(images, times, strict=True))
        prompt = (f"These {frames} frames are evenly spread over a {duration:.1f} s video, in order:\n"
                  f"{lines}\n\n{question}")
        try:
            session = open_session(context.model, "", [])
            session.add_user(prompt, images)
            async with asyncio.timeout(context.shell_timeout):
                reply = await session.step(allow_tools=False, schema=None)
        except ProviderError as exc:
            raise ToolError(f"asking {context.model} failed: {exc}: check the provider's configuration "
                            "and API key") from exc
        except TimeoutError:
            raise ToolError(f"{context.model} did not answer within {context.shell_timeout:g} s: use "
                            "fewer frames or a faster model, or raise the step's shell timeout") from None
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {"answer": _truncate(reply.text)}


# ---------------------------------------------------------------------------- generate_video
class GenerateVideoResult(TypedDict):
    output: str
    model: str
    revision: NotRequired[str]  # the commit of the model that was run (local path only)


def _hf_video(prompt: str, model: str, token: str, seconds: float, timeout: float) -> bytes:
    hub = lazy_import("huggingface_hub", "video", "generating videos")

    client = hub.InferenceClient(token=token, timeout=timeout)
    try:
        return client.text_to_video(prompt, model=model, num_frames=round(seconds * VIDEO_FPS))
    except Exception as exc:  # the Hub library raises its own and httpx's exception types
        raise hf_inference_error(exc, "video generation", timeout) from None


def _is_local_video(model: str | None) -> bool:
    return model in ("local", LOCAL_VIDEO_MODEL)


def _local_frames(seconds: float) -> int:
    """The frame count nearest ``seconds`` at 24 fps that the model accepts (4k + 1, at least 5)."""
    return max(5, 4 * round((seconds * LOCAL_VIDEO_FPS - 1) / 4) + 1)


def _local_device() -> str | None:
    """``mps`` or ``cuda`` when this computer has that GPU, else None."""
    torch = lazy_import("torch", "video-local", "generating videos on this computer")
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else None


def _check_local_video(context: ToolContext, length: float) -> str:
    """Refuse a local run that cannot succeed, before anything is loaded; returns the device."""
    if length > MAX_LOCAL_VIDEO_SECONDS:
        raise ToolError(f"seconds must be at most {MAX_LOCAL_VIDEO_SECONDS:g} for the local model: ask for "
                        "a shorter video")
    device = _local_device()
    if device is None:
        raise ToolError("local video generation needs a GPU (MPS or CUDA): use the hosted path (leave "
                        "model out)")
    if device == "cuda":  # the weights live in GPU memory, which system RAM says nothing about
        torch = lazy_import("torch", "video-local", "generating videos on this computer")
        available, need, what = torch.cuda.mem_get_info()[0], MIN_LOCAL_VIDEO_VRAM_GB, "GPU memory"
    else:  # MPS shares the computer's memory
        available = lazy_import("psutil", "video-local", "checking free memory").virtual_memory().available
        need, what = MIN_LOCAL_VIDEO_GB, "memory"
    if available < need * 1024**3:
        raise ToolError(f"local video generation needs about {need:g} GB of free {what} but "
                        f"{available / 1024**3:.0f} GB is available: free {what} (unload a model in LM "
                        "Studio or Ollama, close large programs), or use the hosted path")
    return device


def _local_snapshot() -> str:
    """The folder of the pinned commit's safetensors and configs in the Hugging Face cache. Nothing is
    downloaded: a tool call must not start a 32 GiB download, so the user downloads the model once."""
    hub = lazy_import("huggingface_hub", "video-local", "generating videos on this computer")
    try:
        return hub.snapshot_download(LOCAL_VIDEO_MODEL, revision=LOCAL_VIDEO_REVISION,
                                     allow_patterns=LOCAL_VIDEO_FILES, local_files_only=True)
    except hub.errors.LocalEntryNotFoundError:
        raise ToolError(f"{LOCAL_VIDEO_MODEL} is not downloaded: download it once (about 32 GiB) with "
                        f"`{LOCAL_VIDEO_DOWNLOAD_COMMAND}`, then try again") from None


def _local_video(prompt: str, snapshot: str, device: str, frames: int, partial: Path,
                 deadline: float) -> None:
    """Run the model in diffusers and write the frames to ``partial`` (in a worker thread)."""
    torch = lazy_import("torch", "video-local", "generating videos on this computer")
    diffusers = lazy_import("diffusers", "video-local", "generating videos on this computer")
    av = lazy_import("av", "video-local", "writing the video")
    # from_pretrained gets the absolute path of the pinned snapshot, which it can only read; it never
    # runs code from the repository (no trust_remote_code)
    vae = pipe = None
    try:
        vae = diffusers.AutoencoderKLWan.from_pretrained(snapshot, subfolder="vae", torch_dtype=torch.float32,
                                                         use_safetensors=True, local_files_only=True)
        pipe = diffusers.WanPipeline.from_pretrained(snapshot, vae=vae, torch_dtype=torch.bfloat16,
                                                     use_safetensors=True, local_files_only=True).to(device)

        def stop_when_late(pipeline: Any, step: int, timestep: Any, kwargs: dict) -> dict:
            if time.monotonic() > deadline:  # a timed-out call must not leave the GPU busy for minutes
                raise TimeoutError
            return kwargs

        height, width = LOCAL_VIDEO_SIZE
        video = pipe(prompt=prompt, negative_prompt=LOCAL_VIDEO_NEGATIVE, height=height, width=width,
                     num_frames=frames, guidance_scale=LOCAL_VIDEO_GUIDANCE,
                     num_inference_steps=LOCAL_VIDEO_STEPS, output_type="np",
                     callback_on_step_end=stop_when_late).frames[0]
    finally:
        # the pipeline is not kept between calls: it holds about 31 GB
        del pipe, vae
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        else:
            torch.cuda.empty_cache()
    pixels = (video.clip(0, 1) * 255).round().astype("uint8")
    with av.open(str(partial), "w") as container:
        stream = container.add_stream("libx264", rate=LOCAL_VIDEO_FPS)
        stream.width, stream.height, stream.pix_fmt = pixels.shape[2], pixels.shape[1], "yuv420p"
        for picture in pixels:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        container.mux(stream.encode())


async def _generate_local_video(context: ToolContext, prompt: str, output: str, dest: Path,
                                length: float) -> GenerateVideoResult:
    device = _check_local_video(context, length)
    hub = lazy_import("huggingface_hub", "video-local", "generating videos on this computer")
    from .hf import pinned_safetensors_model

    # a network lookup (bounded by the Hub library's own timeouts): off the event loop
    await asyncio.to_thread(pinned_safetensors_model, hub, LOCAL_VIDEO_MODEL, "local video generation",
                            LOCAL_VIDEO_DOWNLOAD_MB, LOCAL_VIDEO_REVISION)
    snapshot = await asyncio.to_thread(_local_snapshot)
    timeout = max(context.shell_timeout, LOCAL_VIDEO_TIMEOUT)
    deadline = time.monotonic() + timeout
    with part_file(dest, f".part{dest.suffix}") as partial:
        try:
            async with asyncio.timeout(timeout):
                await asyncio.to_thread(_local_video, prompt, snapshot, device,
                                        _local_frames(length), partial, deadline)
        except TimeoutError:
            raise ToolError(f"local video generation timed out after {timeout:g} s: ask for a shorter "
                            "video, or use the hosted path") from None
        except (ImportError, RuntimeError, ValueError, OSError) as exc:  # torch and diffusers errors
            # `from None`: the traceback would keep the pipeline's frames, and about 31 GB, alive
            raise ToolError(f"local video generation failed: {exc}: check the memory and the "
                            "video-local extra, or use the hosted path") from None
        await _probe(context, partial, "the generated video")
    return {"output": output, "model": LOCAL_VIDEO_MODEL, "revision": LOCAL_VIDEO_REVISION}


async def generate_video(prompt: str, output: str, model: str | None = None, seconds: float = 4, *,
                         context: ToolContext) -> GenerateVideoResult:
    """Make a short video from a text prompt with a model on Hugging Face Inference and save it to
    ``output`` (.mp4, .mkv, .webm, .mov or .avi). This sends the prompt to an outside service, needs
    HF_TOKEN in the environment, takes minutes and may cost money. ``model`` is a Hugging Face model
    id "owner/name" (default Wan-AI/Wan2.2-TI2V-5B); ``seconds`` (above 0, at most 10) is the length
    asked for, which a provider may round. Returns the model that made the video.

    ``model="local"`` (or ``Wan-AI/Wan2.2-TI2V-5B-Diffusers``) runs Wan 2.2 5B on this computer instead:
    832x480 at 24 fps, ``seconds`` rounded to a frame count the model takes, at most 5. It needs a GPU
    (Apple MPS or CUDA), about 36 GB of free memory and the model's weights downloaded beforehand (32
    GiB, once: ``hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --revision
    b8fff7315c768468a5333511427288870b2e9635``; the tool never downloads them), and takes about 10
    minutes (a call may run up to 30 minutes, whatever the shell timeout); nothing is sent out but a
    lookup of the model's files on the Hub. The result also has the model's ``revision`` (commit) that
    was run. Needs the ``video-local`` extra."""
    if not prompt.strip():
        raise ToolError("prompt is empty: describe the video you want")
    length = _finite(seconds, "seconds")
    if not 0 < length <= MAX_VIDEO_SECONDS:
        raise ToolError(f"seconds must be above 0 and at most {MAX_VIDEO_SECONDS:g}: ask for a shorter "
                        "video")
    if model is not None and not _is_local_video(model) and not HUB_ID.fullmatch(model):
        raise ToolError(f"bad model '{model}': use a Hugging Face model id 'owner/name' (not a URL)")
    dest = _output_file(context, output, VIDEO_OUTPUTS)
    if _is_local_video(model):
        return await _generate_local_video(context, prompt, output, dest, length)
    token = _clean_secret("HF_TOKEN")
    if not token:
        raise ToolError("generate_video needs HF_TOKEN: set it in the environment to a Hugging Face "
                        "token that can use Inference Providers")
    name = model or HF_VIDEO_MODEL
    timeout = max(context.fetch_timeout, VIDEO_TIMEOUT)
    try:
        async with asyncio.timeout(timeout):
            data = await asyncio.to_thread(_hf_video, prompt, name, token, length, timeout)
    except TimeoutError:
        raise ToolError(f"video generation timed out after {timeout:g} s: try a shorter video or "
                        "another model") from None
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_OUTPUT_BYTES:
        raise ToolError("Hugging Face returned no usable video: try again, or use another model")
    try:
        with part_file(dest, f".part{dest.suffix}") as partial:
            partial.write_bytes(data)
            await _probe(context, partial, "the generated video")
    except ToolError as exc:
        raise ToolError(f"Hugging Face returned something that is not a video ({exc}): try again, or "
                        "use another model") from None
    return {"output": output, "model": name}


TOOLS: list[ToolSpec] = [tool_from_function("transcribe", transcribe),
                         tool_from_function("video_frames", video_frames),
                         tool_from_function("video_edit", video_edit),
                         tool_from_function("describe_video", describe_video),
                         tool_from_function("generate_video", generate_video)]
CODE: set[str] = set()  # fixed programs and the step's own model: no code of the caller's runs


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "transcribe": ("audio",),
    "generate_video": ("video", "video-local"),
}
PROGRAMS: dict[str, tuple[str, ...]] = {
    "video_frames": ("ffmpeg", "ffprobe"),
    "video_edit": ("ffmpeg", "ffprobe"),
    "describe_video": ("ffmpeg", "ffprobe"),
    "generate_video": ("ffprobe",),
}
