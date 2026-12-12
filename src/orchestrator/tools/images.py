"""Image tools: view_image shows a workspace image to the step's model; image_edit resizes, crops,
rotates and converts; ocr reads text; generate_image makes a picture from a prompt.

view_image only registers the image on ``context.attach_images``; the agent loop sends it to the
model after the tool's result, in the provider's image format (see :func:`encoded_image`).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import dataclasses
import io
import math
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any, TypedDict

from .._lazy import lazy_import
from ..runlog import redact, secrets_in_environment
from .core import ToolContext, ToolError, ToolSpec, system_program, tool_from_function
from .files import _existing_file
from .research import HUB_ID
from .web import _network

MAX_SIDE = 1568  # images with a longer side are scaled down before they are sent
SENDABLE = {"PNG": "image/png", "JPEG": "image/jpeg", "GIF": "image/gif", "WEBP": "image/webp"}
VISION_MODELS = "anthropic:claude-sonnet-5-5 or lmstudio:qwen/qwen4-35b-a3b"
HF_IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"  # served by fal-ai and wavespeed on HF Inference
OPENAI_IMAGE_MODEL = "gpt-image-2"  # gpt-image-1 and the DALL-E models are retired
OPENAI_IMAGES_URL = "https://api.openai.com/v1/images/generations"
MIN_GENERATE_SECONDS = 120.0  # image generation is slower than the usual fetch timeout
# raster formats Pillow decodes itself; never EPS, PS or PDF, which Pillow hands to Ghostscript
OPEN_FORMATS = ["PNG", "JPEG", "GIF", "WEBP", "BMP", "DIB", "TIFF", "ICO", "PPM", "TGA", "PCX", "QOI"]
_OPENAI_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]*")  # a name, never a URL
_LANGUAGE = re.compile(r"[A-Za-z0-9_]+(\+[A-Za-z0-9_]+)*")
_TESSERACT = {"brew": "tesseract", "apt": "tesseract-ocr", "conda": "tesseract"}


def _pil_image():
    from .._lazy import lazy_import

    return lazy_import("PIL.Image", "images", "reading images")


def encoded_image(path: Path) -> tuple[str, str]:
    """(media type, base64 data) of an image as it is sent to a model: the file itself when it is
    PNG, JPEG, GIF or WebP and fits in ``MAX_SIDE``; otherwise scaled down to fit (keeping its aspect
    ratio) and saved as JPEG if it was one, else PNG."""
    image_module = _pil_image()
    with image_module.open(path, formats=OPEN_FORMATS) as img:
        if img.format in SENDABLE and max(img.size) <= MAX_SIDE:
            return SENDABLE[img.format], base64.b64encode(path.read_bytes()).decode()
        fmt = "JPEG" if img.format == "JPEG" else "PNG"
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        modes = ("RGB", "L") if fmt == "JPEG" else ("RGB", "RGBA", "L", "LA", "P", "1")
        out = img if img.mode in modes else img.convert("RGB" if fmt == "JPEG" else "RGBA")
        buffer = io.BytesIO()
        out.save(buffer, fmt)
    return SENDABLE[fmt], base64.b64encode(buffer.getvalue()).decode()


class ViewImageResult(TypedDict):
    path: str
    width: int
    height: int
    attached: bool


def view_image(path: str, context: ToolContext) -> ViewImageResult:
    """Look at an image file in the workspace (PNG, JPEG, GIF, WebP, or another format Pillow reads).
    The image is shown to you right after this result; images larger than 1568 px on the long side
    are scaled down first. Returns the original width and height in pixels."""
    if not context.model:
        raise ToolError("view_image works only in agent steps, where it shows the image to the step's model")
    if not context.model_accepts_images:
        raise ToolError(f"model {context.model} does not accept images; use a vision model such as "
                        f"{VISION_MODELS}")
    file = context.path(path)
    if not file.is_file():
        raise ToolError(f"no such file: {path}")
    image_module = _pil_image()
    try:
        with image_module.open(file, formats=OPEN_FORMATS) as img:
            width, height = img.size
    except image_module.UnidentifiedImageError as exc:
        raise ToolError(f"{path} is not an image in a supported format ({', '.join(OPEN_FORMATS)}): "
                        "convert it first") from exc
    context.attach_images.append(file)
    return {"path": path, "width": width, "height": height, "attached": True}


# ---------------------------------------------------------------------------- shared helpers
def _open_image(file: Path, name: str):
    """Open (and decode the header of) an image. Pillow's pixel limit stays on: a decompression
    bomb, which Pillow only warns about up to twice the limit, is a ToolError."""
    image_module = _pil_image()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", image_module.DecompressionBombWarning)
            return image_module.open(file, formats=OPEN_FORMATS)
    except (image_module.DecompressionBombWarning, image_module.DecompressionBombError):
        raise ToolError(f"{name} has too many pixels (over {image_module.MAX_IMAGE_PIXELS:,}): "
                        "use a smaller image") from None
    except image_module.UnidentifiedImageError:
        raise ToolError(f"{name} is not an image in a supported format ({', '.join(OPEN_FORMATS)}): "
                        "convert it first") from None
    except (OSError, SyntaxError, ValueError, TypeError) as exc:
        raise ToolError(f"cannot read {name}: {exc}") from exc


def _decoded(data: bytes, source: str):
    """The image in ``data`` (fully decoded), or a ToolError when ``source`` sent something else."""
    image_module = _pil_image()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", image_module.DecompressionBombWarning)
            img = image_module.open(io.BytesIO(data), formats=OPEN_FORMATS)
            img.load()
    except (OSError, SyntaxError, ValueError, image_module.DecompressionBombWarning,
            image_module.DecompressionBombError):  # UnidentifiedImageError is an OSError
        raise ToolError(f"{source} returned something that is not an image: try again, or use "
                        "another model") from None
    return img


def _format_for(output: str, fmt: str | None) -> str:
    """Pillow's name of the format to write: ``fmt`` if given, else that of the output's extension."""
    image_module = _pil_image()
    image_module.init()
    if fmt:
        name = {"JPG": "JPEG", "TIF": "TIFF"}.get(fmt.upper(), fmt.upper())
        if name not in image_module.SAVE:
            raise ToolError(f"unknown image format '{fmt}': use one of "
                            f"{', '.join(sorted(image_module.SAVE))}")
        return name
    name = image_module.registered_extensions().get(Path(output).suffix.lower())
    if name not in image_module.SAVE:
        raise ToolError(f"cannot tell the image format from '{output}': give the output a known "
                        "extension such as .png or .jpg, or pass format")
    return name


def _save_image(img, dest: Path, fmt: str) -> None:
    """Write ``img`` to ``dest`` as ``fmt`` through a fresh temporary file, so a failure leaves nothing
    (and an existing ``dest`` is replaced whole)."""
    if fmt == "JPEG" and img.mode not in ("RGB", "L", "CMYK"):
        img = img.convert("RGB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    partial = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as out:
            img.save(out, fmt)
        os.chmod(partial, 0o644)
        os.replace(partial, dest)
    except (OSError, ValueError, KeyError) as exc:
        raise ToolError(f"cannot save the image as {fmt}: {exc}: choose another format") from exc
    finally:
        partial.unlink(missing_ok=True)


def _ints(value: list[int], count: int, name: str, what: str) -> list[int]:
    if len(value) != count or not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        raise ToolError(f"{name} must be {what}: pass {count} whole numbers")
    return value


# ---------------------------------------------------------------------------- image_edit
class ImageEditResult(TypedDict):
    output: str
    width: int
    height: int


def image_edit(path: str, output: str, resize: list[int] | None = None, crop: list[int] | None = None,
               rotate: float | None = None, format: str | None = None, *,
               context: ToolContext) -> ImageEditResult:
    """Edit an image in the workspace and save the result to ``output``. Edits apply in this order:
    ``crop`` [left, top, right, bottom] in pixels (inside the image), ``resize`` [width, height] (the
    exact size, so the aspect ratio changes unless you keep it), then ``rotate`` by degrees
    counter-clockwise (the canvas grows to hold the whole picture). With none of them the file is just
    converted. The output format comes from the ``output`` extension, or from ``format`` (such as
    "png", "jpeg", "webp") which wins. ``output`` may be the same file as ``path``, which replaces it;
    any other existing ``output`` is replaced too. Images with more pixels than Pillow's safety limit
    (about 89 million) are refused."""
    src = _existing_file(context, path)
    dest = context.path(output)
    if dest.is_dir():
        raise ToolError(f"{output} is a folder: give a file name")
    fmt = _format_for(output, format)
    limit = _pil_image().MAX_IMAGE_PIXELS
    if crop is not None:
        _ints(crop, 4, "crop", "[left, top, right, bottom]")
    if resize is not None:
        _ints(resize, 2, "resize", "[width, height]")
        if min(resize) <= 0:
            raise ToolError("resize sizes must be above 0: pass [width, height] in pixels")
        if limit and resize[0] * resize[1] > limit:
            raise ToolError(f"resize to {resize[0]}x{resize[1]} is over the {limit:,}-pixel limit: "
                            "ask for a smaller size")
    with _open_image(src, path) as opened:
        if crop is not None:
            left, top, right, bottom = crop
            if not (0 <= left < right <= opened.width and 0 <= top < bottom <= opened.height):
                raise ToolError(f"crop {crop} is not inside the {opened.width}x{opened.height} image: "
                                "pass [left, top, right, bottom] with left < right and top < bottom")
        try:
            img = opened.crop(tuple(crop)) if crop is not None else opened.copy()
        except OSError as exc:
            raise ToolError(f"cannot read {path}: {exc}") from exc
    if resize is not None:
        img = img.resize((resize[0], resize[1]))
    if rotate:
        if not math.isfinite(rotate):
            raise ToolError("rotate must be a finite number of degrees")
        radians = math.radians(rotate)
        cos, sin = abs(math.cos(radians)), abs(math.sin(radians))
        if limit and (img.width * cos + img.height * sin) * (img.width * sin + img.height * cos) > limit:
            raise ToolError(f"rotating by {rotate:g} degrees would pass the {limit:,}-pixel limit: "
                            "resize the image first")
        img = img.rotate(rotate, expand=True)
    _save_image(img, dest, fmt)
    return {"output": output, "width": img.width, "height": img.height}


# ---------------------------------------------------------------------------- ocr
class OcrResult(TypedDict):
    text: str


def ocr(path: str, language: str = "eng", *, context: ToolContext) -> OcrResult:
    """Read the text in an image with Tesseract. ``language`` is a Tesseract language code such as
    "eng" or "deu"; join several with "+" ("eng+fra"). The result is "" when the image holds no
    readable text. Scans, screenshots and photos of printed text work best at a high resolution."""
    file = _existing_file(context, path)
    program = system_program("tesseract", **_TESSERACT)
    if not _LANGUAGE.fullmatch(language):
        raise ToolError(f"bad language '{language}': use Tesseract codes such as eng, or eng+fra")
    pytesseract = lazy_import("pytesseract", "images", "reading text in images")
    pytesseract.pytesseract.tesseract_cmd = program
    try:
        available = set(pytesseract.get_languages())
        missing = [lang for lang in language.split("+") if lang not in available]
        if missing:
            raise ToolError(f"language {', '.join(missing)} is not installed for Tesseract "
                            f"(installed: {', '.join(sorted(available))}): install it with `brew install "
                            "tesseract-lang` (macOS) or `apt-get install -y tesseract-ocr-<code>`")
        with _open_image(file, path) as img:
            text = pytesseract.image_to_string(img, lang=language, timeout=context.shell_timeout)
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError, RuntimeError) as exc:
        raise ToolError(f"tesseract failed on {path}: {exc}: check that the image is readable") from exc
    return {"text": text.strip()}


# ---------------------------------------------------------------------------- generate_image
class GenerateImageResult(TypedDict):
    output: str
    model: str


def _clean_secret(name: str) -> str | None:
    """The environment variable ``name`` without surrounding whitespace; a value with control
    characters left (it would end up in a request header) is refused, naming only the variable."""
    value = os.environ.get(name, "").strip()
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ToolError(f"{name} contains control characters: set it to the bare key")
    return value or None


def _generation_provider(model: str | None) -> tuple[str, str, str]:
    """(provider, model name, token) from the model argument and the environment."""
    hf, openai = (_clean_secret(n) for n in ("HF_TOKEN", "OPENAI_API_KEY"))
    if model is None:
        if hf:
            return "hf", HF_IMAGE_MODEL, hf
        if openai:
            return "openai", OPENAI_IMAGE_MODEL, openai
        raise ToolError("generate_image needs an API key: set HF_TOKEN (Hugging Face Inference) or "
                        "OPENAI_API_KEY (OpenAI) in the environment")
    if model.startswith("openai:"):
        if not openai:
            raise ToolError(f"model {model} needs OPENAI_API_KEY: set it in the environment")
        name = model.removeprefix("openai:")
        if not _OPENAI_MODEL.fullmatch(name):
            raise ToolError(f"bad OpenAI model name '{name}': use a plain name such as {OPENAI_IMAGE_MODEL}")
        return "openai", name, openai
    if not HUB_ID.fullmatch(model):
        raise ToolError(f"bad model '{model}': use a Hugging Face model id 'owner/name' (not a URL), "
                        f"or 'openai:<model>'")
    if not hf:
        raise ToolError(f"model {model} is served by Hugging Face Inference and needs HF_TOKEN: set it "
                        "in the environment, or use an 'openai:<model>' model")
    return "hf", model, hf


def hf_inference_error(exc: Exception, what: str, timeout: float, credits_hint: str = "") -> ToolError:
    """The ToolError for a failed Hugging Face Inference call (``what`` is "image generation" ...);
    nothing of ``exc`` but its HTTP status or a redacted message is shown. ``credits_hint`` is added
    to the HTTP 402 advice."""
    from huggingface_hub import errors

    if isinstance(exc, errors.HfHubHTTPError):
        status = exc.response.status_code if exc.response is not None else 0
        fixes = {401: "check HF_TOKEN", 402: "the account is out of Inference credits: add credits"
                 + credits_hint, 403: "the token may not call this model",
                 404: "no such model, or no provider serves it: pick another model",
                 429: "rate limited: wait and retry"}
        return ToolError(f"Hugging Face {what} failed (HTTP {status}): "
                         f"{fixes.get(status, 'try again later')}")
    if isinstance(exc, errors.InferenceTimeoutError | TimeoutError):
        return ToolError(f"Hugging Face {what} timed out after {timeout:g} s: try again or "
                         "use a faster model")
    return ToolError(f"Hugging Face {what} failed: {redact(str(exc), secrets_in_environment())}"
                     ": check the model name")


def _hf_generate(prompt: str, model: str, token: str, width: int, height: int, timeout: float):
    hub = lazy_import("huggingface_hub", "images", "generating images")
    from huggingface_hub import errors

    client = hub.InferenceClient(token=token, timeout=timeout)
    try:
        return client.text_to_image(prompt, model=model, width=width, height=height)
    except (errors.HfHubHTTPError, errors.InferenceTimeoutError, TimeoutError, ValueError, OSError) as exc:
        raise hf_inference_error(exc, "image generation", timeout,
                                 " or use an OPENAI_API_KEY model") from None


async def _openai_generate(context: ToolContext, prompt: str, model: str, token: str, size: str) -> bytes:
    async with _network(context, "OpenAI image generation") as client:
        resp = await client.post(OPENAI_IMAGES_URL, headers={"Authorization": f"Bearer {token}"},
                                 json={"model": model, "prompt": prompt, "size": size, "n": 1})
    try:
        body: Any = resp.json()
    except ValueError:
        body = {}
    if resp.status_code >= 400:
        detail = body.get("error", {}).get("message", "") if isinstance(body, dict) else ""
        detail = redact(str(detail), secrets_in_environment())
        raise ToolError(f"OpenAI image generation failed (HTTP {resp.status_code}): {detail[:300]}: "
                        "check OPENAI_API_KEY, the model name and the size")
    try:
        return base64.b64decode(body["data"][0]["b64_json"], validate=True)
    except (KeyError, IndexError, TypeError, binascii.Error):
        raise ToolError("OpenAI image generation returned no image: try again, or use another "
                        "model") from None


async def generate_image(prompt: str, output: str, model: str | None = None, size: str = "1024x1024", *,
                         context: ToolContext) -> GenerateImageResult:
    """Make a picture from a text prompt and save it to ``output`` (the format follows its extension).
    This sends the prompt to an outside service and may cost money. ``model`` None picks a provider
    by the key that is set: HF_TOKEN uses Hugging Face Inference (FLUX.1-schnell), else OPENAI_API_KEY
    uses OpenAI (gpt-image-2). Name a Hugging Face model as "owner/name", or an OpenAI one as
    "openai:<model>". ``size`` is "<width>x<height>" in pixels; the provider may accept only some sizes.
    Returns the model that made the image."""
    if not prompt.strip():
        raise ToolError("prompt is empty: describe the picture you want")
    match = re.fullmatch(r"(\d+)x(\d+)", size.strip().lower())
    if not match or 0 in (int(match[1]), int(match[2])):
        raise ToolError(f"bad size '{size}': use <width>x<height> in pixels, such as 1024x1024")
    width, height = int(match[1]), int(match[2])
    dest = context.path(output)
    if dest.is_dir():
        raise ToolError(f"{output} is a folder: give a file name")
    fmt = _format_for(output, None)
    provider, name, token = _generation_provider(model)
    long_context = dataclasses.replace(
        context, fetch_timeout=max(context.fetch_timeout, MIN_GENERATE_SECONDS))
    timeout = long_context.fetch_timeout
    if provider == "hf":
        try:
            async with asyncio.timeout(timeout):
                img = await asyncio.to_thread(_hf_generate, prompt, name, token, width, height, timeout)
        except TimeoutError:
            raise ToolError(f"image generation timed out after {timeout:g} s: try again or use a faster "
                            "model") from None
        img = _decoded(_png_bytes(img), "Hugging Face")
        used = name
    else:
        data = await _openai_generate(long_context, prompt, name, token, f"{width}x{height}")
        img = _decoded(data, "OpenAI")
        used = f"openai:{name}"
    _save_image(img, dest, fmt)
    return {"output": output, "model": used}


def _png_bytes(img) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, "PNG")
    return buffer.getvalue()


TOOLS: list[ToolSpec] = [tool_from_function("view_image", view_image),
                         tool_from_function("image_edit", image_edit),
                         tool_from_function("ocr", ocr),
                         tool_from_function("generate_image", generate_image)]
CODE: set[str] = set()


# what the tools need: optional libraries (the extras of pyproject.toml, imported with lazy_import)
# and programs that must be installed (found with system_program); tests/test_docs.py checks them
EXTRAS: dict[str, tuple[str, ...]] = {
    "view_image": ("images",),
    "image_edit": ("images",),
    "ocr": ("images",),
    "generate_image": ("images",),
}
PROGRAMS: dict[str, tuple[str, ...]] = {
    "ocr": ("tesseract",),
}
