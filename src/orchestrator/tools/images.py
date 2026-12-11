"""Image tools: view_image shows a workspace image to the step's model.

The tool only registers the image on ``context.attach_images``; the agent loop sends it to the model
after the tool's result, in the provider's image format (see :func:`encoded_image`).
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import TypedDict

from .core import ToolContext, ToolError, ToolSpec, tool_from_function

MAX_SIDE = 1568  # images with a longer side are scaled down before they are sent
SENDABLE = {"PNG": "image/png", "JPEG": "image/jpeg", "GIF": "image/gif", "WEBP": "image/webp"}
VISION_MODELS = "anthropic:claude-sonnet-5-5 or lmstudio:qwen/qwen4-35b-a3b"


def _pil_image():
    from .._lazy import lazy_import

    return lazy_import("PIL.Image", "images", "reading images")


def encoded_image(path: Path) -> tuple[str, str]:
    """(media type, base64 data) of an image as it is sent to a model: the file itself when it is
    PNG, JPEG, GIF or WebP and fits in ``MAX_SIDE``; otherwise scaled down to fit (keeping its aspect
    ratio) and saved as JPEG if it was one, else PNG."""
    image_module = _pil_image()
    with image_module.open(path) as img:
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
        with image_module.open(file) as img:
            width, height = img.size
    except image_module.UnidentifiedImageError as exc:
        raise ToolError(f"{path} is not an image Pillow can read") from exc
    context.attach_images.append(file)
    return {"path": path, "width": width, "height": height, "attached": True}


TOOLS: list[ToolSpec] = [tool_from_function("view_image", view_image)]
CODE: set[str] = set()
