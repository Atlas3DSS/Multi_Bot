import asyncio
import base64
import logging
import mimetypes
import os
import re
from typing import Any, List, Sequence

from google import genai
from google.genai import types
from google.genai import errors as genai_errors

logger = logging.getLogger(__name__)

IMAGE_MODEL = os.environ.get("GEORGE_IMAGE_MODEL", "gemini-3.1-flash-image-preview")
TEXT_MODEL = os.environ.get("GEORGE_TEXT_MODEL", "gemini-2.5-flash")
MAX_HISTORY_CHARS = 6000
DEFAULT_IMAGE_SIZE = os.environ.get("GEORGE_IMAGE_SIZE", "1K")
IMAGE_SIZE_PATTERN = re.compile(r"--re?s(?:olution)?\s+(?P<size>(?:1|2|4)k)", re.IGNORECASE)
IMAGE_SIZE_KEYWORDS = ("4k", "2k", "1k")
IMAGE_REQUEST_PATTERNS = (
    re.compile(r"\b(draw|render|illustrate|paint|sketch|design|create|generate)\b.*\b(image|picture|photo|poster|wallpaper|logo|icon|portrait|scene|art|thumbnail)\b", re.IGNORECASE),
    re.compile(r"\b(image|picture|photo|poster|wallpaper|logo|icon|portrait|scene|art|thumbnail)\b.*\b(of|for|with)\b", re.IGNORECASE),
)
IMAGE_TRIGGER_PHRASES = (
    "generate an image",
    "create an image",
    "make an image",
    "make me an image",
    "show me an image",
    "render this",
    "draw this",
    "illustrate this",
    "concept art",
    "wallpaper",
    "poster",
    "logo",
    "thumbnail",
    "portrait",
    "sprite",
    "photorealistic",
)

_client: genai.Client | None = None


class GeorgeServerBusyError(RuntimeError):
    """Raised when Gemini image model is temporarily overloaded."""
    pass


def _get_client() -> genai.Client:
    """Initialize (once) and return the Gemini client."""
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _client = genai.Client(api_key=api_key)
    return _client


def _decode_base64(data: Any) -> bytes | None:
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, str):
        try:
            return base64.b64decode(data)
        except Exception:
            logger.warning("George could not decode base64 image payload")
            return None
    return None


def _parse_user_payload(user_input: Any) -> tuple[str, List[types.Part]]:
    """
    Normalize incoming payloads into Gemini parts while preserving order.

    Returns:
        normalized_text: str
        parts: List[types.Part]
    """
    parts: List[types.Part] = []
    text_segments: List[str] = []

    if isinstance(user_input, str):
        text = user_input.strip()
        if text:
            parts.append(types.Part.from_text(text=text))
            text_segments.append(text)
        else:
            parts.append(types.Part.from_text(text="[blank user input]"))
        return text or "", parts

    if isinstance(user_input, Sequence):
        for item in user_input:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in {"text", "input_text"}:
                text = item.get("text", "")
                if text:
                    parts.append(types.Part.from_text(text=text))
                    text_segments.append(text)
            elif item_type in {"image", "input_image"}:
                source = item.get("source", {})
                if source.get("type") != "base64":
                    continue
                data = _decode_base64(source.get("data"))
                if not data:
                    continue
                mime_type = source.get("media_type") or "image/png"
                parts.append(
                    types.Part(inline_data=types.Blob(mime_type=mime_type, data=data))
                )
    else:
        text = str(user_input)
        parts.append(types.Part.from_text(text=text))
        text_segments.append(text)

    if not parts:
        placeholder = "[blank user input]"
        parts.append(types.Part.from_text(text=placeholder))
        text_segments.append(placeholder)

    normalized_text = "\n".join(seg for seg in text_segments if seg).strip()
    return normalized_text, parts


def _trim_history(history_text: Any) -> str | None:
    """Trim history text to a manageable size for the prompt."""
    if not history_text:
        return None

    history = str(history_text).strip()
    if not history:
        return None

    if len(history) > MAX_HISTORY_CHARS:
        history = history[-MAX_HISTORY_CHARS:]

    return history


def _build_contents(history_text: Any, user_input: Any) -> tuple[list[types.Content], str]:
    """Create ordered Gemini contents from history and the current user payload."""
    normalized_text, user_parts = _parse_user_payload(user_input)
    trimmed_history = _trim_history(history_text)

    contents: list[types.Content] = []
    if trimmed_history:
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            "Recent channel context (latest messages last):\n"
                            f"{trimmed_history.strip()}"
                        )
                    )
                ],
            )
        )

    contents.append(types.Content(role="user", parts=user_parts))
    return contents, normalized_text or ""


def _resolve_image_size(text: str | None) -> str:
    """Pick an image resolution based on prompt hints or fall back to default."""
    if not text:
        return DEFAULT_IMAGE_SIZE

    match = IMAGE_SIZE_PATTERN.search(text)
    if match:
        return match.group("size").upper()

    lowered = text.lower()
    for keyword in IMAGE_SIZE_KEYWORDS:
        if keyword in lowered:
            return keyword.upper()

    return DEFAULT_IMAGE_SIZE


def _payload_contains_image(user_input: Any) -> bool:
    """Return True when the normalized user payload already includes an image."""
    if isinstance(user_input, Sequence) and not isinstance(user_input, (str, bytes, bytearray)):
        for item in user_input:
            if not isinstance(item, dict):
                continue
            if item.get("type") in {"image", "input_image"}:
                return True
    return False


def _wants_image_response(user_input: Any, normalized_text: str | None) -> bool:
    """Decide whether George should use the image-capable model or stay in chat mode."""
    if _payload_contains_image(user_input):
        return True

    if not normalized_text:
        return False

    if IMAGE_SIZE_PATTERN.search(normalized_text):
        return True

    lowered = normalized_text.lower()
    if any(keyword in lowered for keyword in IMAGE_SIZE_KEYWORDS):
        return True
    if any(phrase in lowered for phrase in IMAGE_TRIGGER_PHRASES):
        return True

    return any(pattern.search(normalized_text) for pattern in IMAGE_REQUEST_PATTERNS)


def _build_config(system_prompt: str | None, image_size: str) -> types.GenerateContentConfig:
    """Configuration for the Gemini image model (text + image outputs)."""
    # Pass system prompt as plain text - Gemini handles it differently than Claude
    system_instruction = system_prompt.strip() if system_prompt else None

    tools = [types.Tool(googleSearch=types.GoogleSearch())]

    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_modalities=["IMAGE", "TEXT"],
        image_config=types.ImageConfig(image_size=image_size),
        tools=tools,
    )


def _build_text_config(system_prompt: str | None) -> types.GenerateContentConfig:
    """Configuration for George's normal text replies."""
    system_instruction = system_prompt.strip() if system_prompt else None
    tools = [types.Tool(googleSearch=types.GoogleSearch())]
    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=tools,
    )


def _extension_from_mime(mime_type: str | None) -> str:
    guess = mimetypes.guess_extension(mime_type or "") or ""
    if guess:
        return guess
    if mime_type == "image/jpeg":
        return ".jpg"
    return ".png"


def _consume_stream(stream) -> tuple[str, List[dict[str, Any]]]:
    """Collect text plus inline image data from the streamed response."""
    text_chunks: List[str] = []
    files: List[dict[str, Any]] = []
    chunk_count = 0

    for chunk in stream:
        chunk_count += 1
        chunk_text = getattr(chunk, "text", None)
        candidates = getattr(chunk, "candidates", None)

        # Enhanced logging to debug image generation issues
        logger.info("George stream chunk %d: has_text=%s, has_candidates=%s",
                    chunk_count, bool(chunk_text), bool(candidates))

        if candidates:
            for idx, cand in enumerate(candidates):
                content = getattr(cand, "content", None)
                finish_reason = getattr(cand, "finish_reason", None)
                logger.info("George candidate %d: finish_reason=%s, has_content=%s",
                           idx, finish_reason, bool(content))
                if content:
                    parts = getattr(content, "parts", None)
                    logger.info("George candidate %d content: role=%s, num_parts=%s",
                               idx, getattr(content, "role", None), len(parts) if parts else 0)
                    if parts:
                        for pidx, part in enumerate(parts):
                            has_text = bool(getattr(part, "text", None))
                            has_inline = bool(getattr(part, "inline_data", None))
                            logger.info("George part %d: has_text=%s, has_inline_data=%s",
                                       pidx, has_text, has_inline)
        else:
            # Log chunk attributes to see what we're getting
            logger.info("George chunk attrs: %s", [attr for attr in dir(chunk) if not attr.startswith('_')])

        # Streaming responses sometimes set both chunk.text and candidates; avoid double counting.
        if chunk_text and not candidates:
            text_chunks.append(chunk.text)

        if not candidates:
            continue

        for candidate in candidates:
            content = getattr(candidate, "content", None)
            if not content or not getattr(content, "parts", None):
                continue
            for part in content.parts:
                if getattr(part, "text", None):
                    text_chunks.append(part.text)
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    data = inline.data
                    data_bytes = None
                    if isinstance(data, (bytes, bytearray)):
                        data_bytes = bytes(data)
                    elif isinstance(data, str):
                        try:
                            data_bytes = base64.b64decode(data)
                        except Exception:
                            logger.warning("George failed to decode inline image data")
                    if not data_bytes:
                        continue
                    mime_type = getattr(inline, "mime_type", "image/png")
                    filename = f"george_gemini_image_{len(files) + 1}{_extension_from_mime(mime_type)}"
                    files.append(
                        {
                            "filename": filename,
                            "mime_type": mime_type,
                            "data": data_bytes,
                        }
                    )

    final_text = "".join(text_chunks).strip()
    logger.info("George stream consumed: %d chunks, %d text segments, %d files generated",
                chunk_count, len(text_chunks), len(files))
    if not files:
        logger.warning("George: No images were generated in this response")
    return final_text, files


async def _generate_response(contents: list[types.Content], system_prompt: str | None, image_size: str) -> dict[str, Any]:
    """Invoke Gemini image model per the sample reference snippet."""

    def _call():
        logger.info("George is calling Gemini image model (%s)", IMAGE_MODEL)
        client = _get_client()
        stream = client.models.generate_content_stream(
            model=IMAGE_MODEL,
            contents=contents,
            config=_build_config(system_prompt, image_size),
        )
        return _consume_stream(stream)

    loop = asyncio.get_running_loop()
    text, files = await loop.run_in_executor(None, _call)

    # Log the full response structure for debugging
    logger.info("George response: text_len=%d, files_count=%d, text_preview='%s'",
                len(text) if text else 0,
                len(files) if files else 0,
                (text[:120] + "...") if text and len(text) > 120 else text)

    # Handle case where no files were generated
    if not files:
        if not text:
            text = "I tried to generate an image but Gemini didn't return one. Try rephrasing or asking again."
        else:
            # Gemini returned text but no image - append a note
            logger.warning("George: Gemini returned text but no image files")
    elif not text:
        # Have files but no text - use a generic success message
        text = "Here's what I cooked up. Let me know if you want tweaks."

    return {"content": text, "image_url": None, "files": files or None}


def _extract_text_response(response: Any) -> str:
    """Pull text out of a Gemini text response object."""
    direct_text = getattr(response, "text", None)
    if direct_text:
        return direct_text.strip()

    parts: List[str] = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "text", None):
                parts.append(part.text)

    return "".join(parts).strip()


async def _generate_text_response(contents: list[types.Content], system_prompt: str | None) -> dict[str, Any]:
    """Use Gemini's text model for normal George chat replies."""

    def _call():
        logger.info("George is calling Gemini text model (%s)", TEXT_MODEL)
        client = _get_client()
        response = client.models.generate_content(
            model=TEXT_MODEL,
            contents=contents,
            config=_build_text_config(system_prompt),
        )
        return _extract_text_response(response)

    loop = asyncio.get_running_loop()
    text = await loop.run_in_executor(None, _call)
    if not text:
        text = "I had a thought, Gemini dropped it on the floor, and now we're both annoyed. Try me again."

    logger.info(
        "George text response: text_len=%d text_preview='%s'",
        len(text),
        (text[:120] + "...") if len(text) > 120 else text,
    )
    return {"content": text, "image_url": None, "files": None}


async def get_response(user_input, history_text, system_prompt, default_image_size=None, **_ignored):
    """
    Generate George's reply using the simplified google-genai pattern.

    Returns:
        dict: { "content": <str>, "image_url": None, "files": Optional[List] }
    """
    try:
        contents, normalized_text = _build_contents(history_text, user_input)
        if not _wants_image_response(user_input, normalized_text):
            return await _generate_text_response(contents, system_prompt)

        image_size = _resolve_image_size(normalized_text)
        # If user didn't explicitly request a size and a default override was provided, use it
        if image_size == DEFAULT_IMAGE_SIZE and default_image_size:
            image_size = default_image_size
        return await _generate_response(contents, system_prompt, image_size)
    except genai_errors.ServerError as server_error:
        status_code = getattr(server_error, "status_code", "503")
        logger.warning(
            "Gemini server error (status=%s): %s",
            status_code,
            getattr(server_error, "response", None) or server_error,
        )
        raise GeorgeServerBusyError(
            f"Gemini is overloaded (status {status_code})."
        ) from server_error
    except Exception as exc:
        logger.error("Error in George get_response: %s", exc, exc_info=True)
        return {
            "content": "Something went sideways with Gemini. Ping me again in a moment.",
            "image_url": None,
            "files": None,
        }
