from openai import OpenAI, AsyncOpenAI
import logging
import json
import aiohttp
import os
from dotenv import load_dotenv
import httpx
from colorama import Fore, Style
import base64
import uuid
import asyncio
import re
import time
import tempfile
from pathlib import Path
from datetime import datetime

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None
    RESAMPLE_LANCZOS = None
else:
    ResamplingEnum = getattr(Image, "Resampling", None)
    if ResamplingEnum is not None:
        RESAMPLE_LANCZOS = ResamplingEnum.LANCZOS
    else:
        RESAMPLE_LANCZOS = Image.LANCZOS


# Create module-level logger
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Main OpenAI client for Bob's responses API (async to prevent Discord blocking)
client = AsyncOpenAI()

# Sync client for any remaining sync operations (kept for backwards compatibility)
sync_client = OpenAI()
sync_client.http_client = httpx.Client(
    transport=httpx.HTTPTransport(retries=3),
    timeout=60.0,
    event_hooks={
        "request": [lambda r: logger.info(f"Request: {r.method} {r.url}")],
        "response": [lambda r: logger.info(f"Response: {r.status_code} {r.reason_phrase}")],
    }
)

# OpenAI's native web search is now built-in - no external client needed

history = []  # Initialize an empty list to store the conversation history

SUPPORTED_VIDEO_SIZES = {"720x1280", "1280x720", "1024x1792", "1792x1024"}
DEFAULT_VIDEO_SIZE = "720x1280"


def _normalize_resolution(value: str | None) -> str | None:
    """Normalize resolution strings like '720X1280' or '720×1280'."""
    if not value:
        return None
    normalized = (
        str(value)
        .strip()
        .lower()
        .replace("×", "x")
        .replace(" ", "")
    )
    parts = normalized.split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        return normalized
    return normalized


async def download_image_to_tempfile(
    url: str,
    preferred_filename: str | None = None,
    target_resolution: str | None = None,
) -> str | None:
    """Download an image to a temporary file, optionally resizing to the target resolution, and return the path."""
    suffix = ""
    if preferred_filename:
        suffix = Path(preferred_filename).suffix
    if not suffix:
        suffix = ".png"

    fd, temp_path = tempfile.mkstemp(suffix=suffix, prefix="bob_reference_image_")
    os.close(fd)

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status != 200:
                    logger.error(
                        "Failed to download reference image. Status=%s Reason=%s",
                        response.status,
                        response.reason,
                    )
                    return None

                with open(temp_path, "wb") as outfile:
                    while True:
                        chunk = await response.content.read(8192)
                        if not chunk:
                            break
                        outfile.write(chunk)

        logger.info("Downloaded reference image to %s", temp_path)
        if target_resolution and Image and ImageOps:
            try:
                width, height = map(int, target_resolution.lower().split("x"))
            except ValueError:
                logger.warning(
                    "Invalid target resolution '%s' provided; skipping resize",
                    target_resolution,
                )
            else:
                try:
                    with Image.open(temp_path) as img:
                        if img.size != (width, height):
                            resample_method = RESAMPLE_LANCZOS if RESAMPLE_LANCZOS else getattr(Image, "LANCZOS", Image.BICUBIC)
                            resized = ImageOps.fit(
                                img,
                                (width, height),
                                method=resample_method,
                                centering=(0.5, 0.5),
                            )
                            resized.save(temp_path, format=img.format or "PNG")
                            logger.info(
                                "Resized reference image from %s to %sx%s",
                                img.size,
                                width,
                                height,
                            )
                except Exception as resize_error:
                    logger.error(
                        "Failed to resize reference image to %s: %s",
                        target_resolution,
                        resize_error,
                    )
        elif target_resolution and not Image:
            logger.warning(
                "Pillow is not installed; cannot resize reference image to match %s.",
                target_resolution,
            )
            try:
                os.remove(temp_path)
            except OSError:
                pass
            return None

        return temp_path
    except Exception as error:
        logger.error("Error downloading reference image: %s", error)
        try:
            os.remove(temp_path)
        except OSError:
            pass
        return None


def _user_requested_pro_mode(user_text: str) -> bool:
    """Detect whether the user explicitly asked for Sora Pro mode."""
    if not user_text:
        return False
    text = user_text.lower()
    return bool(
        re.search(
            r"\b(sora\s*(?:-?\s*2)?\s*pro|pro\s+mode|use\s+pro\s+model)\b",
            text,
        )
    )


def _extract_requested_resolution(user_text: str) -> str | None:
    """Return a user-requested resolution if present in the latest message."""
    if not user_text:
        return None
    match = re.search(r"(\d{3,4})\s*(?:x|×)\s*(\d{3,4})", user_text.lower())
    if not match:
        return None
    resolution = _normalize_resolution(f"{match.group(1)}x{match.group(2)}")
    return resolution if resolution in SUPPORTED_VIDEO_SIZES else None


def _extract_requested_duration(user_text: str) -> int | None:
    """Return a user-requested duration in seconds if the message includes one."""
    if not user_text:
        return None
    match = re.search(r"(\d{1,2})\s*(?:sec|second)s?\b", user_text.lower())
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _normalize_video_identifiers(value: str | None) -> tuple[str | None, str | None]:
    """Return (canonical_id, short_id) for a given video identifier."""
    if not value:
        return None, None
    trimmed = value.strip()
    if not trimmed:
        return None, None
    canonical = trimmed if trimmed.startswith("video_") else f"video_{trimmed}"
    short = canonical[6:] if canonical.startswith("video_") else canonical
    return canonical, short

async def generate_image(prompt: str, size: str = "1024x1024") -> str:
    """
    Generate an image using OpenAI's image API and return the base64 data.

    Args:
        prompt (str): The prompt describing the image to generate.
        size (str): The size of the generated image (default: "1024x1024").

    Returns:
        str: A Discord-compatible URL to the generated image.

    Raises:
        Exception: If image generation fails.

    Example:
        image_url = await generate_image("A cute baby sea otter")
        await channel.send(image_url)
    """
 

    try:
        # Generate a unique filename for this image
        unique_id = str(uuid.uuid4())[:8]
        filename = f"bob_image_{unique_id}.png"
        filepath = os.path.join(os.getcwd(), filename)
        
        logger.info(f"Generating image with prompt: {prompt}")
        
        # Generate the image using OpenAI's API (async)
        # Use main async client to prevent blocking Discord's heartbeat
        img = await client.images.generate(
            model="gpt-image-1",
            prompt=prompt,
            n=1,
            size=size
        )
        
        # Extract and decode the base64 image data
        image_data = img.data[0].b64_json
        image_bytes = base64.b64decode(image_data)
        
        # Save the image to a file
        with open(filepath, "wb") as f:
            f.write(image_bytes)
        
        logger.info(f"Image generated and saved to {filepath}")
        
        # Return the full file path which will be used by Discord to send the image
        return filepath
    except Exception as e:
        logger.error(f"Error generating image: {e}")
        return None

async def generate_video(
    prompt: str,
    size: str = DEFAULT_VIDEO_SIZE,
    seconds: int = 8,
    model: str = "sora-2",
    reference_image_path: str | None = None,
) -> str:
    """
    Generate a video using OpenAI's Sora API and return the saved file path.

    Args:
        prompt (str): Description of the desired video.
        size (str): Resolution of the video. Supported: 720x1280, 1280x720, 1024x1792, 1792x1024.(default: "720x1280")
        seconds (int): Duration of the video in seconds.
        model (str): Sora model variant to use (default: "sora-2").

    Returns:
        dict: Metadata containing the video `path`, `job_id`, and generation settings, or None on failure.
    """
    unique_id = str(uuid.uuid4())[:8]
    filename = f"bob_video_{unique_id}.mp4"
    filepath = os.path.join(os.getcwd(), filename)
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        logger.error("OPENAI_API_KEY is not set; cannot generate video.")
        return None

    size = _normalize_resolution(size) or DEFAULT_VIDEO_SIZE

    if size not in SUPPORTED_VIDEO_SIZES:
        logger.warning(
            "Unsupported video size '%s' requested; falling back to default '%s'.",
            size,
            DEFAULT_VIDEO_SIZE,
        )
        size = DEFAULT_VIDEO_SIZE

    try:
        logger.info(
            "Generating video with prompt='%s', size=%s, seconds=%s, model=%s",
            prompt,
            size,
            seconds,
            model,
        )

        def create_video_job():
            create_kwargs = {
                "model": model,
                "prompt": prompt,
                "size": size,
                "seconds": str(seconds),
            }
            ref_file = None
            if reference_image_path:
                ref_file = open(reference_image_path, "rb")
                create_kwargs["input_reference"] = ref_file

            try:
                return sync_client.videos.create(**create_kwargs)
            finally:
                if ref_file:
                    ref_file.close()

        video_job = await asyncio.to_thread(create_video_job)

        if not video_job or not getattr(video_job, "id", None):
            logger.error("Video generation returned no job payload.")
            return None

        job_id = video_job.id
        status = getattr(video_job, "status", None)
        progress = getattr(video_job, "progress", None)
        poll_interval = 2.0
        max_poll_interval = 60.0
        max_wait_seconds = 600.0  # Allow up to ten minutes for long-running jobs
        start_time = time.monotonic()

        logger.info(
            "Video job %s created with status=%s progress=%s%%",
            job_id,
            status,
            progress,
        )

        while status in {"queued", "in_progress"}:
            elapsed = time.monotonic() - start_time
            if elapsed > max_wait_seconds:
                logger.error(
                    "Timed out waiting for video job %s after %.1f seconds",
                    job_id,
                    elapsed,
                )
                return None

            logger.info(
                "Waiting %.1f seconds before polling video job %s again (status=%s, progress=%s%%)",
                poll_interval,
                job_id,
                status,
                progress,
            )
            await asyncio.sleep(poll_interval)
            poll_interval = min(poll_interval * 2, max_poll_interval)

            video_job = await asyncio.to_thread(sync_client.videos.retrieve, job_id)
            status = getattr(video_job, "status", None)
            progress = getattr(video_job, "progress", None)

        if status != "completed":
            error_message = getattr(
                getattr(video_job, "error", None), "message", "unknown error"
            )
            logger.error(
                "Video generation did not complete successfully. Status=%s, Error=%s",
                status,
                error_message,
            )
            return None

        download_url = f"https://api.openai.com/v1/videos/{video_job.id}/content?variant=video"
        headers = {"Authorization": f"Bearer {api_key}"}

        async with aiohttp.ClientSession() as session:
            async with session.get(download_url, headers=headers) as response:
                if response.status != 200:
                    logger.error(
                        "Failed to download generated video. Status=%s, Reason=%s",
                        response.status,
                        response.reason,
                    )
                    return None

                with open(filepath, "wb") as outfile:
                    while True:
                        chunk = await response.content.read(8192)
                        if not chunk:
                            break
                        outfile.write(chunk)

        logger.info("Video generated and saved to %s", filepath)
        return {
            "path": filepath,
            "job_id": job_id,
            "size": size,
            "seconds": seconds,
            "model": model,
            "prompt": prompt,
        }
    except Exception as e:
        logger.error(f"Error generating video: {e}")
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception as cleanup_error:
            logger.warning(f"Failed to remove incomplete video file: {cleanup_error}")
        return None


async def remix_video_clip(
    source_video_id: str,
    prompt: str,
    expected_size: str | None = None,
    expected_seconds: int | None = None,
    model: str | None = None,
) -> dict | None:
    """Remix an existing Sora video and return metadata for the new clip."""
    unique_id = str(uuid.uuid4())[:8]
    filename = f"bob_video_remix_{unique_id}.mp4"
    filepath = os.path.join(os.getcwd(), filename)
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        logger.error("OPENAI_API_KEY is not set; cannot remix video.")
        return None

    try:
        logger.info(
            "Starting remix job from source video %s with prompt '%s'",
            source_video_id,
            prompt,
        )

        def create_remix_job():
            return sync_client.videos.remix(source_video_id, prompt=prompt)

        video_job = await asyncio.to_thread(create_remix_job)

        if not video_job or not getattr(video_job, "id", None):
            logger.error("Video remix returned no job payload.")
            return None

        job_id = video_job.id
        status = getattr(video_job, "status", None)
        progress = getattr(video_job, "progress", None)
        poll_interval = 2.0
        max_poll_interval = 60.0
        max_wait_seconds = 600.0
        start_time = time.monotonic()

        logger.info(
            "Remix job %s created with status=%s progress=%s%%",
            job_id,
            status,
            progress,
        )

        while status in {"queued", "in_progress"}:
            elapsed = time.monotonic() - start_time
            if elapsed > max_wait_seconds:
                logger.error(
                    "Timed out waiting for remix job %s after %.1f seconds",
                    job_id,
                    elapsed,
                )
                return None

            logger.info(
                "Waiting %.1f seconds before polling remix job %s again (status=%s, progress=%s%%)",
                poll_interval,
                job_id,
                status,
                progress,
            )
            await asyncio.sleep(poll_interval)
            poll_interval = min(poll_interval * 2, max_poll_interval)

            video_job = await asyncio.to_thread(sync_client.videos.retrieve, job_id)
            status = getattr(video_job, "status", None)
            progress = getattr(video_job, "progress", None)

        if status != "completed":
            error_message = getattr(
                getattr(video_job, "error", None), "message", "unknown error"
            )
            logger.error(
                "Video remix did not complete successfully. Status=%s, Error=%s",
                status,
                error_message,
            )
            return None

        download_url = f"https://api.openai.com/v1/videos/{video_job.id}/content?variant=video"
        headers = {"Authorization": f"Bearer {api_key}"}

        async with aiohttp.ClientSession() as session:
            async with session.get(download_url, headers=headers) as response:
                if response.status != 200:
                    logger.error(
                        "Failed to download remixed video. Status=%s, Reason=%s",
                        response.status,
                        response.reason,
                    )
                    return None

                with open(filepath, "wb") as outfile:
                    while True:
                        chunk = await response.content.read(8192)
                        if not chunk:
                            break
                        outfile.write(chunk)

        logger.info("Remixed video saved to %s", filepath)

        size = getattr(video_job, "size", None) or expected_size
        seconds_value = (
            getattr(video_job, "duration", None)
            or getattr(video_job, "seconds", None)
            or expected_seconds
        )
        model_name = getattr(video_job, "model", None) or model or "sora-2"

        return {
            "path": filepath,
            "job_id": job_id,
            "size": size,
            "seconds": seconds_value,
            "model": model_name,
            "prompt": prompt,
            "remixed_from_video_id": source_video_id,
        }
    except Exception as e:
        logger.error(f"Error remixing video: {e}")
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception as cleanup_error:
            logger.warning(f"Failed to remove incomplete remix video file: {cleanup_error}")
        return None

# Define tools for Bob's agentic framework - includes native web_search_preview and generate_image
# Removed send_message tool to enable native citation integration
agentic_tools = [
    {
        "type": "web_search_preview"
    },
    {
        "type": "function",
        "name": "generate_image",
        "description": "Generate an image based on a detailed description",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "A detailed description of the image to generate"
                },
                "size": {
                    "type": "string",
                    "enum": ["1024x1024", "1024x1536", "1536x1024", "auto"],
                    "description": "Image size (default: 1024x1024)"
                }
            },
            "required": ["prompt"]
        }
    },
    {
        "type": "function",
        "name": "generate_video",
        "description": "Generate a short Sora 2 video clip from a descriptive prompt",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Detailed description of the video to generate"
                },
                "seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 12,
                    "description": "Desired duration in seconds (default: 8)"
                },
                "size": {
                    "type": "string",
                    "enum": ["1280x720", "720x1280", "1024x1792", "1792x1024"],
                    "description": "Target resolution for the video (default: 1280x720)"
                },
                "model": {
                    "type": "string",
                    "enum": ["sora-2", "sora-2-pro"],
                    "description": "Sora model variant to use (default: sora-2)"
                },
                "reference_image_id": {
                    "type": "string",
                    "description": "Optional image_id from fetch_recent_image catalog to anchor the video's first frame."
                },
            },
            "required": ["prompt"]
        }
    },
    {
        "type": "function",
        "name": "fetch_recent_image",
        "description": "Attach a recent Discord channel image (identified in the conversation catalog) for analysis.",
        "parameters": {
            "type": "object",
            "properties": {
                "image_id": {
                    "type": "string",
                    "description": "The image_id from the recent channel image catalog (e.g., msg123-0)."
                }
            },
            "required": ["image_id"]
        }
    },
    {
        "type": "function",
        "name": "remix_video",
        "description": "Remix a previously generated Sora video using its job ID and a focused adjustment prompt.",
        "parameters": {
            "type": "object",
            "properties": {
                "video_id": {
                    "type": "string",
                    "description": "Job ID of the completed video to remix."
                },
                "prompt": {
                    "type": "string",
                    "description": "Succinct description of the change to apply while preserving the original clip."
                }
            },
            "required": ["video_id", "prompt"]
        }
    },
]

def prevent_discord_embeds(text):
    """
    Prevent Discord embeds by wrapping URLs in angle brackets.
    Converts [text](url) to [text](<url>) to prevent Discord embeds.
    """
    import re
    
    # Pattern to match markdown links [text](url)
    pattern = r'\[([^\]]+)\]\((https?://[^\)]+)\)'
    
    # Replace with [text](<url>) to prevent embeds
    def replace_link(match):
        text_part = match.group(1)
        url_part = match.group(2)
        return f'[{text_part}](<{url_part}>)'
    
    processed_text = re.sub(pattern, replace_link, text)
    return processed_text

async def get_response(
    user_input,
    history_text,
    bob_system_prompt,
    discord_channel=None,
    image_urls=None,
    recent_images=None,
    recent_videos=None,
):
    """Main response function using OpenAI responses API with agentic tool calling loop."""
    try:
        logger.info("=== BOB AGENTIC RESPONSE GENERATION STARTED ===")
        logger.info(f"User input: {user_input}")
        logger.info(f"Has history: {bool(history_text)}")
        logger.info(f"Custom system prompt: {bool(bob_system_prompt)}")
        logger.info(f"Image URLs provided: {image_urls is not None}")
        logger.info(f"Recent images available: {len(recent_images) if recent_images else 0}")
        logger.info(f"Recent videos available: {len(recent_videos) if recent_videos else 0}")
        
        recent_image_lookup = {
            image["image_id"]: image
            for image in (recent_images or [])
            if image.get("image_id") and image.get("url")
        }
        normalized_recent_videos = []
        recent_video_lookup = {}
        for video in (recent_videos or []):
            canonical_video_id, short_video_id = _normalize_video_identifiers(
                video.get("video_id") or video.get("video_id_short")
            )
            if not canonical_video_id:
                continue

            video_entry = dict(video)
            video_entry["video_id"] = canonical_video_id
            if short_video_id:
                video_entry["video_id_short"] = short_video_id

            normalized_recent_videos.append(video_entry)
            recent_video_lookup[canonical_video_id] = video_entry
            if short_video_id:
                recent_video_lookup[short_video_id] = video_entry

        recent_images_lines = []
        if recent_image_lookup:
            for image in (recent_images or []):
                if not image.get("image_id"):
                    continue
                safe_content = (image.get("message_content") or "").strip().replace("\n", " ")
                if len(safe_content) > 140:
                    safe_content = safe_content[:137] + "..."
                line = (
                    f"{image['image_id']}: {image.get('filename', 'image')} · "
                    f"posted {image.get('timestamp')} by {image.get('uploaded_by')}"
                )
                if safe_content:
                    line += f" · context: {safe_content}"
                line += f" · url: {image.get('url')}"
                recent_images_lines.append(line)

        recent_images_section = ""
        if recent_images_lines:
            recent_images_section = (
                "\n\n[Recent Channel Images]\n"
                "Use the fetch_recent_image tool with the matching image_id to attach any of the following "
                "images for analysis, or pass that image_id via generate_video.reference_image_id to anchor a Sora clip's opening frame when relevant:\n- "
                + "\n- ".join(recent_images_lines)
            )

        recent_videos_lines = []
        if normalized_recent_videos:
            for video in normalized_recent_videos:
                video_id = video.get("video_id")
                if not video_id:
                    continue
                prompt_preview = (video.get("prompt") or "").strip().replace("\n", " ")
                if len(prompt_preview) > 140:
                    prompt_preview = prompt_preview[:137] + "..."
                timestamp = video.get("created_at") or video.get("timestamp") or "unknown"
                clip_type = video.get("type") or "generation"
                size = video.get("size") or "unknown-size"
                seconds = video.get("seconds") or video.get("duration") or "unknown-duration"
                line = (
                    f"{video_id}: {clip_type} · size {size} · {seconds}s · created {timestamp}"
                )
                if video.get("video_id_short"):
                    line += f" · short id: {video['video_id_short']}"
                if prompt_preview:
                    line += f" · prompt preview: {prompt_preview}"
                recent_videos_lines.append(line)

        recent_videos_section = ""
        if recent_videos_lines:
            recent_videos_section = (
                "\n\n[Recent Sora Videos]\n"
                "Use remix_video with the listed video_id to iterate on an existing clip. "
                "Describe a single focused change in the prompt so Sora preserves continuity:\n- "
                + "\n- ".join(recent_videos_lines)
            )

        # Prepare the base input including system prompt, history, and user query
        base_input = (
            f"System Prompt: {bob_system_prompt}\n\n"
            f"[History Start]\n{history_text}\n[History End]\n\n"
            f"This is the most recent user input: {user_input}"
            f"{recent_images_section}"
            f"{recent_videos_section}"
        )
        
        # Prepare input with images if any
        if image_urls:
            # Create message content with text and images
            content = [{"type": "input_text", "text": base_input}]
            for url in image_urls:
                content.append({
                    "type": "input_image", 
                    "image_url": url
                })
            
            current_input = [{
                "type": "message",
                "role": "user",
                "content": content
            }]
        else:
            current_input = base_input
            
        logger.info(f"Initial input prepared. Has images: {bool(image_urls)}")

        attached_recent_images = set()

        def ensure_multimodal_input():
            nonlocal current_input
            if isinstance(current_input, str):
                current_input = [{
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": current_input}]
                }]
            return current_input

        def append_user_content(new_items):
            ensure_multimodal_input()
            for message_item in current_input:
                if message_item.get("type") == "message" and message_item.get("role") == "user":
                    message_item.setdefault("content", []).extend(new_items)
                    return message_item["content"]

            message_item = {
                "type": "message",
                "role": "user",
                "content": []
            }
            current_input.append(message_item)
            message_item["content"].extend(new_items)
            return message_item["content"]

        # Fully agentic loop - model's "thinking time" to search and reason
        loop_iteration = 0
        final_message = None
        image_path = None
        video_path = None
        video_metadata = None
        MAX_ITERATIONS = 10  # Maximum thinking steps
        consecutive_no_tool_calls = 0
        thinking_steps = []  # Collect all thinking steps for logging
        reasoning_summaries = []  # Collect O3 reasoning summaries
        
        while loop_iteration < MAX_ITERATIONS:
            loop_iteration += 1
            remaining_steps = MAX_ITERATIONS - loop_iteration
            logger.info(f"--- BOB THINKING STEP {loop_iteration}/{MAX_ITERATIONS} ({remaining_steps} steps remaining) ---")
            
            # Add step counter to the input on first iteration
            if loop_iteration == 1:
                step_info = f" [THINKING STEP {loop_iteration}/{MAX_ITERATIONS} - {remaining_steps} steps remaining]"
                if isinstance(current_input, list):
                    # Find the message and update its text content
                    for item in current_input:
                        if item.get("type") == "message" and item.get("content"):
                            for content_item in item["content"]:
                                if content_item.get("type") == "input_text":
                                    content_item["text"] += step_info
                                    break
                            break
                else:
                    current_input += step_info
            
            # Make API call to Bob's responses API (async to prevent Discord blocking)
            logger.info("Making async API call to OpenAI using the Responses API")
            response = await client.responses.create(
                model='gpt-5.2',          
                reasoning={
                    "effort": "medium",
                    "summary": "auto"
                },
                tools=agentic_tools,
                input=current_input,
                tool_choice="auto"
            )
            print(response)
            logger.debug("OpenAI API response: %s", response)
            
            # Print full response object for debugging reasoning traces
            print(f"{Fore.MAGENTA}=== FULL BOB RESPONSE OBJECT ==={Style.RESET_ALL}")
            print(f"Response type: {type(response)}")
            print(f"Response ID: {response.id}")
            print(f"Model: {response.model}")
            print(f"Status: {response.status}")
            
            # Check reasoning configuration and usage
            if hasattr(response, 'reasoning') and response.reasoning:
                print(f"Reasoning config: {response.reasoning}")
            if hasattr(response, 'usage') and response.usage:
                print(f"Usage: {response.usage}")
                if hasattr(response.usage, 'output_tokens_details'):
                    print(f"Reasoning tokens used: {response.usage.output_tokens_details.reasoning_tokens}")
            
            # Detailed output analysis
            if hasattr(response, 'output') and response.output:
                print(f"Output items: {len(response.output)}")
                for i, output_item in enumerate(response.output):
                    print(f"  Output {i}: type={output_item.type}, id={output_item.id}")
                    if output_item.type == 'reasoning':
                        print(f"    Reasoning summary: {output_item.summary}")
                        print(f"    Encrypted content: {output_item.encrypted_content}")
                        print(f"    Status: {output_item.status}")
                    elif output_item.type == 'message':
                        print(f"    Message role: {output_item.role}")
                        print(f"    Message status: {output_item.status}")
                        if hasattr(output_item, 'content'):
                            print(f"    Content items: {len(output_item.content)}")
            
            print(f"{Fore.MAGENTA}=== END FULL RESPONSE OBJECT ==={Style.RESET_ALL}")
            
            # Process the response output
            found_message = False
            found_tool_call = False
            current_step_content = ""
            
            if hasattr(response, 'output') and response.output and len(response.output) > 0:
                for output_item in response.output:
                    logger.info(f"Processing output item type: {type(output_item).__name__}")
                    
                    # Check if this is a web search call
                    if hasattr(output_item, 'type') and output_item.type == 'web_search_call':
                        logger.info(f"{Fore.BLUE}=== WEB SEARCH CALL ==={Style.RESET_ALL}")
                        logger.info(f"{Fore.BLUE}Search ID: {output_item.id}{Style.RESET_ALL}")
                        logger.info(f"{Fore.BLUE}Search Status: {output_item.status}{Style.RESET_ALL}")
                        if hasattr(output_item, 'action') and output_item.action:
                            if hasattr(output_item.action, 'query'):
                                logger.info(f"{Fore.BLUE}Search Query: {output_item.action.query}{Style.RESET_ALL}")
                            if hasattr(output_item.action, 'type'):
                                logger.info(f"{Fore.BLUE}Action Type: {output_item.action.type}{Style.RESET_ALL}")
                        logger.info(f"{Fore.BLUE}=== END WEB SEARCH CALL ==={Style.RESET_ALL}")
                    
                    # Log reasoning traces if this is a reasoning item
                    elif hasattr(output_item, 'type') and output_item.type == 'reasoning':
                        logger.info(f"{Fore.CYAN}=== BOB REASONING TRACE ==={Style.RESET_ALL}")
                        
                        # Check for summary (could be string or list)
                        if hasattr(output_item, 'summary'):
                            if isinstance(output_item.summary, list) and output_item.summary:
                                # Handle list of summaries - extract text from Summary objects
                                for i, summary_item in enumerate(output_item.summary):
                                    # Handle Summary objects with .text attribute
                                    if hasattr(summary_item, 'text'):
                                        summary_text = summary_item.text
                                    else:
                                        summary_text = str(summary_item)
                                    
                                    reasoning_summaries.append({
                                        "step": loop_iteration,
                                        "summary_index": i,
                                        "summary": summary_text
                                    })
                                    logger.info(f"{Fore.CYAN}Reasoning Summary {i}: {summary_text}{Style.RESET_ALL}")
                            elif isinstance(output_item.summary, str) and output_item.summary.strip():
                                # Handle single string summary
                                reasoning_summaries.append({
                                    "step": loop_iteration,
                                    "summary": output_item.summary
                                })
                                logger.info(f"{Fore.CYAN}Reasoning Summary: {output_item.summary}{Style.RESET_ALL}")
                            else:
                                logger.info(f"{Fore.CYAN}Reasoning Summary: Empty or None{Style.RESET_ALL}")
                        
                        # Check for encrypted content
                        if hasattr(output_item, 'encrypted_content'):
                            if output_item.encrypted_content:
                                logger.info(f"{Fore.CYAN}Reasoning Content Available (encrypted): {type(output_item.encrypted_content)}{Style.RESET_ALL}")
                            else:
                                logger.info(f"{Fore.CYAN}Reasoning Content: None{Style.RESET_ALL}")
                        
                        # Check for any other reasoning attributes
                        logger.info(f"{Fore.CYAN}Reasoning Item ID: {output_item.id}{Style.RESET_ALL}")
                        logger.info(f"{Fore.CYAN}Reasoning Status: {getattr(output_item, 'status', 'None')}{Style.RESET_ALL}")
                        
                        # Log all attributes of the reasoning item
                        reasoning_attrs = [attr for attr in dir(output_item) if not attr.startswith('_')]
                        logger.info(f"{Fore.CYAN}Reasoning Item Attributes: {reasoning_attrs}{Style.RESET_ALL}")
                        
                        logger.info(f"{Fore.CYAN}=== END REASONING TRACE ==={Style.RESET_ALL}")
                    
                    # Check if this is a text message response
                    elif hasattr(output_item, 'type') and output_item.type == 'message':
                        if hasattr(output_item, 'content') and output_item.content:
                            # Extract text from the message content
                            for content_item in output_item.content:
                                if hasattr(content_item, 'type') and content_item.type == 'output_text':
                                    if hasattr(content_item, 'text') and content_item.text:
                                        current_step_content = content_item.text
                                        found_message = True
                                        
                                        # Process citations and prevent Discord embeds
                                        if hasattr(content_item, 'annotations') and content_item.annotations:
                                            logger.info(f"{Fore.GREEN}=== NATIVE WEB SEARCH CITATIONS ==={Style.RESET_ALL}")
                                            
                                            # Extract citations for logging
                                            citations = []
                                            for annotation in content_item.annotations:
                                                if hasattr(annotation, 'type') and annotation.type == 'url_citation':
                                                    citations.append({
                                                        'title': annotation.title,
                                                        'url': annotation.url,
                                                        'start_index': annotation.start_index,
                                                        'end_index': annotation.end_index
                                                    })
                                                    logger.info(f"{Fore.GREEN}Citation: {annotation.title} - {annotation.url}{Style.RESET_ALL}")
                                            
                                            # Prevent Discord embeds by wrapping URLs in angle brackets
                                            current_step_content = prevent_discord_embeds(current_step_content)
                                            logger.info(f"{Fore.GREEN}Processed {len(citations)} citations and prevented embeds{Style.RESET_ALL}")
                                            logger.info(f"{Fore.GREEN}=== END CITATIONS ==={Style.RESET_ALL}")
                                        break
                    
                    # Check if this is a function call (tool call)
                    elif hasattr(output_item, 'name'):
                        found_tool_call = True
                        tool_name = output_item.name
                        
                        logger.info(f"Tool call detected: {tool_name}")
                        logger.info(f"Tool call ID: {output_item.id}")
                        logger.info(f"Tool call arguments: {output_item.arguments}")
                        
                        # Log full tool call object for debugging
                        logger.info(f"Full tool call object: {output_item}")
                        tool_attrs = [attr for attr in dir(output_item) if not attr.startswith('_')]
                        logger.info(f"Tool call attributes: {tool_attrs}")
                        
                        # Native web search is handled automatically by OpenAI responses API
                        # No custom handling needed for web_search_preview
                        
                        if tool_name == "generate_image":
                            try:
                                args = json.loads(output_item.arguments)
                                prompt = args.get("prompt")
                                size = args.get("size", "1024x1024")
                                
                                logger.info(f"=== IMAGE GENERATION TOOL CALL ===")
                                logger.info(f"Prompt: {prompt}")
                                logger.info(f"Size: {size}")
                                logger.info(f"Full arguments: {args}")
                                
                                # Generate the image
                                image_path = await generate_image(prompt, size)
                                if image_path:
                                    logger.info(f"✅ Successfully generated image: {image_path}")
                                    
                                    # Image generation successful - END THE AGENTIC LOOP
                                    logger.info("🎯 Image generated successfully - ending agentic loop")
                                    
                                    # Create a simple success message to accompany the image
                                    final_message = "image generated successfully!"
                                    logger.info("Image generation complete - forcing loop exit")
                                    break
                                else:
                                    logger.error("❌ Failed to generate image")
                                    image_context = f"\n\nFailed to generate image with prompt: {prompt}"
                                    if isinstance(current_input, list):
                                        # Find the message and update its text content
                                        for item in current_input:
                                            if item.get("type") == "message" and item.get("content"):
                                                for content_item in item["content"]:
                                                    if content_item.get("type") == "input_text":
                                                        content_item["text"] += image_context
                                                        break
                                                break
                                    else:
                                        current_input += image_context
                                    
                            except Exception as img_error:
                                logger.error(f"❌ Error processing image generation: {img_error}")
                                img_context = f"\n\nImage generation failed: {str(img_error)}"
                                if isinstance(current_input, list):
                                    # Find the message and update its text content
                                    for item in current_input:
                                        if item.get("type") == "message" and item.get("content"):
                                            for content_item in item["content"]:
                                                if content_item.get("type") == "input_text":
                                                    content_item["text"] += img_context
                                                    break
                                            break
                                else:
                                    current_input += img_context
                
                        elif tool_name == "generate_video":
                            try:
                                args = json.loads(output_item.arguments)
                                prompt = args.get("prompt")
                                raw_size = args.get("size")
                                raw_seconds = args.get("seconds")
                                raw_model = args.get("model")
                                reference_image_id = args.get("reference_image_id")
                                reference_image_path = None

                                size = DEFAULT_VIDEO_SIZE
                                normalized_size = None
                                if isinstance(raw_size, str):
                                    normalized_size = _normalize_resolution(raw_size)
                                    if normalized_size in SUPPORTED_VIDEO_SIZES:
                                        if normalized_size != raw_size:
                                            logger.info(
                                                "Normalized requested size '%s' to '%s'",
                                                raw_size,
                                                normalized_size,
                                            )
                                        size = normalized_size
                                    else:
                                        logger.info(
                                            "Requested size '%s' is unsupported or missing; defaulting to %s",
                                            raw_size,
                                            DEFAULT_VIDEO_SIZE,
                                        )

                                try:
                                    seconds = int(raw_seconds) if raw_seconds is not None else 8
                                except (TypeError, ValueError):
                                    logger.info(
                                        "Received non-integer seconds value '%s'; defaulting to 8",
                                        raw_seconds,
                                    )
                                    seconds = 8

                                model = raw_model if isinstance(raw_model, str) else "sora-2"
                                if model not in {"sora-2", "sora-2-pro"}:
                                    logger.info(
                                        "Unknown model '%s' requested; defaulting to sora-2",
                                        model,
                                    )
                                    model = "sora-2"

                                requested_duration = _extract_requested_duration(user_input)
                                requested_resolution = _extract_requested_resolution(user_input)
                                requested_pro_mode = _user_requested_pro_mode(user_input)

                                if not requested_pro_mode and model == "sora-2-pro":
                                    logger.info(
                                        "User did not request Pro mode; overriding model to sora-2"
                                    )
                                    model = "sora-2"

                                if requested_duration is not None:
                                    if requested_duration != seconds:
                                        logger.info(
                                            "Aligning duration with user request: %s seconds (was %s)",
                                            requested_duration,
                                            seconds,
                                        )
                                        seconds = requested_duration
                                elif seconds != 8:
                                    logger.info(
                                        "No explicit duration requested; defaulting to 8 seconds (was %s)",
                                        seconds,
                                    )
                                    seconds = 8

                                if requested_resolution is not None:
                                    if requested_resolution != size:
                                        logger.info(
                                            "Aligning resolution with user request: %s (was %s)",
                                            requested_resolution,
                                            size,
                                        )
                                        size = requested_resolution
                                elif size != DEFAULT_VIDEO_SIZE:
                                    logger.info(
                                        "No explicit resolution requested; defaulting to %s (was %s)",
                                        DEFAULT_VIDEO_SIZE,
                                        size,
                                    )
                                    size = DEFAULT_VIDEO_SIZE

                                if reference_image_id:
                                    image_metadata = recent_image_lookup.get(reference_image_id)
                                    if not image_metadata:
                                        logger.warning(
                                            "generate_video requested unknown reference_image_id: %s",
                                            reference_image_id,
                                        )
                                        append_user_content([{
                                            "type": "input_text",
                                            "text": f"[generate_video failed: no image catalog entry found for {reference_image_id}]"
                                        }])
                                        continue

                                    reference_image_path = await download_image_to_tempfile(
                                        image_metadata.get("url"),
                                        image_metadata.get("filename"),
                                        target_resolution=size,
                                    )

                                    if not reference_image_path:
                                        append_user_content([{
                                            "type": "input_text",
                                            "text": f"[generate_video failed: could not download reference image {reference_image_id}]"
                                        }])
                                        continue

                                    logger.info(
                                        "Using reference image %s for Sora video generation (%s) at target size %s",
                                        reference_image_id,
                                        reference_image_path,
                                        size,
                                    )

                                logger.info("=== VIDEO GENERATION TOOL CALL ===")
                                logger.info(f"Prompt: {prompt}")
                                logger.info(f"Size: {size}")
                                logger.info(f"Seconds: {seconds}")
                                logger.info(f"Model: {model}")
                                logger.info(f"Reference image ID: {reference_image_id}")
                                logger.info(f"Full arguments: {args}")

                                if discord_channel:
                                    try:
                                        await discord_channel.send(
                                            "I’m on it! Generating your Sora video now—this can take a few minutes."
                                        )
                                        logger.info("Notified user about video generation progress.")
                                    except Exception as notify_error:
                                        logger.warning(
                                            "Failed to send video generation status message: %s",
                                            notify_error,
                                        )

                                try:
                                    video_result = await generate_video(
                                        prompt=prompt,
                                        size=size,
                                        seconds=seconds,
                                        model=model,
                                        reference_image_path=reference_image_path,
                                    )
                                finally:
                                    if reference_image_path:
                                        try:
                                            os.remove(reference_image_path)
                                            logger.info(
                                                "Removed temporary reference image file: %s",
                                                reference_image_path,
                                            )
                                        except OSError as cleanup_error:
                                            logger.warning(
                                                "Failed to remove temporary reference image file %s: %s",
                                                reference_image_path,
                                                cleanup_error,
                                            )

                                if video_result:
                                    canonical_video_id, short_video_id = _normalize_video_identifiers(video_result.get("job_id"))
                                    video_path = video_result.get("path")
                                    video_metadata = {
                                        "video_id": canonical_video_id or video_result.get("job_id"),
                                        "prompt": prompt,
                                        "size": video_result.get("size"),
                                        "seconds": video_result.get("seconds"),
                                        "model": video_result.get("model"),
                                        "type": "generation",
                                        "created_at": datetime.utcnow().isoformat(),
                                    }
                                    if short_video_id:
                                        video_metadata["video_id_short"] = short_video_id
                                    if reference_image_id:
                                        video_metadata["reference_image_id"] = reference_image_id

                                    logger.info(f"✅ Successfully generated video: {video_path}")
                                    job_id = video_metadata.get("video_id")
                                    video_tip = ""
                                    if job_id:
                                        video_tip = (
                                            f"\nvideo id: `{job_id}` · size {video_metadata.get('size')} · "
                                            f"{video_metadata.get('seconds')}s"
                                        )
                                        if short_video_id:
                                            video_tip += f"\nshort id: `{short_video_id}`"
                                        video_tip += "\nremix tip: call `remix_video` with that id and a single tweak prompt."
                                    final_message = (
                                        "video generated successfully!"
                                        f"{video_tip}"
                                    )
                                    logger.info("🎯 Video generated successfully - ending agentic loop")
                                    break
                                else:
                                    logger.error("❌ Failed to generate video")
                                    video_context = f"\n\nFailed to generate video with prompt: {prompt}"
                                    if isinstance(current_input, list):
                                        for item in current_input:
                                            if item.get("type") == "message" and item.get("content"):
                                                for content_item in item["content"]:
                                                    if content_item.get("type") == "input_text":
                                                        content_item["text"] += video_context
                                                        break
                                                break
                                    else:
                                        current_input += video_context

                            except Exception as video_error:
                                logger.error(f"❌ Error processing video generation: {video_error}")
                                video_context = f"\n\nVideo generation failed: {str(video_error)}"
                                if isinstance(current_input, list):
                                    for item in current_input:
                                        if item.get("type") == "message" and item.get("content"):
                                            for content_item in item["content"]:
                                                if content_item.get("type") == "input_text":
                                                    content_item["text"] += video_context
                                                    break
                                            break
                                else:
                                    current_input += video_context

                        elif tool_name == "remix_video":
                            try:
                                args = json.loads(output_item.arguments or "{}")
                            except json.JSONDecodeError as parse_error:
                                logger.error("Failed to parse remix_video arguments: %s", parse_error)
                                append_user_content([{
                                    "type": "input_text",
                                    "text": f"[remix_video failed: invalid arguments format ({parse_error})]"
                                }])
                                continue

                            video_id = args.get("video_id")
                            remix_prompt = args.get("prompt")

                            if not video_id:
                                logger.warning("remix_video called without video_id")
                                append_user_content([{
                                    "type": "input_text",
                                    "text": "[remix_video failed: video_id argument is required]"
                                }])
                                continue

                            canonical_request_id, short_request_id = _normalize_video_identifiers(video_id)
                            candidate_ids = [
                                video_id,
                                canonical_request_id,
                                short_request_id,
                            ]
                            source_video = None
                            for candidate in candidate_ids:
                                if candidate and candidate in recent_video_lookup:
                                    source_video = recent_video_lookup[candidate]
                                    break

                            if not source_video:
                                logger.warning("remix_video requested unknown video_id: %s", video_id)
                                append_user_content([{
                                    "type": "input_text",
                                    "text": f"[remix_video failed: no catalog entry found for video_id {video_id}]"
                                }])
                                continue

                            canonical_source_id = source_video.get("video_id")
                            source_short_id = source_video.get("video_id_short")

                            if not remix_prompt or not remix_prompt.strip():
                                logger.warning("remix_video called without prompt")
                                append_user_content([{
                                    "type": "input_text",
                                    "text": "[remix_video failed: prompt argument is required]"
                                }])
                                continue

                            expected_size = source_video.get("size")
                            expected_seconds = source_video.get("seconds")
                            expected_model = source_video.get("model")

                            logger.info("=== VIDEO REMIX TOOL CALL ===")
                            logger.info("Remixing video_id: %s", canonical_source_id or video_id)
                            logger.info("Source metadata: %s", source_video)
                            logger.info("Remix prompt: %s", remix_prompt)

                            if discord_channel:
                                try:
                                    await discord_channel.send(
                                        "Got it—remixing the last clip now. This can take a few minutes."
                                    )
                                    logger.info("Notified user about remix progress.")
                                except Exception as notify_error:
                                    logger.warning(
                                        "Failed to send remix status message: %s",
                                        notify_error,
                                    )

                            remix_result = await remix_video_clip(
                                canonical_source_id or video_id,
                                remix_prompt,
                                expected_size=expected_size,
                                expected_seconds=expected_seconds,
                                model=expected_model,
                            )

                            if remix_result:
                                remix_canonical_id, remix_short_id = _normalize_video_identifiers(remix_result.get("job_id"))
                                video_path = remix_result.get("path")
                                video_metadata = {
                                    "video_id": remix_canonical_id or remix_result.get("job_id"),
                                    "prompt": remix_prompt,
                                    "size": remix_result.get("size") or expected_size,
                                    "seconds": remix_result.get("seconds") or expected_seconds,
                                    "model": remix_result.get("model") or expected_model,
                                    "type": "remix",
                                    "created_at": datetime.utcnow().isoformat(),
                                    "remixed_from_video_id": canonical_source_id or video_id,
                                    "original_prompt": source_video.get("prompt"),
                                }
                                if remix_short_id:
                                    video_metadata["video_id_short"] = remix_short_id
                                if source_short_id:
                                    video_metadata["remixed_from_video_id_short"] = source_short_id
                                logger.info(f"✅ Successfully remixed video: {video_path}")
                                job_id = video_metadata.get("video_id")
                                short_id = video_metadata.get("video_id_short")
                                remix_tip = ""
                                if job_id:
                                    remix_tip = (
                                        f"\nvideo id: `{job_id}` · size {video_metadata.get('size')} · "
                                        f"{video_metadata.get('seconds')}s"
                                    )
                                    if short_id:
                                        remix_tip += f"\nshort id: `{short_id}`"
                                    remix_tip += "\nneed more edits? call `remix_video` with that id and a new tweak."
                                final_message = (
                                    "remix rendered successfully!"
                                    f"{remix_tip}"
                                )
                                logger.info("🎯 Video remix complete - ending agentic loop")
                                break
                            else:
                                logger.error("❌ Failed to remix video")
                                remix_context = (
                                    f"\n\nFailed to remix video {video_id} with prompt: {remix_prompt}"
                                )
                                if isinstance(current_input, list):
                                    for item in current_input:
                                        if item.get("type") == "message" and item.get("content"):
                                            for content_item in item["content"]:
                                                if content_item.get("type") == "input_text":
                                                    content_item["text"] += remix_context
                                                    break
                                            break
                                else:
                                    current_input += remix_context

                        elif tool_name == "fetch_recent_image":
                            try:
                                args = json.loads(output_item.arguments or "{}")
                            except json.JSONDecodeError as parse_error:
                                logger.error("Failed to parse fetch_recent_image arguments: %s", parse_error)
                                append_user_content([{
                                    "type": "input_text",
                                    "text": f"[fetch_recent_image failed: invalid arguments format ({parse_error})]"
                                }])
                                continue

                            image_id = args.get("image_id")
                            if not image_id:
                                logger.warning("fetch_recent_image called without image_id")
                                append_user_content([{
                                    "type": "input_text",
                                    "text": "[fetch_recent_image failed: image_id argument is required]"
                                }])
                                continue

                            image_metadata = recent_image_lookup.get(image_id)
                            if not image_metadata:
                                logger.warning("fetch_recent_image requested unknown image_id: %s", image_id)
                                append_user_content([{
                                    "type": "input_text",
                                    "text": f"[fetch_recent_image failed: no image catalog entry found for {image_id}]"
                                }])
                                continue

                            if image_id in attached_recent_images:
                                logger.info("fetch_recent_image requested image already attached: %s", image_id)
                                append_user_content([{
                                    "type": "input_text",
                                    "text": f"[fetch_recent_image notice: image {image_id} is already attached]"
                                }])
                                continue

                            logger.info(
                                "Attaching recent image %s (%s) uploaded by %s",
                                image_id,
                                image_metadata.get("filename"),
                                image_metadata.get("uploaded_by"),
                            )

                            description_text = (
                                f"[Attached prior Discord image {image_id} "
                                f"({image_metadata.get('filename', 'image')}) posted by "
                                f"{image_metadata.get('uploaded_by')} on {image_metadata.get('timestamp')} "
                                f"for analysis.]"
                            )

                            append_user_content([
                                {"type": "input_text", "text": description_text},
                                {"type": "input_image", "image_url": image_metadata["url"]}
                            ])
                            attached_recent_images.add(image_id)
                            continue

                # Break if we generated an image OR found a final message
                if image_path or video_path or final_message:
                    break
            
            # If we got a message but no tool calls, use the message directly
            if found_message and not found_tool_call:
                logger.info("Got message with no tool calls - using message directly as final response")
                final_message = current_step_content
                break
                    
            elif found_tool_call:
                consecutive_no_tool_calls = 0  # Reset counter
        
        # Safety check for max iterations reached
        if loop_iteration >= MAX_ITERATIONS:
            logger.warning(f"Reached maximum iterations ({MAX_ITERATIONS}) - forcing response")
            if not final_message:
                final_message = current_step_content if current_step_content else "I encountered an issue processing your request. Please try again."
        
        # Use final_message if we got one, otherwise use last content
        if final_message:
            response_text = final_message
            logger.info("Using direct message response with native citations")
        else:
            # Fallback - should rarely happen with new agentic design
            response_text = current_step_content if current_step_content else "I apologize, but I couldn't generate a proper response."
            logger.info("Fallback: using last message content")
        
        # Apply embed prevention to final response
        response_text = prevent_discord_embeds(response_text)
        logger.info("Applied Discord embed prevention to final response")
        
        # Log all thinking steps and reasoning summaries
        if thinking_steps or reasoning_summaries:
            logger.info("=== BOB THINKING PROCESS ===")
            
            # Print reasoning summaries
            if reasoning_summaries:
                print(f"\n=== BOB O3 REASONING SUMMARIES ({len(reasoning_summaries)} items) ===")
                for reasoning in reasoning_summaries:
                    step = reasoning['step']
                    summary = reasoning['summary']
                    if 'summary_index' in reasoning:
                        print(f"Step {step}.{reasoning['summary_index']}: {summary}")
                    else:
                        print(f"Step {step}: {summary}")
                print("=== END REASONING SUMMARIES ===\n")
            
            # Print thinking steps
            if thinking_steps:
                thinking_log = []
                for step in thinking_steps:
                    step_text = f"STEP {step['step']}/{MAX_ITERATIONS} ({step['remaining']} remaining): {step['content']}"
                    thinking_log.append(step_text)
                    logger.info(step_text)
                
                full_thinking = "\n\n".join([f"Step {step['step']}: {step['content']}" for step in thinking_steps])
                print(f"\n=== BOB THINKING PROCESS ({len(thinking_steps)} steps) ===")
                print(full_thinking)
                print("=== END THINKING PROCESS ===\n")
        
        logger.info(f"Final response length: {len(response_text)} chars")
        logger.info(f"Final response preview: {response_text[:200]}...")
        logger.info(f"Total thinking steps used: {loop_iteration}/{MAX_ITERATIONS}")
        logger.info(f"Image path: {image_path}")
        logger.info(f"Video path: {video_path}")
        logger.info("=== BOB AGENTIC RESPONSE GENERATION COMPLETED ===")
        
        print(f"{Fore.GREEN}Bob final response: {response_text}{Style.RESET_ALL}")
        
        # Return in expected format
        return {
            "content": response_text,
            "image_path": image_path,
            "video_path": video_path,
            "video_metadata": video_metadata,
        }

    except Exception as e:
        logger.error(f"Error in get_response for Bob: {str(e)}")
        return {
            "content": "I apologize, but I encountered an error processing your request.",
            "image_path": None,
            "video_path": None,
            "video_metadata": None,
        }
