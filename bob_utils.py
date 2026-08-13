from openai import AsyncOpenAI
import logging
import json
import os
from dotenv import load_dotenv
from colorama import Fore, Style
import base64
import uuid
import asyncio
import re


# Create module-level logger
logger = logging.getLogger(__name__)
VERBOSE_TRACES = os.environ.get("BOT_VERBOSE_TRACES", "0") == "1"

# Load environment variables
load_dotenv()

# Main OpenAI client for Bob's responses API (async to prevent Discord blocking)
client = AsyncOpenAI()

# OpenAI's native web search is now built-in - no external client needed

history = []  # Initialize an empty list to store the conversation history

BOB_RESPONSE_MODEL = os.environ.get("BOB_RESPONSE_MODEL") or os.environ.get("BOB_MODEL", "gpt-5.5")
BOB_REASONING_EFFORT = os.environ.get("BOB_REASONING_EFFORT", "medium")
BOB_TEXT_VERBOSITY = os.environ.get("BOB_TEXT_VERBOSITY", "low")
BOB_CHAT_REASONING_EFFORT = os.environ.get("BOB_CHAT_REASONING_EFFORT", "low")
BOB_DEEP_MAX_ITERATIONS = int(os.environ.get("BOB_DEEP_MAX_ITERATIONS", "4"))
BOB_IMAGE_MAX_ITERATIONS = int(os.environ.get("BOB_IMAGE_MAX_ITERATIONS", "3"))
BOB_IMAGE_MODEL = os.environ.get("BOB_IMAGE_MODEL", "gpt-image-2")
BOB_IMAGE_RESPONSE_MODEL = os.environ.get("BOB_IMAGE_RESPONSE_MODEL", BOB_RESPONSE_MODEL)
BOB_IMAGE_DEFAULT_SIZE = os.environ.get("BOB_IMAGE_DEFAULT_SIZE", "2048x2048")
BOB_IMAGE_DEFAULT_QUALITY = os.environ.get("BOB_IMAGE_DEFAULT_QUALITY", "medium")
BOB_IMAGE_DEFAULT_MODERATION = os.environ.get("BOB_IMAGE_DEFAULT_MODERATION", "low")
BOB_IMAGE_INPUT_DETAIL = os.environ.get("BOB_IMAGE_INPUT_DETAIL", "original")
IMAGE_SIZE_ALIASES = {
    "1k": "1024x1024",
    "1ksquare": "1024x1024",
    "portrait": "1024x1536",
    "landscape": "1536x1024",
    "2k": "2048x2048",
    "2ksquare": "2048x2048",
    "2klandscape": "2048x1152",
    "2kportrait": "1152x2048",
    "4k": "3840x2160",
    "4klandscape": "3840x2160",
    "4kportrait": "2160x3840",
}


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


def _normalize_image_size(value: str | None) -> str:
    """Normalize an image size or fall back to Bob's default resolution."""
    normalized = _normalize_resolution(value)
    if not normalized:
        return BOB_IMAGE_DEFAULT_SIZE
    if normalized == "auto":
        return normalized
    if normalized in IMAGE_SIZE_ALIASES:
        return IMAGE_SIZE_ALIASES[normalized]

    parts = normalized.split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        logger.warning(
            "Unsupported image size value '%s'; defaulting to %s",
            value,
            BOB_IMAGE_DEFAULT_SIZE,
        )
        return BOB_IMAGE_DEFAULT_SIZE

    width, height = map(int, parts)
    if (
        width > 3840
        or height > 3840
        or width % 16 != 0
        or height % 16 != 0
        or max(width, height) / min(width, height) > 3
        or width * height < 655_360
        or width * height > 8_294_400
    ):
        logger.warning(
            "Image size '%s' does not satisfy gpt-image-2 constraints; defaulting to %s",
            normalized,
            BOB_IMAGE_DEFAULT_SIZE,
        )
        return BOB_IMAGE_DEFAULT_SIZE

    return normalized


def _normalize_image_quality(value: str | None) -> str:
    """Normalize image quality values."""
    normalized = str(value or BOB_IMAGE_DEFAULT_QUALITY).strip().lower()
    if normalized in {"low", "medium", "high", "auto"}:
        return normalized
    logger.warning(
        "Unsupported image quality '%s'; defaulting to %s",
        value,
        BOB_IMAGE_DEFAULT_QUALITY,
    )
    return BOB_IMAGE_DEFAULT_QUALITY


def _normalize_image_moderation(value: str | None) -> str:
    """Normalize image moderation values."""
    normalized = str(value or BOB_IMAGE_DEFAULT_MODERATION).strip().lower()
    if normalized in {"auto", "low"}:
        return normalized
    logger.warning(
        "Unsupported image moderation '%s'; defaulting to %s",
        value,
        BOB_IMAGE_DEFAULT_MODERATION,
    )
    return BOB_IMAGE_DEFAULT_MODERATION


def _build_input_image_part(image_url: str) -> dict[str, str]:
    """Build an input_image content part with Bob's default detail setting."""
    part = {
        "type": "input_image",
        "image_url": image_url,
    }
    if BOB_IMAGE_INPUT_DETAIL:
        part["detail"] = BOB_IMAGE_INPUT_DETAIL
    return part


async def generate_image(
    prompt: str,
    size: str = BOB_IMAGE_DEFAULT_SIZE,
    quality: str = BOB_IMAGE_DEFAULT_QUALITY,
    moderation: str = BOB_IMAGE_DEFAULT_MODERATION,
    action: str = "auto",
    reference_image_urls: list[str] | None = None,
) -> str | None:
    """
    Generate or edit an image using OpenAI's image API and return a saved file path.

    Args:
        prompt (str): The prompt describing the image to generate.
        size (str): The size of the generated image (default: Bob's configured default).
        quality (str): The requested image quality.
        moderation (str): Moderation strictness for the image generation tool.
        action (str): One of auto/generate/edit.
        reference_image_urls (list[str] | None): Optional reference images to edit.

    Returns:
        str | None: Local file path to the generated image, or None on failure.

    Raises:
        Exception: If image generation fails.

    Example:
        image_url = await generate_image("A cute baby sea otter")
        await channel.send(image_url)
    """
    normalized_action = str(action or "auto").strip().lower()
    if normalized_action not in {"auto", "generate", "edit"}:
        normalized_action = "auto"
    normalized_size = _normalize_image_size(size)
    normalized_quality = _normalize_image_quality(quality)
    normalized_moderation = _normalize_image_moderation(moderation)

    reference_image_urls = list(reference_image_urls or [])

    try:
        # Generate a unique filename for this image
        unique_id = str(uuid.uuid4())[:8]
        filename = f"bob_image_{unique_id}.png"
        filepath = os.path.join(os.getcwd(), filename)

        use_reference_images = normalized_action != "generate" and bool(reference_image_urls)
        if normalized_action == "edit" and not reference_image_urls:
            logger.error("Image edit requested, but no reference images were available.")
            return None

        logger.info(
            "Generating image with prompt='%s' model=%s size=%s quality=%s moderation=%s detail=%s action=%s reference_images=%s",
            prompt,
            BOB_IMAGE_MODEL,
            normalized_size,
            normalized_quality,
            normalized_moderation,
            BOB_IMAGE_INPUT_DETAIL,
            normalized_action,
            len(reference_image_urls),
        )

        if use_reference_images:
            content = [{"type": "input_text", "text": prompt}]
            for image_url in reference_image_urls:
                content.append(_build_input_image_part(image_url))
            request_input = [{
                "role": "user",
                "content": content,
            }]
        else:
            request_input = prompt

        tool_variants = []
        variant_specs = [
            (True, True, True, True),
            (False, True, True, True),
            (True, False, True, True),
            (False, False, True, True),
            (True, True, False, False),
            (False, True, False, False),
            (True, False, False, False),
            (False, False, False, False),
        ]
        seen_variant_keys = set()
        for include_model, include_size, include_quality, include_moderation in variant_specs:
            variant = {"type": "image_generation"}
            if include_model:
                variant["model"] = BOB_IMAGE_MODEL
            if include_size and normalized_size:
                variant["size"] = normalized_size
            if include_quality and normalized_quality:
                variant["quality"] = normalized_quality
            if include_moderation and normalized_moderation:
                variant["moderation"] = normalized_moderation

            variant_key = tuple(sorted(variant.items()))
            if variant_key in seen_variant_keys:
                continue
            seen_variant_keys.add(variant_key)
            tool_variants.append(variant)

        response = None
        last_error = None
        for tool_variant in tool_variants:
            try:
                logger.info(
                    "Bob image request via Responses API using response_model=%s tool=%s",
                    BOB_IMAGE_RESPONSE_MODEL,
                    tool_variant,
                )
                response = await client.responses.create(
                    model=BOB_IMAGE_RESPONSE_MODEL,
                    input=request_input,
                    tools=[tool_variant],
                    text={"verbosity": BOB_TEXT_VERBOSITY},
                )
                break
            except Exception as image_error:
                last_error = image_error
                logger.warning(
                    "Bob image request failed with tool=%s error=%s",
                    tool_variant,
                    image_error,
                )

        if response is None:
            raise last_error

        image_data = [
            output.result
            for output in getattr(response, "output", []) or []
            if getattr(output, "type", None) == "image_generation_call" and getattr(output, "result", None)
        ]

        if not image_data:
            logger.error(
                "Image generation returned no image payload. response_id=%s output_text=%s",
                getattr(response, "id", None),
                getattr(response, "output_text", None),
            )
            return None

        # Extract and decode the base64 image data
        image_bytes = base64.b64decode(image_data[0])

        # Save the image to a file
        with open(filepath, "wb") as f:
            f.write(image_bytes)

        logger.info(f"Image generated and saved to {filepath}")

        # Return the full file path which will be used by Discord to send the image
        return filepath
    except Exception as e:
        logger.error(f"Error generating image: {e}")
        return None

# Define tools for Bob's routed framework - native web search plus image generation/editing.
# Removed send_message tool to enable native citation integration
web_search_tool = {"type": "web_search_preview"}
image_generation_tool = {
    "type": "function",
    "name": "generate_image",
    "description": "Create a new image or edit provided/reference images based on a detailed description.",
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "A detailed description of the image to generate"
            },
            "size": {
                "type": "string",
                "description": "Target image resolution. Use exact WxH values like 2048x2048, 2048x1152, 1152x2048, 1536x1024, 1024x1536, 3840x2160, 2160x3840, or auto. Defaults to 2048x2048."
            },
            "quality": {
                "type": "string",
                "enum": ["low", "medium", "high", "auto"],
                "description": "Image quality. Defaults to medium."
            },
            "moderation": {
                "type": "string",
                "enum": ["low", "auto"],
                "description": "Moderation strictness for image generation. Defaults to low."
            },
            "action": {
                "type": "string",
                "enum": ["auto", "generate", "edit"],
                "description": "Use `edit` when attached or reaction-selected images should be modified, `generate` for a brand new image, or `auto` to infer based on context."
            }
        },
        "required": ["prompt"]
    }
}
fetch_recent_image_tool = {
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
}

search_tools = [web_search_tool]
image_tools = [image_generation_tool, fetch_recent_image_tool]
deep_tools = [web_search_tool, image_generation_tool, fetch_recent_image_tool]
agentic_tools = deep_tools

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


def _text_from_user_input(user_input) -> str:
    """Return a normalized string version of Bob's latest user input."""
    if isinstance(user_input, str):
        return user_input
    return str(user_input or "")


def _bob_request_route(user_input, *, has_images: bool = False) -> str:
    """Choose the lightest response path that can satisfy the request."""
    text = _text_from_user_input(user_input).lower()

    if re.search(r"\b(sora|video|clip|remix|animate|animation|motion)\b", text):
        return "video_removed"

    if re.search(
        r"\b(generate|create|make|draw|render|illustrate|design)\b.*\b(image|picture|photo|art|logo|illustration|portrait|scene)\b",
        text,
    ):
        return "image"

    if re.search(r"\b(draw|render|illustrate|paint|sketch)\b", text):
        return "image"

    if re.search(r"\b(make|create|generate)\s+(me\s+)?(a|an|the)?\s+\w+", text) and not re.search(
        r"\b(list|plan|summary|csv|table|code|script|email|message|reply|response|explanation|strategy|outline|campaign|announcement|workflow|database|file)\b",
        text,
    ):
        return "image"

    if has_images and re.search(
        r"\b(edit|change|replace|remove|swap|instead|background|foreground|make it|turn it|keep the|same but)\b",
        text,
    ):
        return "image"

    if re.search(
        r"\b(latest|current|today|yesterday|this morning|this week|news|price|schedule|weather|search|look up|lookup|web|source|cite|citation)\b",
        text,
    ):
        return "search"

    if re.search(
        r"\b(deep|thorough|research|investigate|compare|analyze|debug|audit|review|plan|strategy|architecture)\b",
        text,
    ):
        return "deep"

    return "chat"


def _extract_response_text(response) -> str:
    """Extract text from a Responses API response."""
    text_parts = []
    for output_item in getattr(response, "output", []) or []:
        if getattr(output_item, "type", None) != "message":
            continue
        for content_item in getattr(output_item, "content", []) or []:
            if getattr(content_item, "type", None) == "output_text":
                text = getattr(content_item, "text", None)
                if text:
                    text_parts.append(text)

    if text_parts:
        return prevent_discord_embeds("\n".join(text_parts).strip())

    output_text = getattr(response, "output_text", None)
    if output_text:
        return prevent_discord_embeds(str(output_text).strip())

    return ""


async def get_response(
    user_input,
    history_text,
    bob_system_prompt,
    discord_channel=None,
    image_urls=None,
    recent_images=None,
):
    """Main response function using lightweight routing before heavier tool calls."""
    try:
        logger.info("=== BOB RESPONSE GENERATION STARTED ===")
        logger.info(f"User input: {user_input}")
        logger.info(f"Has history: {bool(history_text)}")
        logger.info(f"Custom system prompt: {bool(bob_system_prompt)}")
        logger.info(f"Image URLs provided: {image_urls is not None}")
        logger.info(f"Recent images available: {len(recent_images) if recent_images else 0}")
        
        recent_image_lookup = {
            image["image_id"]: image
            for image in (recent_images or [])
            if image.get("image_id") and image.get("url")
        }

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
                "images for analysis when relevant:\n- "
                + "\n- ".join(recent_images_lines)
            )

        # Prepare the base input including system prompt, history, and user query
        base_input = (
            f"System Prompt: {bob_system_prompt}\n\n"
            f"[History Start]\n{history_text}\n[History End]\n\n"
            f"This is the most recent user input: {user_input}"
            f"{recent_images_section}"
        )
        
        # Prepare input with images if any
        if image_urls:
            # Create message content with text and images
            content = [{"type": "input_text", "text": base_input}]
            for url in image_urls:
                content.append(_build_input_image_part(url))
            
            current_input = [{
                "type": "message",
                "role": "user",
                "content": content
            }]
        else:
            current_input = base_input
            
        logger.info(f"Initial input prepared. Has images: {bool(image_urls)}")
        route = _bob_request_route(user_input, has_images=bool(image_urls))
        logger.info("Bob request route: %s", route)

        if route == "video_removed":
            return {
                "content": "video generation is no longer available through bob. i can still help turn that into a still image prompt, storyboard beats, or an edit plan.",
                "image_path": None,
            }

        if route in {"chat", "search"}:
            response_kwargs = {
                "model": BOB_RESPONSE_MODEL,
                "reasoning": {
                    "effort": BOB_CHAT_REASONING_EFFORT,
                    "summary": "auto",
                },
                "input": current_input,
                "text": {"verbosity": BOB_TEXT_VERBOSITY},
            }
            if route == "search":
                response_kwargs["tools"] = search_tools
                response_kwargs["tool_choice"] = "auto"

            response = await client.responses.create(**response_kwargs)
            response_text = _extract_response_text(response)
            if not response_text:
                response_text = "i hit an empty response. try again with a little more context."
            return {
                "content": response_text,
                "image_path": None,
            }

        attached_recent_images = set()
        current_reference_image_urls = list(image_urls or [])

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

        # Tool loop only runs for image generation/editing or explicit deeper work.
        loop_iteration = 0
        final_message = None
        image_path = None
        route_tools = image_tools if route == "image" else deep_tools
        max_iterations = BOB_IMAGE_MAX_ITERATIONS if route == "image" else BOB_DEEP_MAX_ITERATIONS
        consecutive_no_tool_calls = 0
        thinking_steps = []  # Collect all thinking steps for logging
        reasoning_summaries = []  # Collect reasoning summaries
        
        while loop_iteration < max_iterations:
            loop_iteration += 1
            remaining_steps = max_iterations - loop_iteration
            logger.info(f"--- BOB TOOL STEP {loop_iteration}/{max_iterations} ({remaining_steps} steps remaining) ---")
            
            # Add step counter to the input on first iteration
            if loop_iteration == 1:
                step_info = f" [TOOL STEP {loop_iteration}/{max_iterations} - {remaining_steps} steps remaining]"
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
                model=BOB_RESPONSE_MODEL,
                reasoning={
                    "effort": BOB_REASONING_EFFORT,
                    "summary": "auto"
                },
                tools=route_tools,
                input=current_input,
                tool_choice="auto",
                text={"verbosity": BOB_TEXT_VERBOSITY},
            )
            if VERBOSE_TRACES:
                print(response)
            logger.debug("OpenAI API response: %s", response)
            
            # Print full response object for debugging reasoning traces
            if VERBOSE_TRACES:
                print(f"{Fore.MAGENTA}=== FULL BOB RESPONSE OBJECT ==={Style.RESET_ALL}")
                print(f"Response type: {type(response)}")
                print(f"Response ID: {response.id}")
                print(f"Model: {response.model}")
                print(f"Status: {response.status}")
            
            # Check reasoning configuration and usage
            if hasattr(response, 'reasoning') and response.reasoning:
                if VERBOSE_TRACES:
                    print(f"Reasoning config: {response.reasoning}")
            if hasattr(response, 'usage') and response.usage:
                if VERBOSE_TRACES:
                    print(f"Usage: {response.usage}")
                if VERBOSE_TRACES and hasattr(response.usage, 'output_tokens_details'):
                    print(f"Reasoning tokens used: {response.usage.output_tokens_details.reasoning_tokens}")
            
            # Detailed output analysis
            if VERBOSE_TRACES and hasattr(response, 'output') and response.output:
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
            
            if VERBOSE_TRACES:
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
                                size = args.get("size", BOB_IMAGE_DEFAULT_SIZE)
                                quality = args.get("quality", BOB_IMAGE_DEFAULT_QUALITY)
                                moderation = args.get("moderation", BOB_IMAGE_DEFAULT_MODERATION)
                                action = args.get("action", "auto")
                                
                                logger.info(f"=== IMAGE GENERATION TOOL CALL ===")
                                logger.info(f"Prompt: {prompt}")
                                logger.info(f"Size: {size}")
                                logger.info(f"Quality: {quality}")
                                logger.info(f"Moderation: {moderation}")
                                logger.info(f"Action: {action}")
                                logger.info(f"Reference image count: {len(current_reference_image_urls)}")
                                logger.info(f"Full arguments: {args}")
                                
                                # Generate or edit the image
                                image_path = await generate_image(
                                    prompt,
                                    size,
                                    quality=quality,
                                    moderation=moderation,
                                    action=action,
                                    reference_image_urls=current_reference_image_urls,
                                )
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
                                    final_message = "sorry, i couldn't generate that image right now. try again in a moment."
                                    break
                                    
                            except Exception as img_error:
                                logger.error(f"❌ Error processing image generation: {img_error}")
                                final_message = "sorry, i couldn't generate that image right now. try again in a moment."
                                break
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
                                _build_input_image_part(image_metadata["url"])
                            ])
                            attached_recent_images.add(image_id)
                            if image_metadata["url"] not in current_reference_image_urls:
                                current_reference_image_urls.append(image_metadata["url"])
                            continue

                # Break if we generated an image OR found a final message
                if image_path or final_message:
                    break
            
            # If we got a message but no tool calls, use the message directly
            if found_message and not found_tool_call:
                logger.info("Got message with no tool calls - using message directly as final response")
                final_message = current_step_content
                break
                    
            elif found_tool_call:
                consecutive_no_tool_calls = 0  # Reset counter
        
        # Safety check for max iterations reached
        if loop_iteration >= max_iterations:
            logger.warning(f"Reached maximum iterations ({max_iterations}) - forcing response")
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
            if VERBOSE_TRACES and reasoning_summaries:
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
                    step_text = f"STEP {step['step']}/{max_iterations} ({step['remaining']} remaining): {step['content']}"
                    thinking_log.append(step_text)
                    logger.info(step_text)
                
                if VERBOSE_TRACES:
                    full_thinking = "\n\n".join([f"Step {step['step']}: {step['content']}" for step in thinking_steps])
                    print(f"\n=== BOB THINKING PROCESS ({len(thinking_steps)} steps) ===")
                    print(full_thinking)
                    print("=== END THINKING PROCESS ===\n")
        
        logger.info(f"Final response length: {len(response_text)} chars")
        logger.info(f"Final response preview: {response_text[:200]}...")
        logger.info(f"Total tool steps used: {loop_iteration}/{max_iterations}")
        logger.info(f"Image path: {image_path}")
        logger.info("=== BOB RESPONSE GENERATION COMPLETED ===")
        
        if VERBOSE_TRACES:
            print(f"{Fore.GREEN}Bob final response: {response_text}{Style.RESET_ALL}")
        
        # Return in expected format
        return {
            "content": response_text,
            "image_path": image_path,
        }

    except Exception as e:
        logger.error(f"Error in get_response for Bob: {str(e)}")
        return {
            "content": "I apologize, but I encountered an error processing your request.",
            "image_path": None,
        }
