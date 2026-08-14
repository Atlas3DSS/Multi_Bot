from openai import OpenAI
import logging
import os
import httpx
import re
from prompts import tommy_system_prompt
from colorama import Fore, Style
from xai_sdk import Client
import json
import asyncio
import uuid
from urllib.parse import unquote, urlparse
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# XAI setup for Tommy text and image generation.
XAI_API_KEY = os.getenv("XAI_API_KEY")
TOMMY_TEXT_MODEL = os.getenv("TOMMY_MODEL", "grok-4.6")
TOMMY_IMAGE_MODEL = os.getenv("TOMMY_IMAGE_MODEL", "grok-imagine-image-quality")
X_BEARER_TOKEN = (
    os.getenv("X_BEARER_TOKEN")
    or os.getenv("x_bearer_token")
    or os.getenv("BEARER_TOKEN")
)
X_API_BASE_URL = "https://api.x.com/2"
MAX_X_POST_TEXT_CHARS = 1000
xai_chat_client = OpenAI(
    api_key=XAI_API_KEY,
    base_url="https://api.x.ai/v1",
    timeout=httpx.Timeout(3600.0),
)

# Note: XAI client is synchronous, we'll use executor for async operations

# XAI client for image generation
xai_client = Client(api_key=XAI_API_KEY)

system_prompt = tommy_system_prompt

# Create module-level logger
logger = logging.getLogger(__name__)
VERBOSE_TRACES = os.environ.get("BOT_VERBOSE_TRACES", "0") == "1"

# Define tools for xAI Grok Responses API.
tools = [
    {
        "type": "web_search",
        "enable_image_understanding": True,
        "enable_image_search": True,
    },
    {
        "type": "x_search",
        "enable_image_understanding": True,
        "enable_video_understanding": True,
    },
    {
        "type": "function",
        "name": "get_x_user_posts",
        "description": (
            "Fetch exact recent posts from one X/Twitter user timeline using the X API. "
            "Use this for requests like last N tweets/posts from @handle, exact timeline analysis, "
            "or excluding retweets/replies. Returns raw post objects and an exact returned_count."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "handle": {
                    "type": "string",
                    "description": "X/Twitter username, with or without @."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Number of qualifying posts to fetch. Use 50 when the user asks for last 50."
                },
                "exclude_retweets": {
                    "type": "boolean",
                    "description": "Exclude retweets from the returned posts. Default true."
                },
                "exclude_replies": {
                    "type": "boolean",
                    "description": "Exclude replies when the user asks for original posts only. Default false."
                }
            },
            "required": ["handle"]
        }
    },
    {
        "type": "function",
        "name": "generate_image",
        "description": "Generate an image based on a detailed description using Grok Imagine. Returns a temporary image URL for Discord.",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "A detailed description of the image to generate"
                },
                "aspect_ratio": {
                    "type": "string",
                    "enum": ["auto", "1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "2:1", "1:2", "19.5:9", "9:19.5", "20:9", "9:20"],
                    "description": "Desired image aspect ratio. Use auto if the prompt does not specify one."
                },
                "resolution": {
                    "type": "string",
                    "enum": ["1k", "2k"],
                    "description": "Desired output resolution. Use 1k unless the user asks for high resolution."
                }
            },
            "required": ["prompt"]
        }
    }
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

def item_get(item, key, default=None):
    """Read a field from either an OpenAI SDK object or a plain dict."""
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)

def response_output_items(response):
    """Return Responses API output items as a local history list."""
    return list(item_get(response, "output", []) or [])

def response_reasoning_items(response):
    """Return only reasoning output items, excluding any visible assistant text."""
    return [
        output_item
        for output_item in response_output_items(response)
        if item_get(output_item, "type") == "reasoning"
    ]

def extract_response_text(response):
    """Extract assistant text from a Responses API response."""
    output_text = item_get(response, "output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    text_parts = []
    for output_item in response_output_items(response):
        item_type = item_get(output_item, "type")
        if item_type == "message":
            for content_item in item_get(output_item, "content", []) or []:
                content_type = item_get(content_item, "type")
                if content_type in {"output_text", "text"}:
                    text = item_get(content_item, "text")
                    if text:
                        text_parts.append(text)
        elif item_type in {"output_text", "text"}:
            text = item_get(output_item, "text")
            if text:
                text_parts.append(text)

    return "\n".join(text_parts).strip()

def extract_tool_calls(response):
    """Extract function calls from a Responses API response."""
    return [
        output_item
        for output_item in response_output_items(response)
        if item_get(output_item, "type") == "function_call"
    ]

def source_from_citation(citation):
    """Normalize xAI/OpenAI citation objects into a small source dict."""
    if isinstance(citation, str):
        return {"title": citation, "url": citation}

    url = item_get(citation, "url") or item_get(citation, "uri")
    title = item_get(citation, "title") or item_get(citation, "name") or url
    if not url:
        return None
    return {"title": title or url, "url": url}

def extract_response_sources(response):
    """Extract citations/sources from native xAI web_search and x_search output."""
    sources = []

    for citation in item_get(response, "citations", []) or []:
        source = source_from_citation(citation)
        if source:
            sources.append(source)

    for output_item in response_output_items(response):
        if item_get(output_item, "type") != "message":
            continue
        for content_item in item_get(output_item, "content", []) or []:
            for annotation in item_get(content_item, "annotations", []) or []:
                source = source_from_citation(annotation)
                if source:
                    sources.append(source)

    deduped = []
    seen_urls = set()
    for source in sources:
        url = source["url"]
        if url in seen_urls:
            continue
        seen_urls.add(url)
        deduped.append(source)

    return deduped

def append_sources(message_content, sources):
    """Append source links to a final Discord message."""
    if not sources:
        return message_content

    unique_sources = []
    seen_urls = set()
    for source in sources:
        url = source["url"]
        if url in seen_urls:
            continue
        seen_urls.add(url)
        unique_sources.append(source)

    message_content = remove_existing_sources_section(message_content)
    message_content += "\n\n**Sources**\n"
    for index, source in enumerate(unique_sources[:6], start=1):
        title = source_display_title(source, index)
        url = source["url"]
        message_content += f"- [{title}](<{url}>)\n"

    return message_content

def source_display_title(source, index):
    """Return a readable source label for Discord."""
    url = source["url"]
    title = str(source.get("title") or "").strip()

    if not title or title == url or re.fullmatch(r"\[?\d+\]?", title):
        parsed = urlparse(url)
        host = parsed.netloc.lower().removeprefix("www.")
        path_parts = [part for part in parsed.path.split("/") if part]

        if host in {"x.com", "twitter.com"} and path_parts:
            return f"X @{path_parts[0]}"

        if host.endswith("wikipedia.org") and path_parts:
            page_title = unquote(path_parts[-1]).replace("_", " ")
            return f"Wikipedia: {page_title}"

        return host or f"Source {index}"

    return title[:90] + "..." if len(title) > 90 else title

def remove_existing_sources_section(text):
    """Remove model-written source sections before appending normalized sources."""
    return re.sub(
        r"\n{1,3}\*\*sources:?\*\*\s*\n.*\Z",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ).rstrip()

def normalize_discord_search_text(text, *, remove_inline_citations=False):
    """Clean native search output into a readable Discord response."""
    if not text:
        return text

    cleaned = text
    if remove_inline_citations:
        cleaned = re.sub(r"\[\[\d+\]\]\(<\S+>\)|\[\[\d+\]\]\(\S+\)", "", cleaned)

    cleaned = re.sub(r"(?<!^)(\*\*•)", r"\n\1", cleaned)

    normalized_lines = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            normalized_lines.append("")
            continue

        lower_line = line.lower()
        if (
            lower_line.startswith("i need more details")
            or lower_line.startswith("let me search")
            or lower_line.startswith("let me look")
            or ("let me" in lower_line and ("search" in lower_line or "open" in lower_line))
        ):
            continue

        bold_bullet_match = re.fullmatch(r"\*\*•\s*(.*?)\*\*", line)
        if bold_bullet_match:
            line = f"- {bold_bullet_match.group(1).strip()}"
        elif line.startswith("• "):
            line = f"- {line[2:].strip()}"

        normalized_lines.append(line)

    cleaned = "\n".join(normalized_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned

def unwrap_tool_json_response(text):
    """Recover gracefully if a model writes tool-call JSON as visible text."""
    if not text:
        return text

    stripped = text.strip()
    fenced_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        stripped = fenced_match.group(1).strip()

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return text

    if not isinstance(payload, dict):
        return text

    if payload.get("name") != "send_message":
        return text

    arguments = payload.get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return text

    message = arguments.get("message") if isinstance(arguments, dict) else None
    return message if message else text

def extract_text_tool_request(text):
    """Detect tool-call JSON that the model wrote as text instead of an API call."""
    if not text:
        return None

    stripped = text.strip()
    fenced_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        stripped = fenced_match.group(1).strip()

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None

    tool_name = payload.get("name")
    if tool_name not in {"generate_image", "get_x_user_posts", "send_message"}:
        return None

    arguments = payload.get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}

    if not isinstance(arguments, dict):
        arguments = {}

    return {"name": tool_name, "arguments": arguments}

def build_synthetic_tool_call(tool_request):
    """Build a Responses-compatible function call item for text-emitted tool JSON."""
    call_id = f"manual_{uuid.uuid4().hex}"
    return {
        "type": "function_call",
        "id": f"fc_{uuid.uuid4().hex}",
        "call_id": call_id,
        "name": tool_request["name"],
        "arguments": json.dumps(tool_request["arguments"]),
        "status": "completed",
    }

def normalize_x_handle(handle):
    """Normalize a user-supplied X handle without logging or touching credentials."""
    if not handle:
        return ""

    handle = str(handle).strip()
    if handle.startswith("http://") or handle.startswith("https://"):
        parsed = urlparse(handle)
        parts = [part for part in parsed.path.split("/") if part]
        handle = parts[0] if parts else ""

    handle = handle.lstrip("@").strip()
    return re.sub(r"[^A-Za-z0-9_]", "", handle)

def clamp_x_post_limit(limit, default=50):
    """Clamp requested X post count to the range the local tool supports."""
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = default
    return max(1, min(100, value))

def truncate_x_post_text(text):
    """Keep X timeline tool output bounded for model context."""
    text = text or ""
    if len(text) <= MAX_X_POST_TEXT_CHARS:
        return text
    return text[:MAX_X_POST_TEXT_CHARS].rstrip() + "..."

def build_x_post_url(username, post_id):
    return f"https://x.com/{username}/status/{post_id}"

def x_api_error_payload(response, endpoint):
    """Return a compact error payload for failed X API responses."""
    try:
        body = response.json()
    except Exception:
        body = response.text[:500]

    payload = {
        "status": "error",
        "error_type": "x_api_http_error",
        "endpoint": endpoint,
        "status_code": response.status_code,
        "message": "X API request failed.",
        "body": body,
    }

    reset_header = response.headers.get("x-rate-limit-reset")
    remaining_header = response.headers.get("x-rate-limit-remaining")
    if reset_header:
        payload["rate_limit_reset"] = reset_header
    if remaining_header:
        payload["rate_limit_remaining"] = remaining_header

    return payload

async def fetch_x_user_posts(
    handle,
    *,
    limit=50,
    exclude_retweets=True,
    exclude_replies=False,
):
    """Fetch exact recent X posts from a user's timeline using the X API."""
    normalized_handle = normalize_x_handle(handle)
    requested_limit = clamp_x_post_limit(limit)
    exclude_retweets = bool(exclude_retweets)
    exclude_replies = bool(exclude_replies)

    if not X_BEARER_TOKEN:
        return {
            "status": "error",
            "error_type": "missing_x_bearer_token",
            "message": "X_BEARER_TOKEN/x_bearer_token is not configured.",
            "handle": f"@{normalized_handle}" if normalized_handle else handle,
            "requested_limit": requested_limit,
        }

    if not normalized_handle:
        return {
            "status": "error",
            "error_type": "invalid_handle",
            "message": "No valid X handle was provided.",
            "requested_limit": requested_limit,
        }

    headers = {"Authorization": f"Bearer {X_BEARER_TOKEN}"}
    user_url = f"{X_API_BASE_URL}/users/by/username/{normalized_handle}"
    user_params = {"user.fields": "id,name,username,verified,description,public_metrics"}

    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
        user_response = await client.get(user_url, headers=headers, params=user_params)
        if user_response.status_code >= 400:
            return x_api_error_payload(user_response, "users/by/username")

        user_payload = user_response.json()
        user_data = user_payload.get("data")
        if not user_data or not user_data.get("id"):
            return {
                "status": "error",
                "error_type": "user_not_found",
                "message": f"X user @{normalized_handle} was not found.",
                "handle": f"@{normalized_handle}",
                "requested_limit": requested_limit,
                "body": user_payload,
            }

        user_id = user_data["id"]
        username = user_data.get("username") or normalized_handle
        posts_url = f"{X_API_BASE_URL}/users/{user_id}/tweets"
        posts = []
        next_token = None
        pages_fetched = 0
        last_headers = {}

        while len(posts) < requested_limit:
            page_size = max(5, min(100, requested_limit - len(posts)))
            exclude_parts = []
            if exclude_retweets:
                exclude_parts.append("retweets")
            if exclude_replies:
                exclude_parts.append("replies")

            post_params = {
                "max_results": page_size,
                "tweet.fields": "created_at,public_metrics,referenced_tweets,conversation_id,lang,source",
            }
            if exclude_parts:
                post_params["exclude"] = ",".join(exclude_parts)
            if next_token:
                post_params["pagination_token"] = next_token

            posts_response = await client.get(posts_url, headers=headers, params=post_params)
            last_headers = posts_response.headers
            pages_fetched += 1
            if posts_response.status_code >= 400:
                return x_api_error_payload(posts_response, "users/:id/tweets")

            posts_payload = posts_response.json()
            for post in posts_payload.get("data", []) or []:
                references = post.get("referenced_tweets") or []
                if exclude_retweets and any(ref.get("type") == "retweeted" for ref in references):
                    continue
                if exclude_replies and any(ref.get("type") == "replied_to" for ref in references):
                    continue

                post_id = post.get("id")
                if not post_id:
                    continue

                posts.append({
                    "index": len(posts) + 1,
                    "id": post_id,
                    "url": build_x_post_url(username, post_id),
                    "created_at": post.get("created_at"),
                    "text": truncate_x_post_text(post.get("text")),
                    "public_metrics": post.get("public_metrics") or {},
                    "conversation_id": post.get("conversation_id"),
                    "lang": post.get("lang"),
                })

                if len(posts) >= requested_limit:
                    break

            next_token = (posts_payload.get("meta") or {}).get("next_token")
            if not next_token:
                break

        result = {
            "status": "ok",
            "source": "x_api_user_timeline",
            "handle": f"@{username}",
            "user": {
                "id": user_id,
                "name": user_data.get("name"),
                "username": username,
                "verified": user_data.get("verified"),
                "description": user_data.get("description"),
                "public_metrics": user_data.get("public_metrics") or {},
            },
            "requested_limit": requested_limit,
            "returned_count": len(posts),
            "exclude_retweets": exclude_retweets,
            "exclude_replies": exclude_replies,
            "pages_fetched": pages_fetched,
            "complete": len(posts) >= requested_limit,
            "posts": posts,
        }

        if last_headers.get("x-rate-limit-remaining"):
            result["rate_limit_remaining"] = last_headers.get("x-rate-limit-remaining")
        if last_headers.get("x-rate-limit-reset"):
            result["rate_limit_reset"] = last_headers.get("x-rate-limit-reset")

        return result

async def call_llm(messages):
    """Call XAI Grok Responses API with local-only state and return the response."""
    logger.info(f"Making async XAI Grok Responses API call with {len(messages)} local input items")
    
    response_params = {
        "model": TOMMY_TEXT_MODEL,
        "input": messages,
        "tools": tools,
        "tool_choice": "auto",
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    
    logger.info(f"Using model: {response_params['model']} with store=False")
    logger.info(f"Available tools: {len(tools)}")
    
    # XAI client is synchronous, so run it in an executor
    loop = asyncio.get_event_loop()
    resp = await loop.run_in_executor(
        None, 
        lambda: xai_chat_client.responses.create(**response_params)
    )
    
    # Log response details
    response_text = extract_response_text(resp)
    tool_calls = extract_tool_calls(resp)
    logger.info(f"Grok response received. Has content: {bool(response_text)}")
    logger.info(f"Grok response has tool calls: {bool(tool_calls)}")
    
    if response_text:
        logger.info(f"Response content length: {len(response_text)} chars")
        logger.info(f"Response content preview: {response_text[:200]}...")
    
    return resp

async def get_tool_response(tool_call, collected_sources=None, discord_channel=None):
    """Process local function tool calls from Grok."""
    logger.info("=== PROCESSING GROK TOOL CALL ===")
    
    tool_name = item_get(tool_call, "name")
    raw_tool_args = item_get(tool_call, "arguments", "{}")
    try:
        tool_args = json.loads(raw_tool_args) if isinstance(raw_tool_args, str) else (raw_tool_args or {})
    except json.JSONDecodeError:
        logger.warning("Invalid JSON tool arguments from Grok: %s", raw_tool_args)
        tool_args = {}
    
    logger.info(f"Tool name: {tool_name}")
    logger.info(f"Tool arguments: {tool_args}")

    generated_image_url = None
    
    if tool_name == "generate_image":
        prompt = tool_args.get("prompt")
        aspect_ratio = tool_args.get("aspect_ratio", "auto")
        resolution = tool_args.get("resolution")
        
        logger.info(f"Generating image with prompt: {prompt}")
        
        # Generate the image using XAI
        image_url = await generate_image(
            prompt,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            discord_channel=discord_channel,
        )
        if image_url:
            generated_image_url = image_url
            tool_result = "IMAGE_GENERATED:Image created successfully and will be attached separately to the final Discord response."
            logger.info(f"Successfully generated image: {image_url}")
        else:
            tool_result = "IMAGE_GENERATION_FAILED:Error generating image"

    elif tool_name == "get_x_user_posts":
        handle = tool_args.get("handle")
        limit = clamp_x_post_limit(tool_args.get("limit", 50))
        exclude_retweets = tool_args.get("exclude_retweets", True)
        exclude_replies = tool_args.get("exclude_replies", False)

        logger.info(
            "Fetching exact X timeline handle=%s limit=%s exclude_retweets=%s exclude_replies=%s",
            handle,
            limit,
            exclude_retweets,
            exclude_replies,
        )

        timeline_result = await fetch_x_user_posts(
            handle,
            limit=limit,
            exclude_retweets=exclude_retweets,
            exclude_replies=exclude_replies,
        )

        if timeline_result.get("status") == "ok":
            logger.info(
                "Fetched exact X timeline for %s: requested=%s returned=%s pages=%s complete=%s",
                timeline_result.get("handle"),
                timeline_result.get("requested_limit"),
                timeline_result.get("returned_count"),
                timeline_result.get("pages_fetched"),
                timeline_result.get("complete"),
            )

            if collected_sources is not None:
                for post in timeline_result.get("posts", [])[:10]:
                    collected_sources.append({
                        "title": f"{timeline_result.get('handle')} post {post.get('index')}",
                        "url": post["url"],
                    })
        else:
            logger.warning(
                "Exact X timeline fetch failed for %s: %s",
                handle,
                timeline_result.get("error_type") or timeline_result.get("message"),
            )

        tool_result = json.dumps(timeline_result, ensure_ascii=False)
            
    else:
        logger.warning(f"Unknown tool called: {tool_name}")
        tool_result = "Tool not implemented"
    
    call_id = item_get(tool_call, "call_id") or item_get(tool_call, "id")
    tool_response = {
        "type": "function_call_output",
        "call_id": call_id,
        "output": tool_result,
    }
    if generated_image_url:
        tool_response["_image_url"] = generated_image_url
    
    logger.info("=== TOOL CALL PROCESSING COMPLETED ===")
    return tool_response

def looks_transient_image_error(error):
    """Return True for errors worth retrying automatically."""
    status_code = getattr(error, "status_code", None) or getattr(error, "status", None)
    if status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
        return True

    message = str(error).lower()
    transient_markers = (
        "503",
        "temporarily unavailable",
        "server error",
        "server overloaded",
        "overloaded",
        "rate limit",
        "rate_limit",
        "timeout",
        "timed out",
        "try again",
        "unavailable",
    )
    return any(marker in message for marker in transient_markers)

async def maybe_send_retry_notice(discord_channel, text):
    """Best-effort Discord notice for long-running automatic retries."""
    if discord_channel is None:
        return
    try:
        await discord_channel.send(text)
    except Exception as notice_error:
        logger.debug("Failed to send Tommy retry notice: %s", notice_error)

async def generate_image(
    prompt: str,
    aspect_ratio: str = "auto",
    resolution: str | None = None,
    discord_channel=None,
) -> str:
    """
    Generate an image using xAI's Grok Imagine API.

    Args:
        prompt (str): The prompt describing the image to generate.
        aspect_ratio (str): Desired image aspect ratio.
        resolution (str | None): Optional output resolution ("1k" or "2k").

    Returns:
        str: A URL to the generated image.

    Raises:
        Exception: If image generation fails.

    Example:
        image_url = await generate_image("A cat in a tree")
        await channel.send(image_url)
    """
    try:
        logger.info(f"Generating image with prompt: {prompt}")
        
        request_kwargs = {
            "model": TOMMY_IMAGE_MODEL,
            "prompt": prompt,
            "image_format": "url",
        }
        if aspect_ratio and aspect_ratio != "auto":
            request_kwargs["aspect_ratio"] = aspect_ratio
        if resolution:
            request_kwargs["resolution"] = resolution

        loop = asyncio.get_event_loop()
        max_attempts = 3
        delay_seconds = 3
        last_error = None

        for attempt in range(1, max_attempts + 1):
            try:
                response = await loop.run_in_executor(
                    None,
                    lambda: xai_client.image.sample(**request_kwargs)
                )
                break
            except Exception as error:
                last_error = error
                should_retry = looks_transient_image_error(error) and attempt < max_attempts
                logger.warning(
                    "Tommy image generation failed on attempt %s/%s retry=%s: %s",
                    attempt,
                    max_attempts,
                    should_retry,
                    error,
                )
                if not should_retry:
                    raise

                if attempt == 1:
                    await maybe_send_retry_notice(
                        discord_channel,
                        "image generation hit a temporary xAI hiccup. retrying now, no need to resend.",
                    )
                await asyncio.sleep(delay_seconds)
                delay_seconds *= 2
        else:
            raise last_error

        if getattr(response, "respect_moderation", True) is False:
            logger.warning("Grok Imagine filtered the image by moderation")
            return None

        image_url = getattr(response, "url", None)
        logger.info(f"Image generated successfully with {TOMMY_IMAGE_MODEL}: {image_url}")
        return image_url
        
    except Exception as e:
        logger.error(f"Error generating image: {e}")
        return None

async def get_response(user_input, history_text, system_prompt, discord_channel=None):
    """Main response function using xAI Grok Responses API with local-only state."""
    try:
        logger.info("=== TOMMY AGENTIC RESPONSE GENERATION STARTED ===")
        logger.info(f"User input: {user_input}")
        logger.info(f"Has history: {bool(history_text)}")
        logger.info(f"Custom system prompt: {bool(system_prompt)}")
        
        messages = []
        collected_sources = []
        
        # Add system prompt
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
            logger.info("Using custom system prompt")
        else:
            messages.append({"role": "system", "content": tommy_system_prompt})
            logger.info("Using default tommy system prompt")
        
        # Add history if provided
        if history_text:
            content = (
                f"Here's the chat history for the current channel:\n"
                f"{history_text}\n"
                f"This is the most recent user input: {user_input}"
            )
            logger.info(f"Including history in context. History length: {len(history_text)} chars")
        else:
            content = user_input
            logger.info("No history provided, using direct user input")
            
        messages.append({"role": "user", "content": content})
        logger.info(f"Initial local input item count: {len(messages)}")

        # Fully agentic loop - Grok's "thinking time" to search and reason
        loop_iteration = 0
        final_message = None
        image_url = None
        MAX_ITERATIONS = 10  # Maximum thinking steps
        thinking_steps = []  # Collect all thinking steps for logging
        
        while loop_iteration < MAX_ITERATIONS:
            loop_iteration += 1
            remaining_steps = MAX_ITERATIONS - loop_iteration
            logger.info(f"--- TOMMY THINKING STEP {loop_iteration}/{MAX_ITERATIONS} ({remaining_steps} steps remaining) ---")
            logger.info(f"Current local input item count: {len(messages)}")
            
            resp = await call_llm(messages)
            logger.info(f"Grok response received. Model: {resp.model}")
            response_text = extract_response_text(resp)
            tool_calls = extract_tool_calls(resp)
            response_sources = extract_response_sources(resp)
            if response_sources:
                logger.info(f"Collected {len(response_sources)} native search sources from Grok response")
                collected_sources.extend(response_sources)

            synthetic_tool_calls = []
            text_tool_request = extract_text_tool_request(response_text)
            if text_tool_request:
                if text_tool_request["name"] == "send_message":
                    message_content = text_tool_request["arguments"].get("message")
                    if message_content:
                        logger.warning("Grok emitted send_message JSON as text; unwrapping it as the final response")
                        final_message = message_content
                        break

                logger.warning(
                    "Grok emitted %s tool call as text; executing it as a synthetic tool call",
                    text_tool_request["name"],
                )
                synthetic_tool_calls = [build_synthetic_tool_call(text_tool_request)]
                tool_calls = synthetic_tool_calls
            
            # Collect thinking step if no tool calls
            if not tool_calls and response_text:
                thinking_steps.append({
                    "step": loop_iteration,
                    "remaining": remaining_steps,
                    "content": response_text
                })
                
                logger.info("No tool calls detected - using message directly as final response")
                final_message = response_text
                break
                    
            # Handle tool calls
            elif tool_calls:
                logger.info(f"Tool calls detected: {len(tool_calls)}")
                if synthetic_tool_calls:
                    messages.extend(response_reasoning_items(resp))
                    messages.extend(synthetic_tool_calls)
                else:
                    messages.extend(response_output_items(resp))
                
                for tool_call in tool_calls:
                    # Process local function tool calls such as image generation.
                    tool_response = await get_tool_response(
                        tool_call,
                        collected_sources,
                        discord_channel=discord_channel,
                    )
                    tool_image_url = tool_response.pop("_image_url", None)
                    messages.append(tool_response)
                    tool_output = tool_response.get("output", "")

                    # Image generation is a tool step; Grok gets another turn to compose the final reply.
                    if tool_output.startswith("IMAGE_GENERATED:"):
                        image_url = tool_image_url or image_url
                        logger.info(f"Image generation complete: {image_url}")
                        continue
                    elif tool_output == "IMAGE_GENERATION_FAILED:Error generating image":
                        logger.info("Image generation failed")
                        continue

                if final_message:
                    break
            else:
                logger.warning("Grok response had no text and no tool calls")
        
        # Safety check for max iterations reached
        if loop_iteration >= MAX_ITERATIONS:
            logger.warning(f"Reached maximum iterations ({MAX_ITERATIONS}) - forcing response")
            if not final_message:
                final_message = thinking_steps[-1]["content"] if thinking_steps else "hmm, something went a bit sideways. try that again?"
        
        # Use final_message or fallback
        if final_message:
            response_text = final_message
            logger.info("Using final message from Grok agentic loop")
        else:
            response_text = thinking_steps[-1]["content"] if thinking_steps else "hmm, something went a bit sideways. try that again?"
            logger.info("Fallback: using last thinking step")

        response_text = unwrap_tool_json_response(response_text)
        response_text = normalize_discord_search_text(
            response_text,
            remove_inline_citations=bool(collected_sources),
        )

        if collected_sources:
            logger.info(f"Appending {len(collected_sources)} native search sources to final message")
            response_text = append_sources(response_text, collected_sources)
        
        # Apply embed prevention to final response
        response_text = prevent_discord_embeds(response_text)
        logger.info("Applied Discord embed prevention to final response")
        
        # Log all thinking steps
        if thinking_steps:
            logger.info("=== TOMMY THINKING PROCESS ===")
            
            thinking_log = []
            for step in thinking_steps:
                step_text = f"STEP {step['step']}/{MAX_ITERATIONS} ({step['remaining']} remaining): {step['content']}"
                thinking_log.append(step_text)
                logger.info(step_text)
            
            # Print concatenated thinking process to console
            if VERBOSE_TRACES:
                full_thinking = "\n\n".join([f"Step {step['step']}: {step['content']}" for step in thinking_steps])
                print(f"\n=== TOMMY THINKING PROCESS ({len(thinking_steps)} steps) ===")
                print(full_thinking)
                print("=== END THINKING PROCESS ===\n")
        
        logger.info(f"Final response length: {len(response_text)} chars")
        logger.info(f"Final response preview: {response_text[:200]}...")
        logger.info(f"Total thinking steps used: {loop_iteration}/{MAX_ITERATIONS}")
        logger.info(f"Image URL: {image_url}")
        logger.info("=== TOMMY AGENTIC RESPONSE GENERATION COMPLETED ===")
        
        if VERBOSE_TRACES:
            print(f"{Fore.RED}Tommy final response: {response_text}{Style.RESET_ALL}")
        
        # Return in expected format
        return {
            "content": response_text,
            "image_url": image_url
        }

    except Exception as e:
        logger.error(f"Error in get_response for Tommy: {str(e)}")
        return {
            "content": "something went sideways in my brain - try that again?",
            "image_url": None
        }
