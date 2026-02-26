from openai import OpenAI, AsyncOpenAI
import logging
import os
import openai
from prompts import tommy_system_prompt
from colorama import Fore, Style
from xai_sdk import Client
import uuid
import json
import asyncio
import aiohttp
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# OpenAI setup for Tommy (switching from XAI to get native web search)
client = AsyncOpenAI()

# XAI setup (keeping for image generation)
XAI_API_KEY = os.getenv("XAI_API_KEY")
xai_chat_client = OpenAI(
    api_key=XAI_API_KEY,
    base_url="https://api.x.ai/v1",
)

# Note: XAI client is synchronous, we'll use executor for async operations

# XAI client for image generation
xai_client = Client(api_key=XAI_API_KEY)

# Native web search now handled by main OpenAI client
#client = openai.OpenAI(
#    api_key=LAMBDA_LABS_API_KEY,
#    base_url="https://api.lambdalabs.com/v1",
#)
#DeepSeek_API_Key = os.getenv("DeepSeek_API_Key")
#client = OpenAI(api_key= DeepSeek_API_Key, base_url="https://api.deepseek.com")


system_prompt = tommy_system_prompt

# Create module-level logger
logger = logging.getLogger(__name__)

# Define tools for XAI Grok - includes custom web_search and generate_image
# web_search will be routed to OpenAI's native search behind the scenes
tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information, news, recent events, or any information that might not be in my training data. Use this when users ask about current events, recent news, latest information, or when you need up-to-date facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant information"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": "Send a message response to the user. Use this when you have enough information to provide a complete answer, whether after web searches or for direct responses. This should be your final action to deliver the response to the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "The complete message to send to the user"
                    }
                },
                "required": ["message"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Generate an image based on a detailed description using Grok-2 image model",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "A detailed description of the image to generate"
                    },
                    "image_format": {
                        "type": "string",
                        "enum": ["url", "b64_json"],
                        "description": "Image format (default: url)"
                    }
                },
                "required": ["prompt"]
            }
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

async def call_llm(messages):
    """Call XAI Grok with the current messages and return the response."""
    logger.info(f"Making async XAI Grok API call with {len(messages)} messages")
    
    completion_params = {
        "model": "grok-4",
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto"
    }
    
    logger.info(f"Using model: {completion_params['model']}")
    logger.info(f"Available tools: {len(tools)}")
    
    # XAI client is synchronous, so run it in an executor
    loop = asyncio.get_event_loop()
    resp = await loop.run_in_executor(
        None, 
        lambda: xai_chat_client.chat.completions.create(**completion_params)
    )
    
    # Log response details
    response_message = resp.choices[0].message
    logger.info(f"Grok response received. Has content: {bool(response_message.content)}")
    logger.info(f"Grok response has tool calls: {bool(response_message.tool_calls)}")
    
    if response_message.content:
        logger.info(f"Response content length: {len(response_message.content)} chars")
        logger.info(f"Response content preview: {response_message.content[:200]}...")
    
    messages.append(response_message)
    return resp

async def openai_web_search(query):
    """Perform web search using OpenAI's native web search via responses API."""
    logger.info(f"Executing OpenAI native web search for: {query}")
    
    try:
        # Use OpenAI responses API with native web search
        response = await client.responses.create(
            model='gpt-4o-mini',  # Use cheaper model for web search
            tools=[{"type": "web_search_preview"}],
            input=f"Search for: {query}"
        )
        
        # Process the response to extract search results and citations
        search_text = ""
        citations = []
        
        if hasattr(response, 'output') and response.output:
            for output_item in response.output:
                # Get message content with citations
                if hasattr(output_item, 'type') and output_item.type == 'message':
                    if hasattr(output_item, 'content') and output_item.content:
                        for content_item in output_item.content:
                            if hasattr(content_item, 'type') and content_item.type == 'output_text':
                                if hasattr(content_item, 'text') and content_item.text:
                                    search_text = content_item.text
                                    
                                    # Extract citations
                                    if hasattr(content_item, 'annotations') and content_item.annotations:
                                        for annotation in content_item.annotations:
                                            if hasattr(annotation, 'type') and annotation.type == 'url_citation':
                                                citations.append({
                                                    'title': annotation.title,
                                                    'url': annotation.url
                                                })
        
        logger.info(f"OpenAI web search completed. Text length: {len(search_text)} chars, Citations: {len(citations)}")
        return search_text, citations
        
    except Exception as e:
        logger.error(f"Error in OpenAI web search: {e}")
        return f"Web search failed: {str(e)}", []

async def get_tool_response(response, collected_sources=None):
    """Process tool calls from Grok and route web_search to OpenAI."""
    logger.info("=== PROCESSING GROK TOOL CALL ===")
    
    tool_call = response.choices[0].message.tool_calls[0]
    tool_name = tool_call.function.name
    tool_args = json.loads(tool_call.function.arguments)
    
    logger.info(f"Tool name: {tool_name}")
    logger.info(f"Tool arguments: {tool_args}")
    
    if tool_name == "web_search":
        search_query = tool_args['query']
        
        # Route to OpenAI's native web search
        search_result, citations = await openai_web_search(search_query)
        
        # Format the result for Grok
        tool_result = f"Web Search Results for '{search_query}':\n{search_result}"
        
        # Add citations in a readable format
        if citations:
            tool_result += "\n\nSources:\n"
            for i, citation in enumerate(citations[:10], 1):
                tool_result += f"{i}. {citation['title']} - {citation['url']}\n"
        
        # Store citations for later use
        if collected_sources is not None:
            collected_sources.extend(citations)
            
    elif tool_name == "send_message":
        message_content = tool_args['message']
        
        logger.info(f"Sending message. Length: {len(message_content)} chars")
        
        # Handle source appending if we have collected sources
        if collected_sources:
            logger.info(f"Appending {len(collected_sources)} sources to message")
            message_content += "\n\n**Sources:**\n"
            
            # Limit to first 10 sources to avoid spam
            for source in collected_sources[:10]:
                title = source.get('title', source['url'])
                url = source['url']
                # Format as markdown link with embed prevention
                message_content += f"• [{title}](<{url}>)\n"
        
        # Return special indicator that this is a final message
        tool_result = f"MESSAGE_SENT:{message_content}"
        
    elif tool_name == "generate_image":
        prompt = tool_args.get("prompt")
        image_format = tool_args.get("image_format", "url")
        
        logger.info(f"Generating image with prompt: {prompt}")
        
        # Generate the image using XAI
        image_url = await generate_image(prompt, image_format)
        if image_url:
            tool_result = f"IMAGE_GENERATED:{image_url}|PROMPT:{prompt}"
            logger.info(f"Successfully generated image: {image_url}")
        else:
            tool_result = "IMAGE_GENERATION_FAILED:Error generating image"
            
    else:
        logger.warning(f"Unknown tool called: {tool_name}")
        tool_result = "Tool not implemented"
    
    tool_response = {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": tool_name,
        "content": tool_result,
    }
    
    logger.info("=== TOOL CALL PROCESSING COMPLETED ===")
    return tool_response

async def generate_image(prompt: str, image_format: str = "url") -> str:
    """
    Generate an image using XAI's Grok image API.

    Args:
        prompt (str): The prompt describing the image to generate.
        image_format (str): The format of the generated image (default: "url").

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
        
        # Generate the image using XAI's Grok API
        response = xai_client.image.sample(
            model="grok-2-image",
            prompt=prompt,
            image_format=image_format
        )
        
        logger.info(f"Image generated successfully: {response.url}")
        return response.url
        
    except Exception as e:
        logger.error(f"Error generating image: {e}")
        return None

async def get_response(user_input, history_text, system_prompt, discord_channel=None):
    """Main response function using XAI Grok-4 with hybrid OpenAI web search."""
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
        logger.info(f"Initial message count: {len(messages)}")
        initial_user_message_index = len(messages) - 1  # Track the initial user message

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
            logger.info(f"Current message count: {len(messages)}")
            
            # Add step counter to the initial user message on first iteration
            if loop_iteration == 1:
                step_info = f" [THINKING STEP {loop_iteration}/{MAX_ITERATIONS} - {remaining_steps} steps remaining]"
                messages[initial_user_message_index]["content"] += step_info
            
            resp = await call_llm(messages)
            logger.info(f"Grok response received. Model: {resp.model}")
            
            # Collect thinking step if no tool calls
            if resp.choices[0].message.tool_calls is None and resp.choices[0].message.content:
                thinking_steps.append({
                    "step": loop_iteration,
                    "remaining": remaining_steps,
                    "content": resp.choices[0].message.content
                })
                
                logger.info("No tool calls detected - using message directly as final response")
                final_message = resp.choices[0].message.content
                break
                    
            # Handle tool calls
            elif resp.choices[0].message.tool_calls:
                logger.info(f"Tool calls detected: {len(resp.choices[0].message.tool_calls)}")
                
                # Process the tool call (routing web_search to OpenAI)
                tool_response = await get_tool_response(resp, collected_sources)
                messages.append(tool_response)
                
                # Check if this was a send_message or image generation (end conditions)
                if tool_response.get("content", "").startswith("MESSAGE_SENT:"):
                    final_message = tool_response["content"][13:]  # Remove "MESSAGE_SENT:" prefix
                    logger.info("Send message tool call detected - ending agentic loop")
                    break
                elif tool_response.get("content", "").startswith("IMAGE_GENERATED:"):
                    # Parse image result
                    content = tool_response["content"]
                    if "|PROMPT:" in content:
                        image_url = content.split("|PROMPT:")[0][16:]  # Remove "IMAGE_GENERATED:" prefix
                        prompt = content.split("|PROMPT:")[1]
                    else:
                        image_url = content[16:]  # Remove "IMAGE_GENERATED:" prefix
                    
                    final_message = "image generated successfully! here's what tommy created for you."
                    logger.info(f"Image generation complete: {image_url}")
                    break
                elif tool_response.get("content", "") == "IMAGE_GENERATION_FAILED:Error generating image":
                    final_message = "sorry, i couldn't generate that image right now. try again?"
                    logger.info("Image generation failed")
                    break
        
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
            full_thinking = "\n\n".join([f"Step {step['step']}: {step['content']}" for step in thinking_steps])
            print(f"\n=== TOMMY THINKING PROCESS ({len(thinking_steps)} steps) ===")
            print(full_thinking)
            print("=== END THINKING PROCESS ===\n")
        
        logger.info(f"Final response length: {len(response_text)} chars")
        logger.info(f"Final response preview: {response_text[:200]}...")
        logger.info(f"Total thinking steps used: {loop_iteration}/{MAX_ITERATIONS}")
        logger.info(f"Image URL: {image_url}")
        logger.info("=== TOMMY AGENTIC RESPONSE GENERATION COMPLETED ===")
        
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
