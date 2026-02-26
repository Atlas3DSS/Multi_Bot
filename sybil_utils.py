import os
from openai import OpenAI, AsyncOpenAI
from dotenv import load_dotenv
import logging
import aiohttp
import json
import re
from bs4 import BeautifulSoup
from prompts import sybil_system_prompt
from colorama import Fore, Style, init

# Initialize colorama for colored console output
init(autoreset=True)

# Load environment variables
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Initialize OpenRouter clients for text generation (sync and async)
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

async_client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

# Initialize OpenAI client for native web search
openai_client = AsyncOpenAI()  # Uses OPENAI_API_KEY env var

async def generate_image_ideogram(prompt, aspect_ratio="ASPECT_1_1", model="V_2"):
    ideaogram_api_key = os.getenv("IDEAOGRAM_API_KEY")
    logging.info("Starting to generate image with Ideogram...")
    try:
        url = "https://api.ideogram.ai/generate"
        headers = {
            "Api-Key": ideaogram_api_key,
            "Content-Type": "application/json"
        }
        payload = {
            "image_request": {
                "prompt": prompt,
                "aspect_ratio": aspect_ratio,
                "model": model,
                "magic_prompt_option": "ON"
            }
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json=payload) as response:
                response_text = await response.text()
                if response.status == 200:
                    data = json.loads(response_text)
                    if 'data' in data and len(data['data']) > 0 and 'url' in data['data'][0]:
                        image_url = data['data'][0]['url']
                        logging.info("Image generated successfully. URL: %s", image_url)
                        return image_url
                    logging.error(f"Ideogram API returned unexpected data structure: {data}")
                    return None
                logging.error(f"Failed to generate image. Status: {response.status}, Response: {response_text}")
                return None
    except Exception as e:
        logging.error("An error occurred while generating the image: %s", e)
        return None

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

async def openai_web_search(query):
    """Perform web search using OpenAI's native web search via responses API."""
    logging.info(f"Executing OpenAI native web search for: {query}")
    
    try:
        # Use OpenAI responses API with native web search
        response = await openai_client.responses.create(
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
        
        logging.info(f"OpenAI web search completed. Text length: {len(search_text)} chars, Citations: {len(citations)}")
        return search_text, citations
        
    except Exception as e:
        logging.error(f"Error in OpenAI web search: {e}")
        return f"Web search failed: {str(e)}", []

async def call_llm(messages):
    """Call the LLM with the current messages and return the response."""
    logging.info(f"Making async LLM API call with {len(messages)} messages")
    
    completion_params = {
        "extra_headers": {
            "HTTP-Referer": "https://atlas3dss.com",
            "X-Title": "Atlas Multi Bot",
        },
        "model": "moonshotai/kimi-k2",
        "messages": messages,
        "tools": tools
    }
    
    logging.info(f"Using model: {completion_params['model']}")
    logging.info(f"Available tools: {len(tools)}")
    
    resp = await async_client.chat.completions.create(**completion_params)
    
    # Log response details
    response_message = resp.choices[0].message
    logging.info(f"LLM response received. Has content: {bool(response_message.content)}")
    logging.info(f"LLM response has tool calls: {bool(response_message.tool_calls)}")
    
    if response_message.content:
        logging.info(f"Response content length: {len(response_message.content)} chars")
        logging.info(f"Response content preview: {response_message.content[:200]}...")
    
    messages.append(response_message)
    return resp

async def get_tool_response(response, collected_sources=None):
    """Process tool calls and return tool response message."""
    logging.info("=== PROCESSING TOOL CALL ===")
    
    tool_call = response.choices[0].message.tool_calls[0]
    tool_name = tool_call.function.name
    tool_args = json.loads(tool_call.function.arguments)
    
    logging.info(f"Tool name: {tool_name}")
    logging.info(f"Tool arguments: {tool_args}")
    
    if tool_name == "web_search":
        search_query = tool_args['query']
        
        # Route to OpenAI's native web search
        search_result, citations = await openai_web_search(search_query)
        
        # Format the result for OpenRouter LLM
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
        include_sources = tool_args.get('include_sources', True)
        
        logging.info(f"Sending message. Length: {len(message_content)} chars")
        logging.info(f"Include sources: {include_sources}")
        
        # Handle source appending if requested and we have collected sources
        if include_sources and collected_sources:
            logging.info(f"Appending {len(collected_sources)} sources to message")
            message_content += "\n\n**Sources:**\n"
            
            # Limit to first 10 sources to avoid spam
            for source in collected_sources[:10]:
                title = source.get('title', source['url'])
                url = source['url']
                # Format as markdown link to prevent embeds
                message_content += f"• [{title}](<{url}>)\n"
        
        # Return special indicator that this is a final message
        tool_result = f"MESSAGE_SENT:{message_content}"
        
    else:
        logging.warning(f"Unknown tool called: {tool_name}")
        tool_result = "Tool not implemented"
    
    tool_response = {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": tool_name,
        "content": tool_result,
    }
    
    logging.info("=== TOOL CALL PROCESSING COMPLETED ===")
    return tool_response

# Define tools globally - now includes both web search and message sending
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
                    },
                    "include_sources": {
                        "type": "boolean",
                        "description": "Whether to automatically append collected web search sources to the message",
                        "default": True
                    }
                },
                "required": ["message"]
            }
        }
    }
]

# Legacy source extraction functions removed - now using OpenAI's native citations

async def get_response(user_input, history_text=None, system_prompt=None, discord_channel=None):
    """Main response function using OpenRouter with agentic tool calling loop."""
    try:
        logging.info("=== SYBIL RESPONSE GENERATION STARTED ===")
        logging.info(f"User input: {user_input}")
        logging.info(f"Has history: {bool(history_text)}")
        logging.info(f"Custom system prompt: {bool(system_prompt)}")
        
        messages = []
        collected_urls = []
        
        # Add system prompt
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
            logging.info("Using custom system prompt")
        else:
            messages.append({"role": "system", "content": sybil_system_prompt})
            logging.info("Using default sybil system prompt")
        
        # Add history if provided
        if history_text:
            content = (
                f"Here's the chat history for the current channel:\n"
                f"{history_text}\n"
                f"This is the most recent user input: {user_input}"
            )
            logging.info(f"Including history in context. History length: {len(history_text)} chars")
        else:
            content = user_input
            logging.info("No history provided, using direct user input")
            
        messages.append({"role": "user", "content": content})
        logging.info(f"Initial message count: {len(messages)}")
        initial_user_message_index = len(messages) - 1  # Track the initial user message

        # Fully agentic loop - model's "thinking time" to search and reason
        loop_iteration = 0
        has_web_search_results = False
        final_message = None
        MAX_ITERATIONS = 10  # Maximum thinking steps
        consecutive_no_tool_calls = 0
        thinking_steps = []  # Collect all thinking steps for logging
        collected_sources = []  # Collect all sources from web searches
        
        while loop_iteration < MAX_ITERATIONS:
            loop_iteration += 1
            remaining_steps = MAX_ITERATIONS - loop_iteration
            logging.info(f"--- THINKING STEP {loop_iteration}/{MAX_ITERATIONS} ({remaining_steps} steps remaining) ---")
            logging.info(f"Current message count: {len(messages)}")
            
            # Add step counter to the initial user message on first iteration
            if loop_iteration == 1:
                step_info = f" [THINKING STEP {loop_iteration}/{MAX_ITERATIONS} - {remaining_steps} steps remaining]"
                messages[initial_user_message_index]["content"] += step_info
            
            resp = await call_llm(messages)
            logging.info(f"LLM response received. Model: {resp.model}")
            
            # Collect thinking step if no tool calls
            if resp.choices[0].message.tool_calls is None and resp.choices[0].message.content:
                thinking_steps.append({
                    "step": loop_iteration,
                    "remaining": remaining_steps,
                    "content": resp.choices[0].message.content
                })
            
            if resp.choices[0].message.tool_calls is not None:
                consecutive_no_tool_calls = 0  # Reset counter
                tool_calls = resp.choices[0].message.tool_calls
                logging.info(f"Tool calls detected: {len(tool_calls)} tool(s)")
                
                for i, tool_call in enumerate(tool_calls):
                    logging.info(f"Tool call {i+1}: {tool_call.function.name}")
                    logging.info(f"Tool arguments: {tool_call.function.arguments}")
                    
                    # Track if we have web search results
                    if tool_call.function.name == "web_search":
                        has_web_search_results = True
                
                tool_response = await get_tool_response(resp, collected_sources)
                
                # Check if this is a send_message call (final response)
                if tool_response['name'] == 'send_message' and tool_response['content'].startswith('MESSAGE_SENT:'):
                    final_message = tool_response['content'][12:]  # Remove "MESSAGE_SENT:" prefix
                    logging.info("Model chose to send final message - ending agentic loop")
                    break
                
                messages.append(tool_response)
                logging.info(f"Tool response added. Response length: {len(tool_response['content'])} chars")
                logging.info(f"Tool response preview: {tool_response['content'][:200]}...")
                
                # Note: Sources are now collected directly in get_tool_response for web_search
                
                # If we have web search results, add instruction about not over-summarizing
                if has_web_search_results:
                    preservation_instruction = {
                        "role": "user", 
                        "content": "IMPORTANT: When responding to the above web search results, don't just summarize - include the important details and specifics from the search results."
                    }
                    messages.append(preservation_instruction)
                    logging.info("Added anti-summarization instruction for web search results")
                
            else:
                consecutive_no_tool_calls += 1
                logging.info(f"No tool calls detected (attempt {consecutive_no_tool_calls}) - instructing model to use send_message")
                
                # If model refuses to use tools after 2 attempts, force exit with content
                if consecutive_no_tool_calls >= 2:
                    logging.warning("Model repeatedly refusing to use send_message tool - forcing exit with last content")
                    final_message = resp.choices[0].message.content
                    break
                
                # Escalating warnings based on remaining steps and attempts
                if remaining_steps <= 1:  # Final step
                    direct_response_instruction = {
                        "role": "user", 
                        "content": f"FINAL WARNING: This is your last thinking step ({loop_iteration+1}/{MAX_ITERATIONS}). You MUST call send_message now or be forced to respond."
                    }
                elif remaining_steps <= 2:  # Critical steps
                    direct_response_instruction = {
                        "role": "user", 
                        "content": f"CRITICAL: Only {remaining_steps} thinking steps remaining ({loop_iteration+1}/{MAX_ITERATIONS}). You must call send_message soon."
                    }
                elif consecutive_no_tool_calls == 1:
                    direct_response_instruction = {
                        "role": "user", 
                        "content": f"You MUST use the send_message tool to provide your response. {remaining_steps} thinking steps remaining ({loop_iteration+1}/{MAX_ITERATIONS})."
                    }
                else:
                    direct_response_instruction = {
                        "role": "user", 
                        "content": f"URGENT: You are required to use the send_message function call. {remaining_steps} steps left ({loop_iteration+1}/{MAX_ITERATIONS})."
                    }
                messages.append(direct_response_instruction)
                continue
        
        # Safety check for max iterations reached
        if loop_iteration >= MAX_ITERATIONS:
            logging.warning(f"Reached maximum iterations ({MAX_ITERATIONS}) - forcing response")
            if not final_message:
                final_message = resp.choices[0].message.content if resp.choices[0].message.content else "I encountered an issue processing your request. Please try again."
        
        # Use final_message if we got one from send_message tool, otherwise fall back to last content
        if final_message:
            response_text = final_message
            logging.info("Using message from send_message tool call")
        else:
            # Fallback - should rarely happen with new agentic design
            response_text = messages[-1].content
            logging.info("Fallback: using last message content")
            
            # Manually append sources if we collected any and no send_message was used
            if collected_sources:
                logging.info(f"Fallback: Appending {len(collected_sources)} sources to response")
                response_text += "\n\n**Sources:**\n"
                
                # Format collected sources with embed prevention
                for source in collected_sources[:10]:
                    title = source.get('title', source['url'])
                    url = source['url']
                    response_text += f"• [{title}](<{url}>)\n"
        
        # Apply embed prevention to final response
        response_text = prevent_discord_embeds(response_text)
        logging.info("Applied Discord embed prevention to final response")
        
        # Log all thinking steps
        if thinking_steps:
            logging.info("=== SYBIL THINKING PROCESS ===")
            thinking_log = []
            for step in thinking_steps:
                step_text = f"STEP {step['step']}/{MAX_ITERATIONS} ({step['remaining']} remaining): {step['content']}"
                thinking_log.append(step_text)
                logging.info(step_text)
            
            # Print concatenated thinking process to console
            full_thinking = "\n\n".join([f"Step {step['step']}: {step['content']}" for step in thinking_steps])
            print(f"\n=== SYBIL THINKING PROCESS ({len(thinking_steps)} steps) ===")
            print(full_thinking)
            print("=== END THINKING PROCESS ===\n")
        
        logging.info(f"Final response length: {len(response_text)} chars")
        logging.info(f"Final response preview: {response_text[:200]}...")
        logging.info(f"Total thinking steps used: {loop_iteration}/{MAX_ITERATIONS}")
        logging.info("=== SYBIL RESPONSE GENERATION COMPLETED ===")
        
        print(response_text)
        return response_text

    except Exception as e:
        logging.error(f"Error in get_response: {str(e)}")
        return "I apologize, but I encountered an error. Please try again."
