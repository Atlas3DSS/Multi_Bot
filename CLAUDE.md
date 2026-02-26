# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Multi_Bot is a Discord bot orchestration system that manages five AI-powered personas (Tommy, Bob, Claude, George, and Sybil) within a single unified Discord client. Each persona uses a different LLM backend and has distinct personality traits and capabilities.

## Core Architecture

### Entry Points & Orchestration
- **`main.py`** - Primary orchestration layer and single entry point
  - Implements `MultiBot(discord.Client)` class that handles all five bot personalities
  - Routes messages to appropriate persona based on bot mention
  - Manages Discord event handlers (`on_message`, `on_reaction_add`, etc.)
  - Coordinates conversation history, file handling, and download management
  - Loads environment variables and initializes all API clients

- **`server.py`** - Flask/Waitress web server for health checks and deployment
  - Exposes routes: `/`, `/health`, `/<bot_name>`, `/downloads/<filename>`
  - Can spawn the bot process via `start_bot_process()` for deployment
  - Serves temporary files from `downloads/` directory with TTL-based cleanup

### Configuration (`config.py`)
Centralized configuration using pydantic-settings:
- **`Settings`** - Main settings class combining all configuration
- **`APISettings`** - API keys for external services (Anthropic, OpenAI, Gemini, etc.)
- **`DiscordSettings`** - Bot tokens and channel IDs
- **`ServerSettings`** - Web server configuration
- **`ModelSettings`** - LLM model names and parameters

Usage:
```python
from config import get_settings, settings
s = settings()  # Get cached settings instance
print(s.models.claude_model)  # 'claude-opus-4-5-20251101'
```

### Bot Framework (`bots/`)
Proper bot framework with inheritance pattern:

- **`bots/base.py`** - `BaseBot` abstract base class
  - Common functionality: message routing, access control, response chunking
  - Abstract `get_response()` method for LLM calls
  - Error handling with `format_api_error()`

- **`bots/bob.py`** - `BobBot` with campaign tracking
- **`bots/claude.py`** - `ClaudeBot` with file processing
- **`bots/tommy.py`** - `TommyBot` with XAI image generation
- **`bots/george.py`** - `GeorgeBot` with Gemini and download commands
- **`bots/sybil.py`** - `SybilBot` with thinking workflow

### Campaign Module (`campaign/`)
Extracted campaign logic for Bob's announcement tracking:

- **`campaign/manager.py`** - `CampaignManager` class
  - Campaign registration and persistence
  - Reaction handling and DM sending
  - Contact information collection

- **`campaign/database.py`** - `CampaignDatabase` class
  - SQLite operations for participant tracking
  - CSV export functionality

- **`campaign/extraction.py`** - `ContactExtractor` class
  - Email and MMF username extraction
  - LLM-powered extraction with regex fallback

### Bot Personas & Utilities
Each bot has a dedicated utils module that implements its specific behavior:

- **`tommy_utils.py`** - Tommy persona (OpenAI/XAI)
  - Friendly yet sarcastic personality, uses `gpt-4o` via OpenAI
  - Has image generation via XAI's Grok-2 model
  - Implements tool-calling pattern with `web_search`, `send_message`, and `generate_image`

- **`bob_utils.py`** - Bob persona (OpenAI responses API)
  - Direct and irreverent, uses OpenAI responses API
  - Image generation via Ideogram API
  - Video generation via OpenAI Sora 2 API
  - Web search via native OpenAI web_search_preview tool
  - Handles complex multimodal interactions (text, images, video)

- **`claude_utils.py`** - Claude persona (Anthropic)
  - File processing expert with multimodal capabilities
  - Supports PDFs, DOCX, CSV, JSON, images, and code files
  - Implements `ClaudeEnhanced` class with specialized file handlers
  - Uses `claude-opus-4-5-20251101` model with vision support

- **`george_utils.py`** - George persona (Google Gemini)
  - Uses Google's Gemini 3 Pro and image generation models
  - Handles multimodal content (text + images)
  - Implements custom `GeorgeServerBusyError` for rate limiting
  - Supports resolution flags for image generation (`--res 1k/2k/4k`)

- **`sybil_utils.py`** - Sybil persona (OpenRouter + OpenAI)
  - Uses OpenRouter for text generation with "thinking time" workflow
  - Native web search via OpenAI API
  - Image generation via Ideogram API
  - Implements step-limited thinking process (up to 10 steps)

### Shared Utilities (`utils/`)
- **`utils/common.py`** - Common utility functions
  - `split_message()` - Split messages for Discord's 2000 char limit
  - `prevent_discord_embeds()` - Wrap URLs to suppress Discord previews
  - `format_history()` - Format channel history for LLM context
  - `build_user_map()` - Map usernames to Discord user IDs
  - `is_supported_image()` - Check image file extensions
  - `extract_email()` - Extract email addresses from text

- **`utils/http.py`** - Async HTTP utilities with proper session management
  - `SharedHTTPClient` - Singleton aiohttp session manager (reuses connections)
  - `fetch_messages()` - Fetch Discord channel history via API
  - `download_file()` - Download files asynchronously
  - `download_file_chunked()` - Download large files in chunks

- **`utils/errors.py`** - Error handling and recovery
  - `CircuitBreaker` - Circuit breaker pattern for API calls
  - `retry_with_backoff()` - Retry with exponential backoff
  - `with_circuit_breaker` / `with_retry` - Decorators
  - `GracefulDegradation` - Context manager for fallback values
  - `format_api_error()` - User-friendly error messages

### Configuration & Data
- **`prompts.py`** - All system prompts for the five personas
  - Defines personality, tone, formatting rules, and company context
  - Contains team info and Atlas 3D product details

- **`allowed.py`** - Access control lists
  - `allowed_users` - Dictionary mapping Discord user IDs to names
  - `allowed_channels` - List of public channels where bots respond to everyone
  - Outside allowed channels, only allowlisted users get responses

- **`campaign_data/`** - Bob announcement campaign state
  - SQLite databases for tracking announcement reactions and DMs
  - `campaigns.json` registry for resuming after restarts
  - CSV export functionality for team members

- **`downloads/`** - Temporary file storage
  - 30-minute TTL for generated files (images, videos, exports)
  - Served via `/downloads/<filename>` route in server.py
  - Auto-cleanup prevents disk bloat

## Development Commands

### Environment Setup
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Running the Bots
```bash
# Run all Discord bots (requires full .env configuration)
python main.py

# Run just the web server for health checks
python server.py

# Test Discord token connectivity
python test.py
```

### Required Environment Variables
Create a `.env` file with:
```
ANTHROPIC_API_KEY=
CLAUDE_BOT_TOKEN=
TOMMY_BOT_TOKEN=
BOB_BOT_TOKEN=
GEORGE_BOT_TOKEN=
SYBIL_BOT_TOKEN=
OPENAI_API_KEY=
XAI_API_KEY=
GEMINI_API_KEY=
IDEAOGRAM_API_KEY=
OPENROUTER_API_KEY=
PORT=80  # Optional, defaults to 80
```

## Key Implementation Patterns

### Message Routing
The `MultiBot` class in `main.py` routes messages based on bot mentions:
- Detects which bot is mentioned in the message
- Fetches conversation history with `fetch_messages()`
- Calls the appropriate `get_response()` function from `<bot>_utils.py`
- Handles file attachments, images, and multimodal content
- Splits long responses to fit Discord's 2000 char limit

### Conversation History
- Uses `fetch_messages()` to retrieve channel/thread history
- Formats as list of dicts with `message_id`, `content`, `username`, `timestamp`, `attachments`
- Each persona receives formatted history for context-aware responses
- History limits vary by persona (typically 50-200 messages)

### File Handling
- Downloads Discord attachments to temp files
- Claude persona has comprehensive file processing via `ClaudeEnhanced` class
- Supports document extraction (PDF, DOCX), data analysis (CSV, JSON), and code review
- Images processed as base64 for API calls

### Bob Announcement Campaigns
Bob monitors channel `772954142075387914` for posts by user `373957009617453057`:
1. Detects new announcement with @Bob mention
2. Creates SQLite DB in `campaign_data/` with message metadata
3. Tracks reactions and sends personalized DMs to new participants
4. Extracts email/MMF username from DM replies using LLM parsing
5. Team members can request CSV export with `!campaign csv` command

### Error Recovery
The `utils/errors.py` module provides robust error handling:

```python
from utils.errors import with_circuit_breaker, with_retry, format_api_error

# Circuit breaker for failing APIs
@with_circuit_breaker("openai", failure_threshold=5, recovery_timeout=60)
async def call_openai():
    ...

# Retry with exponential backoff
@with_retry(max_attempts=3, initial_delay=1.0)
async def call_api():
    ...

# User-friendly error messages
except Exception as e:
    msg = format_api_error(e, "OpenAI")  # "OpenAI is rate limited. Please wait..."
```

### Tool Calling Patterns
- Tommy & Sybil: Use function calling with explicit `send_message` final step
- Bob: Uses OpenAI responses API with native tool integration
- George: Direct API calls without intermediate tool layer
- Claude: Uses Anthropic Messages API with multimodal blocks

## Testing & Debugging

### Access Control Testing
To test locally without affecting production:
1. Update `allowed_users` in `allowed.py` with test Discord IDs
2. Update `allowed_channels` with test channel IDs
3. Run `python main.py` in test environment

### Logging
- All modules use Python's `logging` library
- Main log file: `bot.log` (not tracked in git)
- Set log level in `main.py`: `logging.basicConfig(level=logging.INFO)`

### Common Issues
- **Bot not responding**: Check if user/channel is in allowlists
- **API errors**: Verify all required API keys are in `.env`
- **File download failures**: Check `downloads/` directory exists and has write permissions
- **George rate limits**: Gemini image API can get overloaded, implements `GeorgeServerBusyError`

## Adding New Personas

To add a new bot persona:
1. Create `<name>_utils.py` with `get_response(user_input, history)` function
2. Add system prompt to `prompts.py`
3. Add bot token to `.env` as `<NAME>_BOT_TOKEN`
4. Create `bots/<name>.py` extending `BaseBot`
5. Register in `main.py`:
   - Import the utils module
   - Add bot client initialization in `main()`
   - Add routing logic in `MultiBot.on_message()`
6. Update `server.py` VALID_BOTS list
7. Add model config to `config.py` if needed
8. Document in AGENTS.md

## Channel & User Configuration

**Public reply channel**: `1099070370671243384`
- All users can interact with bots here

**Bob announcement channel**: `772954142075387914`
- Monitored for posts by `373957009617453057` (Arc)

Outside these channels, only users in `allowed_users` receive responses.
