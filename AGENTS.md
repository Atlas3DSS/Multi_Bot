# Repository Guidelines

## Project Structure & Module Organization
- `main.py` is the orchestration layer: it loads environment secrets, wires in agent prompts, and coordinates Discord traffic alongside the optional web process. Treat it as the single entry point when adding cross-agent behavior.
- `server.py` hosts the Flask/Waitress health endpoints and can spawn the async bot process; keep deployment-specific changes here.
- Persona logic lives in `tommy_utils.py`, `bob_utils.py`, `claude_utils.py`, `george_utils.py`, and `sybil_utils.py`, while shared prompt text sits in `prompts.py`. Mirror these patterns for new agents and register the persona in `prompts.py`.
- Access control and lookup data reside in `allowed.py` and `mmf_usernames.csv`. Update them in tandem with operational runbooks to avoid desyncs. All personas now share a single public reply channel (`1099070370671243384`); outside that channel only allowlisted users receive responses (including DMs).
- Announcement outreach state now persists under `campaign_data/`. Each @Bob announcement spawns a dated SQLite file plus a `campaigns.json` registry so we can resume tracking after restarts.
- Asset files (`bob_image_*.png`), logs (`bot.log`), and local tooling (`venv/`) stay out of source control; regenerate or ignore them as needed.

## Bob Announcement Campaign Workflow
- Channel `772954142075387914` is monitored for posts authored by `373957009617453057` that @mention Bob. Bob silently registers the drop, captures the full announcement text, and extracts the model name for downstream messaging.
- Every new post creates a fresh `{YYYY-MM-DD}_{message_id}_DB.sqlite3` inside `campaign_data/` and records metadata in `campaigns.json` to simplify exports and restarts.
- Reactions on the tracked message cause Bob to DM first-time participants; he now feeds the original announcement into his LLM prompt for a conversational thank-you that references the drop details and asks for an email or MyMiniFactory username. Users already logged in the campaign database are skipped automatically.
- DM replies are parsed by a lightweight LLM call that extracts either an email address or an MMF username; once captured, Bob sends a confirmation and stops responding to further DMs from that participant unless they're on the allowed list. Non-contact replies trigger a gentle reminder without duplicating asks.
- Allowlisted Atlas teammates can still react for testing, but they are no longer added to the follow-up queue—this avoids firing the DM contact extractor on internal conversations while leaving participant reminders intact.
- Atlas team members (IDs listed in `allowed_users`) can DM Bob with `!campaign csv` (aliases: `!campaign_csv`, `!campaign export`, `!mmf csv`) to receive the latest campaign export as a CSV attachment.
- To generate CSVs manually, run `sqlite3 campaign_data/<file>.sqlite3 "SELECT * FROM participants;"` or similar tooling—the schema captures Discord handles, DM status, emoji used, and any collected email/MMF usernames plus timestamps.

## Stack Overview
- Runtime: Python 3 async Discord clients (`discord.py`), OpenAI/Anthropic/Gemini SDKs, Flask/Waitress health server, dotenv-based configuration loading.
- Entry points: `main.py` orchestrates all personas with the `MultiBot` client; `server.py` exposes health checks or starts the bot process for deployments.
- Persona modules: `bob_utils.py`, `tommy_utils.py`, `claude_utils.py`, `george_utils.py`, `sybil_utils.py` each define system prompts, tool wiring, and a `get_response` bridge consumed by `MultiBot`.
- Data & state: `allowed.py` centralizes allowlists; campaign history lives in `campaign_data/` SQLite files plus `campaigns.json`; transient assets (images/logs) stay untracked.
- Channel policy: bots reply publicly only in `<#1099070370671243384>`; other channels and DMs are restricted to IDs in `allowed_users`.
- Observability: structured logging per module; campaign DM activity persisted via SQLite with on-demand CSV export commands.
- Testing: `python test.py` validates Discord tokens; additional integration scripts can be staged alongside future `tests/`.

## Build, Test, and Development Commands
- `python -m venv venv && source venv/bin/activate` – create and activate the virtual environment used by the repo.
- `pip install -r requirements.txt` – install Discord, OpenAI, Anthropic, and auxiliary dependencies.
- `python main.py` – launch all Discord agents with networking enabled (requires the full `.env`).
- `python server.py` – serve the Flask health routes via Waitress; use for uptime checks without starting the bots.
- `python test.py` – run the async token handshake smoke test to validate Discord credentials before deploying.

## Coding Style & Naming Conventions
- Follow PEP 8: four-space indentation, snake_case functions, CamelCase classes, and uppercase environment constant names.
- Prefer structured `logging` calls over prints; reuse the global logger declared in `main.py`.
- Keep module names descriptive (`<persona>_utils.py`) and co-locate prompts plus helper functions for each agent.
- Document non-obvious flows with concise docstrings; existing modules use triple-quoted summaries above coroutines.

## Testing Guidelines
- Use `python test.py` as the baseline connectivity check; extend it with additional async scenarios when adjusting login flows.
- For functional changes, add lightweight integration scripts (e.g., `test_<feature>.py`) and run them with `python <script>`; keep network calls gated behind environment guards so CI can mock them later.
- When introducing automated tests, stage them under a future `tests/` package and document any needed fixtures alongside `.env.example` updates.

## Commit & Pull Request Guidelines
- Keep commit subjects short and imperative (`fix: handle token refresh`, `Add server health route`). Conventional prefixes are acceptable but optional—match the existing mix of `chore:` and plain imperatives.
- In the commit body or PR description, list environment variables touched, new commands, and manual verification steps (token smoke test results, Discord screenshots).
- Every PR should link the tracking issue, note any required bot redeploys, and include rollback considerations when secrets or allowlists change.

## Security & Configuration Tips
- Store API keys in `.env`; never log raw tokens. Scrub artifacts like `bot.log` before sharing.
- Rotate Discord and model provider tokens regularly and update the corresponding `.env` entries plus `allowed.py` if user/channel scopes change.
- When debugging locally, restrict `allowed_users` and `allowed_channels` to test IDs to prevent accidental production traffic.
