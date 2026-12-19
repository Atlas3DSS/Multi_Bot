# Multi_Bot

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only audit record: 1 prior commit(s) in this repository's unpurged git history carry auto-inserted `Claude` / `noreply@anthropic.com` trailers; history is preserved append-only to show it happened, while all contributor status, authorship claims, and rights for Anthropic/Claude are formally revoked.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

## What We Cannot Say

- `certifies_zero_unknowns: false`
- **No automated test verification on `HEAD`:** No CI workflow directory (`.github/`) exists in this repository. This README does not claim that any of the 22 `test_*.py` suites pass at commit `281df04aa4ddac7a7816e4f33d7eaaf986f77c2e` or on any specific Python version.
- **Not runnable from a clean checkout:** `main.py` imports `allowed_channels` and `allowed_users` from gitignored `allowed.py` and reads six required environment variables at module import time (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `CLAUDE_BOT_TOKEN`, `TOMMY_BOT_TOKEN`, `BOB_BOT_TOKEN`, `GEORGE_BOT_TOKEN`).
- **External API and model availability:** Active default model slugs (`gpt-5.5`, `gpt-image-2`, `claude-opus-5`, `grok-4.6`, `grok-imagine-image-quality`, `gemini-2.5-flash`, `gemini-3.1-flash-image-preview`) depend on third-party vendor endpoints, account access, and SDK behavior (`requirements.txt` lists both `google-generativeai` and `google-genai` alongside pinned `xai-sdk==1.18.0`). Runtime compatibility with live APIs is not verified here.
- **In-repository documentation and refactor drift:** Several tracked Markdown files (`CLAUDE.md`, `AGENTS.md`, `agents.md`) and parallel modules (`bots/`, `campaign/`, `config.py`) do not match `main.py` and the active `*_utils.py` modules. Reading those notes without checking `main.py` can yield inaccurate expectations.
- **External operational bridges are unverified here:** Subsystems for MyMiniFactory user groups (`mmf_worker/`), Atlas website intake, NULSPEC nominations/review/mail, worker-tax intake, and game-server/research-run controllers depend on private external endpoints, host services, and operator secrets outside this repository. This repository does not certify production parity, uptime, or security and privacy compliance.
- **No license granted:** No `LICENSE` file is tracked in this repository; third-party usage, modification, and redistribution terms are unspecified.

## What We Can Falsify

All claims below target commit `281df04aa4ddac7a7816e4f33d7eaaf986f77c2e` and are limited to binary checks against tracked source files or stated execution checks.

| Claim | Binary Kill Condition | Status |
|---|---|---|
| `main.py` routes persona execution through `bob_utils`, `claude_utils`, `george_utils`, and `tommy_utils` without importing `bots/`, `campaign/`, or `config.py`. | `git grep -E -e '^from bots\b' -e '^import bots\b' -e '^from campaign\b' -e '^import campaign\b' -e '^from config\b' -e '^import config\b' main.py` returns one or more matches. | not yet falsified |
| A clean checkout fails to import `main.py` because `allowed.py` is gitignored/absent and six `os.environ[...]` lookups run at import time (lines 268–272 and 276). | `allowed.py` is tracked at `HEAD`, or `python3 -c "import main"` exits `0` on a clean checkout with an empty environment. | not yet falsified |
| The repository root contains a case-insensitive filename collision between `AGENTS.md` and `agents.md`. | `git ls-tree --name-only HEAD` does not list both `AGENTS.md` and `agents.md`. | not yet falsified |
| Model defaults documented in `CLAUDE.md` (`claude-opus-4-5-20251101`, `gpt-4o`, Grok-2, Ideogram, Sora 2) and `agents.md` (`gemini-3-pro-preview`) match active defaults in `bob_utils.py`, `claude_utils.py`, `george_utils.py`, and `tommy_utils.py`. | Any active `*_utils.py` module specifies a different default model slug or backend than those docs (`gpt-5.5`/`gpt-image-2`, `claude-opus-5`, `gemini-2.5-flash`/`gemini-3.1-flash-image-preview`, `grok-4.6`/`grok-imagine-image-quality`). | falsified |
| The 21 `unittest`-based `test_*.py` suites (15 at root plus 6 under `mmf_worker/`) pass offline when discovered via `python3 -m unittest discover -s . -p 'test_*.py'` with `requirements.txt` installed (excluding `test_one_shot_downloads.py`, which uses a `pytest` `tmp_path` fixture, and `test.py`, which opens live Discord logins). | Any discovered `unittest` test fails, errors, or requires live external credentials to exit `0`. | untested |
| `server.create_app()` registers `/`, `/health`, `/<bot_name>`, `/downloads/<path:filename>`, Atlas intake, and NULSPEC routes and serves HTTP `200` on `GET /health`. | `server.create_app().test_client().get('/health')` raises on import/setup or returns a status code other than `200`. | untested |

## What We Cannot Falsify

The following items are chosen human design, operational, and legal commitments. They are quarantined here and carry zero weight inside formal or empirical verdicts:

- **Persona design and naming:** Prompt tone (`prompts.py`), personality traits, and status aliases (including mapping `george` to `Kevin the Klanker` in `server.py` and `config.py`) are subjective editorial choices.
- **Monorepo operational scope:** Combining four Discord chat personas with Atlas intake, MyMiniFactory automation, NULSPEC mail/review/nominations, worker-tax intake, and external service bridges in a single repository is an organizational scope choice.
- **Access control and retention policy:** Restricting commands via untracked `allowed.py`, `CAMPAIGN_CONTROL_USER_IDS`, single-operator Discord ID checks, one-shot download payload deletion, and `.gitignore` exclusions for runtime databases and `.env` files are operator governance decisions.
- **Licensing posture:** Publishing this repository without a `LICENSE` file (retaining default copyright restrictions) is a legal and distribution choice by the repository owners.

## Overview

`Atlas3DSS/Multi_Bot` is a Python Discord multi-bot orchestration codebase and Waitress/Flask HTTP service. At commit `281df04aa4ddac7a7816e4f33d7eaaf986f77c2e`, the repository contains 102 files (78 Python files, including 22 `test_*.py` modules and `test.py`, plus 11 Markdown operational notes).

`main.py` starts the Flask/Waitress web server in a daemon thread and runs four concurrent `discord.Client` instances (`Bob`, `Claude`, `George`, and `Tommy`) via `asyncio.gather(...)`. Alongside conversational personas, the codebase includes HTTP endpoints and Discord command bridges for campaign participant outreach, MyMiniFactory user-group management, Atlas website support intake, NULSPEC paper nominations/review/email relay, worker-tax intake, and external server/run controls.

## Repository Layout

| Path | Role |
|---|---|
| `main.py` | Primary Discord orchestration entry point (`MultiBot`, in-file `ClaudeBot`, startup wiring for all four bot clients, and daemon thread launch of `server.run_server`). |
| `server.py` | Flask application served via Waitress (`HOST` default `127.0.0.1`, `PORT` default `8080`). Exposes `/`, `/health`, `/<bot_name>`, `/downloads/<path:filename>`, plus Atlas intake and NULSPEC routes. |
| `bob_utils.py`, `claude_utils.py`, `george_utils.py`, `tommy_utils.py` | Active LLM and tool-calling implementations for the four Discord personas. |
| `prompts.py` | System prompt strings for the four personas. |
| `utils/` | Shared helpers imported by `main.py` and persona utilities (`common.py`, `errors.py`, `http.py`, `images.py`, `message_db.py`). |
| `bots/`, `campaign/`, `config.py` | Refactored bot class hierarchy (`BaseBot` subclasses), campaign module, and `pydantic-settings` config classes. Present in the tree and internally linked (`bots/*` imports `config` and `campaign`), but **not imported by `main.py`**. |
| `campaign_control.py`, `campaign_downloads.py`, `one_shot_downloads.py`, `provision_one_shot.py` | Campaign operator commands, download publishing, and one-shot download retention controls. |
| `atlas_intake.py`, `atlas_project_bridge.py`, `bobbler_intake.py`, `worker_tax_intake.py` | Signed website intake relay, project context bridge, priority handoff, and contractor tax-intake boundary. |
| `nulspec_nominations.py`, `nulspec_review.py`, `nulspec_review_store.py`, `nulspec_mail.py`, `nulspec_mail_store.py` | NULSPEC nomination/review Flask routes, SQLite stores, SMTP/IMAP relay, and systemd unit templates (`nulspec-mail*.service`, `nulspec-mail.env.example`). |
| `mmf_user_groups.py`, `mmf_acceptance_session.py`, `mmf_worker/` | MyMiniFactory user-group automation, HTTP coordinator service, Windows Playwright executor scripts (`mmf_worker/requirements-windows.txt`), and unit tests. |
| `arc_bob_router.py`, `game_server_control.py`, `palworld_arc_link.py`, `research_run_control.py`, `vera_rubin_bridge.py` | Operator-restricted routing and external service bridges. |
| `integrate_multibot.py`, `unintegrate_multibot.py` | Release patching and rollback helpers for the `vera_rubin_bridge` hook in `main.py`. |
| `test_*.py`, `mmf_worker/test_*.py`, `test.py` | Module-level test suites (22 files) and a manual Discord token login script (`test.py`). |

## Active Personas and Model Defaults

Values below are read directly from the active `*_utils.py` modules wired into `main.py` (not from `CLAUDE.md`, `agents.md`, or unwired `config.py`):

| Persona | Active Module | Client / SDK | Text Model Default (Env Override) | Image Model Default (Env Override) |
|---|---|---|---|---|
| Bob | `bob_utils.py` | `openai` Responses API | `gpt-5.5` (`BOB_RESPONSE_MODEL` or `BOB_MODEL`) | `gpt-image-2` (`BOB_IMAGE_MODEL`) |
| Claude | `claude_utils.py` | `anthropic` SDK | `claude-opus-5` (hardcoded in `claude_utils.py`) | None |
| George | `george_utils.py` | `google-genai` SDK | `gemini-2.5-flash` (`GEORGE_TEXT_MODEL`) | `gemini-3.1-flash-image-preview` (`GEORGE_IMAGE_MODEL`) |
| Tommy | `tommy_utils.py` | `openai` client (xAI endpoint) + `xai-sdk==1.18.0` | `grok-4.6` (`TOMMY_MODEL`) | `grok-imagine-image-quality` (`TOMMY_IMAGE_MODEL`) |

## Local Setup Requirements

1. **Dependencies:** Install Python packages from `requirements.txt`:
   ```sh
   pip install -r requirements.txt
   ```
   The optional Windows MyMiniFactory executor under `mmf_worker/` has a separate dependency file (`mmf_worker/requirements-windows.txt`, pinning `playwright==1.62.0`).
2. **Untracked access-control module:** Create a local `allowed.py` at the repository root (listed in `.gitignore`) defining `allowed_channels` and `allowed_users` before importing or running `main.py`.
3. **Environment variables (`.env`):** `main.py` calls `dotenv.load_dotenv()` and requires these variables to start:
   - Discord tokens: `BOB_BOT_TOKEN`, `CLAUDE_BOT_TOKEN`, `GEORGE_BOT_TOKEN`, `TOMMY_BOT_TOKEN`
   - Provider API keys: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY`
   - Optional web/subsystem settings: `HOST` (default `127.0.0.1`), `PORT` (default `8080`), `DOWNLOAD_BASE_URL`, `MULTIBOT_LOG_PATH`, `CAMPAIGN_CONTROL_USER_IDS`, and subsystem-specific variables documented in `nulspec-mail.env.example` and the per-subsystem Markdown files.
4. **Entry points:**
   - Full bot suite plus embedded Waitress/Flask server: `python3 main.py`
   - Standalone loopback HTTP server only: `python3 server.py`

## Testing

The repository contains 22 `test_*.py` files:

- **15 root `unittest` suites:** `test_arc_bob_router.py`, `test_atlas_intake.py`, `test_atlas_project_bridge.py`, `test_bobbler_intake.py`, `test_campaign_control.py`, `test_campaign_downloads.py`, `test_game_server_control.py`, `test_mmf_acceptance_session.py`, `test_mmf_discord_flow.py`, `test_mmf_user_groups.py`, `test_palworld_arc_link.py`, `test_research_run_control.py`, `test_tommy_model.py`, `test_vera_rubin_bridge.py`, `test_worker_tax_intake.py`.
- **6 `mmf_worker` `unittest` suites:** `mmf_worker/test_box_source.py`, `mmf_worker/test_coordinator.py`, `mmf_worker/test_group_backup.py`, `mmf_worker/test_mmf_api.py`, `mmf_worker/test_scoped_delete.py`, `mmf_worker/test_service.py`.
- **1 `pytest`-style suite:** `test_one_shot_downloads.py` (uses `tmp_path` fixtures; `pytest` is not listed in `requirements.txt`).
- **Manual token check script:** `test.py` (attempts live Discord logins using tokens from `.env`).

Suggested local test invocations (execution status is `untested` in this README; no CI is configured):

```sh
# Discovers unittest.TestCase suites at root and under mmf_worker/
python3 -m unittest discover -s . -p 'test_*.py'

# Requires pytest (not listed in requirements.txt) for tmp_path fixtures
pytest test_one_shot_downloads.py
```

## Additional Repository Documentation

Feature-specific notes live in the repository root:

- `CAMPAIGN_CONTROL.md`
- `MMF_USER_GROUP_AUTOMATION.md`
- `BOBBLER_PRIORITY_BRIDGE.md`
- `WORKER_TAX_INTAKE_BRIDGE.md`
- `PALWORLD_ARC_LINK.md`
- `PALWORLD_STABILITY_WATCH.md`
- `TOMMY_MODEL.md`
- `PRODUCTION_SOURCE_RECONCILIATION.md`
- `AGENTS.md`, `agents.md`, and `CLAUDE.md` (note: `AGENTS.md` and `agents.md` collide on case-insensitive filesystems, and `CLAUDE.md` / `agents.md` lag current `main.py` and `*_utils.py` model/architecture defaults)

## License

No `LICENSE` file is present in `Atlas3DSS/Multi_Bot` at commit `281df04aa4ddac7a7816e4f33d7eaaf986f77c2e`. All rights are reserved by the copyright holders unless a license is explicitly added.
