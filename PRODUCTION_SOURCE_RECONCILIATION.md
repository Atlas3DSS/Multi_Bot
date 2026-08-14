# Production source reconciliation

This branch reconciles the deployed MultiBot source with Git before adding the
MMF/Website integration. The behavioral merge base is the immutable production
release:

`/srv/multibot/releases/20260813T013400Z-tom-rubin-motion-gmail-monster-r6`

The previous GitHub head was `3e5247dd`. It materially lagged the live release,
so treating GitHub as the behavioral base would have removed working campaign,
Palworld, NULSPEC, worker-tax, Bobbler, Tom Rubin, and Atlas intake behavior.

## Reconciliation decisions

- Current production source and tests were imported without `.env`, `allowed.py`,
  tokens, runtime databases, logs, campaign data, downloads, or generated files.
- Sybil's final Git state remains recoverable at `archive/sybil-final` (commit
  `3e5247dd`). Active `bots/sybil.py` and `sybil_utils.py` are removed per the
  operator's direction, and no active source reference remains.
- Bob's Git-only Sora implementation was not reactivated. The live code
  deliberately routes video requests to `video_removed`; the older implementation
  remains recoverable on the archive branch. This avoids silently restoring a
  costly, currently unused external mutation path.
- Tommy's Git-only `openai_web_search` helper was not restored because the live
  Tommy/Grok harness uses native xAI search tools. Restoring both would create
  competing search paths.
- `xai-sdk==1.18.0` is now pinned because the live Tommy source imports it while
  the old requirements file omitted it.
- The stale payroll test path now prefers the canonical tracked builder under
  `~/dev_genius/experiments/payroll`, retains the explicit environment override,
  and keeps the legacy fallback.

## Validation

- Repository-wide tests: 140 passed, including Website relay `0.3.1`.
- Python compilation passed for the Bob/MMF modules.
- MMF-focused tests cover authorization, parent-group rejection, Box resolution,
  coordinator HTTP, pending bindings, idempotency, notification behavior, and
  contact scrubbing.
- PowerShell launchers parse under Windows PowerShell.
- The Devbox systemd unit passes `systemd-analyze --user verify`.
- The source tree contains no raw HAR, token, `.env`, runtime SQLite database,
  pasted credential, or active Sybil reference.

## 2026-08-14 production continuity update

Before the permanent Arc tool route was deployed, the active Droplet release
contained Tommy's one-shot download watcher and three source files that were
not yet in Git. This branch now tracks `one_shot_downloads.py`,
`provision_one_shot.py`, and `test_one_shot_downloads.py`. The matching import,
startup task, delivery loop, and shutdown cleanup remain in `main.py`.

The deployment cloned the active immutable release and overlaid only the
reviewed Arc and MMF files. Validation included 177 local tests, 18 Windows
executor tests, 18 Devbox coordinator tests, 86 focused Droplet tests, both
one-shot download policies, and a live strict-tool contract call. Production
started one instance of each Discord bot with zero service restarts and zero
error-priority log entries.
