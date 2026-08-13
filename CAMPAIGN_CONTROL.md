# Bob campaign control and immediate downloads

## Operators and command context

Only Discord users listed in `CAMPAIGN_CONTROL_USER_IDS` can change campaign
state or publish files. Production config contains orwel (`450847938156167168`)
and Arc (`373957009617453057`). Commands work directly in a Bob DM. In a guild
channel, mention Bob with the command.

Bob recognizes these commands before the worker-tax DM quarantine only for
those immutable operator IDs and only for the exact campaign command grammar.
Every other worker DM remains behind the existing privacy boundary.

## Lifecycle commands

- Reply to an announcement with `!campaign start`, or give the announcement's
  Discord message link/ID. Tagging Bob in Arc's original announcement continues
  to start it automatically.
- `!campaign status` lists active campaigns and their direct-link counts.
- `!campaign end` (alias `!campaign stop`) ends the newest active campaign.
  Reply to a tracked announcement or provide its link/ID to target it.
- `!campaign end all` ends every active campaign.
- `!campaign csv` exports the newest campaign, preserving the established
  export behavior.

Ending a campaign prevents new reaction-triggered DMs. It does not revoke links
already delivered, and recipients Bob already contacted can still return their
email or MMF username. MyMiniFactory group additions remain manual.

## Direct files

`!campaign link "Box item URL or exact folder/file name"` copies the source into
the shuttle and returns a direct URL. `file` and `publish` are aliases. A folder
is copied as one ZIP; a file stays a file. The original source is never moved,
renamed, or served. If a campaign is active, Bob also attaches the new URL to
the newest active campaign. `!campaign files` lists attached URLs, and new
reaction DMs include every attached link immediately.

For a Box URL, open the item in Box and copy the browser URL ending in
`/file/<number>` or `/folder/<number>`. Box share links ending in `/s/...` do not
carry the local item ID and are rejected with instructions. Exact names work
when there is one unique Box/Incoming match; ambiguity fails closed and Arc can
paste the item URL instead.

Human drops go beneath:

```text
Z:\Atlas Real Time Link Shuttle\Incoming
```

Bob's immutable publication copies go beneath `Published`; only those copies
can be downloaded. A dedicated outbound SSH tunnel binds the origin only to
droplet loopback; Caddy exposes `GET` and `HEAD` under
`https://discorddownloads.atlas3dss.com/campaign-files/`. URLs contain random
256-bit capability tokens, directory browsing is unavailable, local paths are
never returned, and byte ranges permit resumable downloads.

The origin admin API requires a separate secret and is not routed publicly.
If the dev box, origin, or tunnel is unavailable, Bob fails closed without
adding a broken link and mentions Arc on the issue response.
