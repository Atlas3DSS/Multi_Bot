# Bobbler priority bridge

`!bobbler` is the narrow Atlas-staff handoff from Discord to the authoritative
Devbox worker portal. The Droplet performs transport only.

## Worker syntax

- `!bobbler done <file or folder>`
- `!bobbler need help <file or folder> — <problem>`
- `!bobbler help`

Bob accepts the command in DM or a server message. The sender must be in the
immutable Atlas allowlist and active in the portal worker catalog. Attachment
content and URLs are never fetched or forwarded; attachment filenames are
bounded metadata only. Work files remain in Box.

## Configuration

- `BOBBLER_API_URL=http://127.0.0.1:18092/api/internal/bobbler/events`
- `BOBBLER_API_TOKEN_FILE=/etc/multibot/bobbler-api.token`
- `BOBBLER_REQUIRED=1`

The token is distinct from the portal management token and must be mode 0600.
Port 18092 is Droplet loopback only and reaches Devbox through a dedicated,
outbound-originated SSH reverse tunnel whose key can listen on only that one
loopback port.
Bob retries one transient failure. The Discord message ID is the Devbox
idempotency key, so a retry cannot create a second event. Bob says “safely
queued” only after the Devbox acknowledges durable acceptance.

Operators inspect the priority inbox on Devbox with:

```text
atlas-worker-server list-bobbler --status pending --limit 50
```
