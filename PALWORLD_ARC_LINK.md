# Arc-only Palworld link

Arc (`373957009617453057`) is the sole authority for this route. The immutable
ID check is performed before Bobbler, worker-tax intake, campaign handling,
message persistence, attachments, and Bob's ordinary model path.

In Bob's DM, `!palworld` toggles the isolated conversational mode,
`!transfer` creates a multiplayer-to-local package, `!sync` accepts exactly one
exporter-created ZIP, `!packages` flushes queued deliveries, `!steam_update`
backs up and updates/validates the dedicated server through the constrained
game-server bridge, and `!palworld help` repeats the private FAQ. Server-channel
invocations are redirected to DM. Other Discord IDs are denied, including
ordinary bot admins.

The conversational route can use OpenAI web search but has no host or package
tools. The deterministic Steam update uses only the literal `steam_update`
forced command, uses the existing maintenance locks and backup-first updater,
and never exposes a shell. It may run while an unrelated long-lived GPU service
is active because it returns Palworld to its prior run state and never signals
or reconfigures that workload. Save mutation and package publication use a fixed authenticated API at
`127.0.0.1:18093`, forwarded from the game host. The game host can reach the
Windows package origin only through a loopback SSH forward. Both credentials
are separate, private files.

Each transfer marker is authenticated with a game-host-only HMAC before any
sync conversion is attempted. The game bridge transposes only Arc's typed Palworld UUID and the local-host
UUID at explicit parsed paths. Each changed GVAS is no-op checked, serialized,
decompressed, audited, inversely transposed, and required to reproduce the
source GVAS bytes. Sync validates the signed-by-provenance transfer marker and
ZIP manifest before stopping Palworld. Installation uses a cold archive, an
atomic directory swap, startup verification, and an automatic exact-directory
rollback.

To queue a future ZIP for Arc from the game/dev host:

```text
palworld-arc-deliver /absolute/path/package.zip --note "Short Palworld note"
```

Bob polls the private queue, DMs Arc, and acknowledges only after Discord
accepts the message. URLs are capability links with private/no-store headers;
they must still be treated as secrets.
