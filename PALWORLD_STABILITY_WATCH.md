# Palworld stability watcher

Bob polls a constrained status document once per minute through the existing
loopback-only game-host tunnel. The game host independently samples Palworld's
local REST metrics every 30 seconds and waits for sustained failure before
creating an event:

- six failed API or critical performance samples (about three minutes);
- ten degraded performance samples (about five minutes); or
- six samples where the reported server uptime does not advance.

The watcher does not reboot on one bad sample. When it creates a pending event,
there is no deadline yet and no restart can occur. Bob must first successfully
DM Arc; Bob then arms an exact 120-second veto window. Arc can DM Bob exactly
`!DENY` (case-insensitive) to cancel that pending automatic reboot. `!DENY`
does not cancel a manual `!reboot` and cannot interrupt recovery after the
deadline closes.

At 120 seconds the watcher requests a live Palworld save, runs the existing
`palworldctl backup` operation (clean stop, filesystem archive, resume), and
waits for both the service and REST metrics to become ready. It permits at most
one automatic restart in six hours. Intentional service downtime does not
trigger the watcher.

The REST API is consumed only from `127.0.0.1` on the game host with a generated
admin credential stored outside the release. Never log, copy into Discord, or
place that credential in a command line. The game-host forced SSH command
allows only literal `watchdog status`, `watchdog arm`, and `watchdog deny`
verbs; it does not expose a shell.

Operator commands handled only by Bob:

- `!server` checks readiness and starts safely when the host gates allow it.
- `!reboot` immediately performs the existing clean backup/restart; Arc only.
- `!DENY` cancels only an automatic reboot that is still pending; Arc only.

Bob DMs Arc on pending, executing, completed, denied, failed, cooldown, and
private-tunnel failure states. Notifications are operational messages and do
not pass through an LLM or message-history storage.
