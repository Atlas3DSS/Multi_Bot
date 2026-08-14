# Arc-only MyMiniFactory User Group automation

This feature lets Arc ask Bob to find an exact Box item, share the matching MMF
object into a child User Group, and add consenting campaign participants to that
child with the MMF redeem email enabled.

## Non-negotiable safety rule

MMF group `40725` (Giveaway Atlas Coin Network) is a **parent group-of-groups**.
It is never a direct object or user target. Every mutation is preceded by a live
MMF read proving that the selected subgroup has `parent.id == 40725`.

The rule is enforced independently in four places:

1. Bob's command parser rejects `40725` as a subgroup.
2. The Devbox coordinator rejects it and accepts authorization only from Arc's
   immutable Discord ID (`373957009617453057`).
3. The Workstation executor rejects it before obtaining an MMF API client.
4. The MMF client reads the child page and checks its live `parent.id` before
   every object, user, or notification request.

No owner/operator override bypasses these checks.

## Host and trust layout

```text
Arc / consenting reactor
          |
          v
Bob on Droplet (Discord transport only)
          |
          | loopback-only SSH tunnel, coordinator token
          v
Devbox coordinator :18097
  durable jobs, dedupe, bindings, leases, retries
          |
          | loopback-only SSH tunnel, separate executor token
          v
Workstation executor :18096
  Box metadata resolver + in-memory Chrome auth export
          |
          v
MyMiniFactory private web endpoints
```

- The Droplet stores no MMF queue or binding database.
- The Devbox owns authoritative event state and retry behavior.
- The Workstation owns the dedicated signed-in Chrome profile. Browser cookies
  are exported only in memory for one job, never returned to Bob or Devbox, and
  never written to disk by the executor.
- Both HTTP services bind to `127.0.0.1` only. Their tokens are distinct.
- Completed member jobs erase email, MMF username, and Discord user ID from the
  coordinator job row. Manual/retry jobs retain the contact only while needed.

## Arc's private Bob route

Arc can use plain language in Bob's DM. Bob recognizes bounded Palworld,
campaign, and MMF requests before private modes, message history, tax intake,
attachments, or Bob's general prompt. The router uses one strict tool decision
with API storage disabled. It stores no free-form Arc message or model response.

The only durable context is a mode-`0600` JSON file with an optional child group
name and a one-hour structured pending request. This context lets Arc say
`same group` or answer one focused follow-up question. Bob never stores the
original wording in this state.

Arc-facing replies use human campaign, group, and item names. Numeric MMF group
and object identifiers remain internal. The retired acceptance route is not
wired into Bob and cannot capture Arc's DMs.

### New child subgroup from Box

```text
!mmf setup "exact Box folder/file name or Box item URL"
```

`!mmf new` is an alias. Bob resolves the Box item read-only. For a folder, its
exact name is used for both the subgroup and MMF object match. For a file, the
exact filename and extensionless name are both considered; exactly one MMF
object must match or the job stops for manual review.

### Human-named child subgroup

```text
!mmf group "Child Group Name" | "exact Box item"
```

Arc can also say `add Test_Item_1 to Giveaway Test`. Bob creates or reuses the
named child, shares the exact item, waits for the private executor's final
result, and then reports verified completion or the safe failure reason.

### Status and recovery

```text
!mmf status
!mmf retry
!mmf help
```

- Reply to a tracked announcement to target that campaign.
- Otherwise Bob uses the newest active campaign, then the newest tracked one.
- With no tracked campaign, the item setup is a standalone job and does not
  attach future reactors automatically.
- `retry` requeues only manual/failed work after Arc fixes authentication,
  ambiguity, or an endpoint change. It does not weaken validation.

## Reaction/contact behavior

1. A reaction to an active tracked announcement triggers Bob's existing DM.
2. The reactor replies with an email address or MMF username. That reply is
   consent for this campaign's MMF access and redeem email.
3. Bob sends a bounded event to the Devbox coordinator before the general
   Discord history/LLM route. The raw contact is not copied into Bob's general
   message database.
4. If Arc already linked the campaign, the child-only member job is queued.
5. If Arc has not linked it yet, the job remains `waiting_binding` and cannot be
   dispatched. Arc's later successful setup promotes it automatically, so the
   person does not need to resend their details.
6. The Workstation executor validates the child, adds/reuses the MMF member,
   and sends/reuses the redeem notification idempotently.

## Idempotency and failure behavior

- Bob/HTTP retries deduplicate at the Devbox queue.
- The Workstation stores only a request digest and safe result code. Replaying
  the same job ID and body returns the completed result without touching MMF.
- A reused job ID with different content is rejected.
- MMF reads happen before every mutation. Authentication loss, endpoint shape
  changes, missing objects, and ambiguity all fail closed.
- `auth_required`, `endpoint_changed`, `ambiguous`, `not_found`, and source
  ambiguity/not-found require Arc intervention. Transport/unavailable results
  use bounded exponential backoff and stop after six attempts.
- Redeem notifications are idempotent: an already-notified member is a no-op.

## Child deletion and scoped backups

Arc names one child group in plain language. Bob never accepts
`Atlas Coin Network` as the deletion target.

Before deletion, the Workstation executor:

1. Resolves exactly one direct child by name.
2. Captures only that child and its descendants.
3. Writes and reloads a private integrity-protected snapshot.
4. Re-reads the same subtree and stops if an assignment changed.
5. Calls the exact derived delete route.
6. Verifies that the parent changed only by removal of that child.

A child deletion does not trigger an account-wide or parent-wide backup. The
snapshot includes the child's parent relationship, objects, member names,
email addresses, notification state, and descendants. Browser cookies,
authorization headers, tokens, and user-agent values are excluded.

If MyMiniFactory rejects deletion after the snapshot, Bob reports that the
scoped backup succeeded and that the named child remains. Bob never reports a
successful deletion without the post-state proof.

## Service files and state

### Workstation

- App root: `%LOCALAPPDATA%\Atlas\MMF-Automation\app`
- Dedicated Chrome profile: `%LOCALAPPDATA%\Atlas\MMF-Automation-Chrome`
- Executor token: `%LOCALAPPDATA%\Atlas\MMF-Automation\config\executor-token`
- Safe digest database: `%LOCALAPPDATA%\Atlas\MMF-Automation\state\executions.sqlite3`
- Scoped deletion backups: `%LOCALAPPDATA%\Atlas\MMF-Automation\state\group-backups`
- Listener: `127.0.0.1:18096`

The executor needs the Windows Python environment from
`mmf_worker/requirements-windows.txt`, the Box Drive root/catalog, the shuttle
Incoming root, and Chrome remote debugging on `127.0.0.1:9223`.

### Devbox

- Release root: `~/services/mmf-coordinator/releases/<release>`
- Current link: `~/services/mmf-coordinator/current`
- Coordinator token: `~/services/mmf-coordinator/config/coordinator-token`
- Executor token: `~/services/mmf-coordinator/config/executor-token`
- State: `~/services/mmf-coordinator/state/jobs.sqlite3`
- Listener: `127.0.0.1:18097`

### Droplet

- Coordinator token: `/etc/multibot/mmf-coordinator.token`
- Bob URL: `MMF_COORDINATOR_URL=http://127.0.0.1:18097`
- Arc router state: `/var/lib/multibot/arc-bob-router/state.json`
- Optional model override: `ARC_BOB_ROUTER_MODEL`
- No MMF database, browser cookie, Box path, or executor token.

## Validation performed for this candidate

- Derived add/remove, existing-child, create-child, add-member, and redeem-email
  routes from authenticated HAR captures, then permanently deleted the raw HARs.
- Kept only value-redacted endpoint summaries outside the release.
- Proved live that groups `40727` and `109387` are children of `40725`.
- Proved an already-present object in `109387` returns `already_present` with no
  mutation and one execution attempt.
- Proved an exact live Box filename resolves before the same non-mutating MMF
  check.
- Simulated Arc/non-Arc commands, parent rejection, reaction contact queuing,
  pending-before-binding promotion, redeem notification flags, coordinator HTTP,
  and response privacy.
- Verified that a deletion snapshot contains only the named child subtree. The
  parent and siblings remain outside the backup scope.
- Verified that an upstream deletion failure leaves the scoped snapshot valid
  and the named child intact.
- Verified that Arc's tool decision uses one strict function call with API
  storage and parallel tool calls disabled. Recognized requests run before
  Bob's private modes and normal history path.
