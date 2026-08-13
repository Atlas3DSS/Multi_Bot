# Bob worker-tax intake bridge

`worker_tax_intake.py` is a narrow privacy boundary for the 2025
contractor-document campaign. It has no Box client and no LLM integration. It
is disabled unless `BOB_WORKER_TAX_STATE_DIR` names an absolute private child
of `/var/lib/multibot`.

Set `BOB_WORKER_TAX_REQUIRED=true` in production. If that flag is true and the
state-directory environment variable is missing, Bob fails during startup
instead of silently running without the privacy boundary.

## Privacy and routing contract

Every Discord ID ever seen in campaign control, a structured response, a
delivery receipt, or `quarantine.private.json` is durably enrolled in the tax
privacy boundary. This is independent of `active`, participant `active`, and
`send_allowed`. Removing a participant or turning either gate off does not
remove tax protection.

The interception in `main.py` runs before the general message database,
content-preview logging, history retrieval, attachment processing, and the
LLM. For an enrolled ID, the boundary retains attachments, explicit `!taxes`
commands, exact legacy structured replies, exact legacy completion replies, and
text that appears to contain tax terms or identifiers. Those messages cannot be
added to or fetched as general Bob history. Ordinary work messages such as
`DONE` and `QUESTION` are released to Bob's normal pipeline. Existing history
from before this bridge is not deleted automatically and requires a separately
approved retention review. Never delete the quarantine, response, or receipt
files during rollback.

Attachments and malformed command payloads are discarded. The initial DM shows
the exact accepted syntax:

```text
!taxes
language: English
classification: unsure
outside_us: no
```

Classification is exactly `us_person`, `foreign_individual`,
`foreign_entity`, or `unsure`; location is exactly `yes` or `no`. Language is
one of 18 allowlisted languages and may use its English or displayed native
alias; it is stored as the canonical English name.

- A U.S. person routes to W-9 regardless of service location.
- A foreign individual routes to W-8BEN only if all 2025 services were
  physically performed outside the United States.
- Foreign entities, unsure workers, and foreign individuals with any
  unconfirmed U.S. work stop for human review.
- The bridge never selects W-8BEN-E.

For the upload phase, `responses.private.json` must exactly match both the
candidate and the separate mode-0600 upload state. The upload state schema is
`atlas_worker_tax_document_private_state_v2`. Each eligible worker records
`provisioned_form` as `w9` or `w8ben`; it must match the response-derived route.
This prevents a preprovisioned W-8BEN request from being sent to a worker who
answers as a U.S. person, or the reverse. Mismatches stop for manual
reprovisioning.

A W-9 upload message contains exactly three URLs: the two exact official IRS
URLs and one worker-specific `https://atlas3dss.app.box.com/f/<token>` URL bound
to private state. A W-8BEN upload contains exactly four: its two exact IRS URLs,
that unique Box URL, and the exact pinned public blank Atlas service-location
certification:

`https://apps.atlas3dss.com/atlas-foreign-contractor-service-location-certification-2025-v1.pdf`

The reviewed certification SHA-256 is
`ea6b3dbd0dddca5accc0f78333583beda2a52b1f18fe362eb6ec3758052aa4da`.
Intake and manual-review messages contain zero URLs. Scheme and host parsing is
case-insensitive and canonicalized so case variants cannot evade uniqueness;
reviewed paths remain exact and case-sensitive. Extra URLs, shared links,
`/filerequest/<id>` management URLs, malformed ports, queries, fragments, and
any other host/path fail closed.

Box requests begin inactive. A valid `!taxes` classification command only stores
the three structured answers and acknowledges/pause; it never activates Box or
sends a URL. A
separate local lifecycle must activate the exact matching request, record its
form binding in private state, build/review/stage the upload event, and enable
the independent outbox gate. The bridge has no Box activation API.

After upload, Bob accepts only:

```text
!taxes upload_complete: yes
```

It stores only a boolean, and only if a sent upload receipt exists for that
same Discord ID and exact canonical response digest. Changing any of the three
answers invalidates an older upload receipt. Exact legacy three-line and
`upload_complete: yes` replies remain accepted for already-delivered campaign
messages, but all new instructions use `!taxes`.

## Private state

The state directory and every parent beneath `/var/lib/multibot` must be owned
by Bob's service user and mode 0700. JSON files must be regular, single-link,
service-owned files with mode 0600. Writes are atomic and fsynced. An OS
`flock` prevents two Bob processes from operating the state concurrently.

`campaign-control.private.json` uses:

```json
{
  "schema": "atlas_worker_tax_bob_control_v1",
  "campaign_id": "atlas-2025-contractor-docs",
  "tax_year": 2025,
  "active": false,
  "participants": [
    {"discord_user_id": "123456789012345678", "active": true}
  ],
  "outbox": null
}
```

The durable files are:

- `responses.private.json`: schema `atlas_worker_tax_bob_responses_v2`; exact
  three-field responses plus true-only `upload_completed` booleans.
- `quarantine.private.json`: schema `atlas_worker_tax_bob_quarantine_v1`;
  sorted Discord IDs only.
- `delivery-receipts.private.json`: schema
  `atlas_worker_tax_bob_receipts_v2`; content-free event, response, and delivery
  hashes/statuses.
- `.worker-tax-state.lock`: mode-0600 cross-process lock.

If enabled state is missing, malformed, symlinked, hard-linked, owned by the
wrong user, too broadly readable, or concurrently locked, Bob fails closed and
does not route the DM to general storage or AI.

## Independently authorized outbox

The payroll builder's immutable stage remains non-sendable. Delivery requires
an independent control update binding the exact manifest and reviewed dry-run
approval hashes. `upload_state_relpath` is `null` for intake and a private
relative file path for upload:

```json
"outbox": {
  "stage_relpath": "outbox/reviewed-intake-stage",
  "upload_state_relpath": null,
  "stage_manifest_sha256": "<64 lowercase hex characters>",
  "approved_dry_run_sha256": "<64 lowercase hex characters>",
  "send_allowed": false
}
```

The outbox is called only from Bob's `on_ready`; no DM command or HTTP route can
activate it. Before each provider lookup, after lookup, and after the
write-ahead claim immediately before send, Bob re-reads the exact control digest
and both gates. Discord sends use `AllowedMentions.none()`.

Logical `event_id` deduplication is global across manifest hashes. An event is
claimed before Discord delivery and marked sent afterward. On the next ready
event, including while send gates are off, any crash-left `claimed` event is
changed to `delivery_unknown` and never retried automatically. A gate revoked
after claim becomes `not_sent_gate_revoked` and also requires manual review.
The candidate schema includes a reviewed integer `event_revision`; the runtime
recomputes the event ID from campaign, phase, worker, Discord ID, and revision.
After manually resolving a terminal delivery, a separately approved retry uses
`--event-revision 2` (then 3, and so on), producing a distinct event and approval
digest. Changing a revision without the matching canonical event ID is blocked.

## Production preflight (not performed by this change)

1. Stop Bob and confirm only one service/process can own the state directory.
2. Back up code and the existing private state. Create the state tree as the
   Bob service user with directories 0700 and files 0600.
3. Set `BOB_WORKER_TAX_REQUIRED=true` and
   `BOB_WORKER_TAX_STATE_DIR=/var/lib/multibot/<private-child>`.
4. Start with `active:false`, `send_allowed:false`, and no production candidate
   promotion. Confirm all intended participant IDs are present; the first
   `on_ready` durably enrolls them even though delivery is disabled.
5. Run the verification commands below against the exact code to be deployed.
6. For upload, independently compare every canonical response, Discord ID,
   `provisioned_form`, unique `/f/` URL, candidate SHA, manifest SHA, and dry-run
   approval SHA. A 14-W-8BEN/2-W-9 preprovisioned set must still be matched
   worker by worker; counts alone are not authorization.
7. Verify the pinned blank certification URL is HTTP 200, `application/pdf`,
   34,839 bytes, and has SHA-256
   `ea6b3dbd0dddca5accc0f78333583beda2a52b1f18fe362eb6ec3758052aa4da`.
   Confirm each matching Box request is activated only after its response/form
   review; Bob does not activate requests.
8. Review the candidate previews and private URL hashes without printing private
   URLs. Atomically install control with `active:true` and
   `send_allowed:true` only when ready.
9. Start Bob once. `on_ready` is the sole send trigger. Review content-free
   receipts, then atomically return both gates to false. Do not restart to retry
   `delivery_unknown`, `not_sent_gate_revoked`, or other terminal events.

## Rollback

1. Stop Bob before changing files.
2. Atomically set `active:false` and `send_allowed:false` (or set `outbox` to
   `null`). Do not roll back below the privacy interception after any campaign
   enrollment. Keep this bridge and `BOB_WORKER_TAX_REQUIRED=true` permanently,
   or replace them only with an equivalent fail-closed interceptor that retains
   attachments and likely-sensitive tax traffic while releasing ordinary work
   messages.
3. Preserve `responses.private.json`, `quarantine.private.json`,
   `delivery-receipts.private.json`, and the immutable staged artifacts. Never
   clear quarantine as part of rollback.
4. Treat `claimed`, `delivery_unknown`, and any uncertain provider outcome as
   possibly delivered. Verify manually in Discord before building a reviewed
   retry with an incremented `event_revision`; never reuse an event ID.
5. Confirm enrolled IDs' attachments, explicit tax commands, legacy structured
   replies, and likely-sensitive tax text still return before `store_message`,
   preview logging, history fetching, and model dispatch. Confirm ordinary
   `DONE` and `QUESTION` messages reach the normal workflow before restoring
   service.

## Verification

This implementation work is local only. It does not provision production
state, promote a candidate, deploy Bob, contact Discord or Box, or message a
worker.

```bash
cd /home/orwel/dev_genius/monetize/research_incident_control/multibot
python -m py_compile main.py worker_tax_intake.py test_worker_tax_intake.py
python -m unittest -v test_worker_tax_intake.py test_research_run_control.py
ruff check worker_tax_intake.py test_worker_tax_intake.py

cd /home/orwel/dev_genius/experiments/payroll
python -m py_compile build_worker_tax_document_dms.py test_build_worker_tax_document_dms.py
python -m unittest -v test_build_worker_tax_document_dms.py
ruff check build_worker_tax_document_dms.py test_build_worker_tax_document_dms.py
```
