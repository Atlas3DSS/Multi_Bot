from __future__ import annotations

import asyncio
import hashlib
import logging
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from vera_rubin_bridge import (
    APPROVAL_EMOJI,
    APPROVAL_PROMPT,
    APPROVER_USER_ID,
    DENIAL_EMOJI,
    SCIENCE_CHANNEL_ID,
    VeraRubinBridge,
)


class VeraRubinApprovalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        token = root / "token"
        token.write_text("a" * 64, encoding="utf-8")
        token.chmod(0o600)
        self.environment = patch.dict(
            os.environ,
            {
                "VERA_RUBIN_BRIDGE_ENABLED": "1",
                "VERA_RUBIN_BRIDGE_TOKEN_FILE": str(token),
                "VERA_RUBIN_BRIDGE_STATE": str(root / "bridge.sqlite3"),
                "VERA_RUBIN_APPROVER_USER_ID": str(APPROVER_USER_ID),
            },
            clear=False,
        )
        self.environment.start()
        self.bridge = VeraRubinBridge(logging.getLogger("rubin-approval-test"))

    def tearDown(self) -> None:
        self.environment.stop()
        self.temporary.cleanup()

    def _awaiting_approval(self) -> dict[str, object]:
        queued = self.bridge._queue_public_post(
            dedupe_key="digest:test",
            kind="digest",
            public_content="A candidate preview",
            digest_id="digest-id",
            candidate_id="candidate-id",
            artifact_payload=b"png-ish",
            artifact_sha256=hashlib.sha256(b"png-ish").hexdigest(),
            filename="candidate.png",
        )
        claimed = self.bridge._claim_next_for_presentation()
        self.assertEqual(claimed["approval_id"], queued["approval_id"])
        self.bridge._mark_presented(queued["approval_id"], "preview-1", "prompt-1")
        return self.bridge._approval_for_prompt("prompt-1")

    def test_verified_channel_and_exact_prompt_are_pinned(self) -> None:
        self.assertEqual(SCIENCE_CHANNEL_ID, 1017247228684931122)
        self.assertEqual(APPROVER_USER_ID, 450847938156167168)
        self.assertEqual(APPROVAL_EMOJI, "🫡")
        self.assertEqual(DENIAL_EMOJI, "❌")
        self.assertEqual(APPROVAL_PROMPT, "emjoi here monkey if you agree")

    def test_only_exact_approver_reaction_releases_prompt(self) -> None:
        approval = self._awaiting_approval()
        self.bridge._deliver_approved = AsyncMock(return_value=False)
        bot = SimpleNamespace()

        wrong_user = SimpleNamespace(
            message_id="prompt-1",
            user_id=APPROVER_USER_ID + 1,
            emoji=APPROVAL_EMOJI,
            channel_id=99,
        )
        self.assertTrue(asyncio.run(self.bridge.handle_reaction(bot, wrong_user)))
        self.assertEqual(
            self.bridge._approval_for_prompt("prompt-1")["status"],
            "awaiting_approval",
        )

        wrong_emoji = SimpleNamespace(
            message_id="prompt-1",
            user_id=APPROVER_USER_ID,
            emoji="👍",
            channel_id=99,
        )
        self.assertTrue(asyncio.run(self.bridge.handle_reaction(bot, wrong_emoji)))
        self.assertEqual(
            self.bridge._approval_for_prompt("prompt-1")["status"],
            "awaiting_approval",
        )

        exact = SimpleNamespace(
            message_id="prompt-1",
            user_id=APPROVER_USER_ID,
            emoji=APPROVAL_EMOJI,
            channel_id=99,
        )
        self.assertTrue(asyncio.run(self.bridge.handle_reaction(bot, exact)))
        self.assertEqual(
            self.bridge._approval_for_prompt("prompt-1")["status"], "approved"
        )
        self.bridge._deliver_approved.assert_awaited_once_with(bot)
        self.assertEqual(approval["approval_id"], self.bridge._approval_for_prompt("prompt-1")["approval_id"])

    def test_only_one_preview_can_be_active(self) -> None:
        first = self.bridge._queue_public_post(
            dedupe_key="post:first", kind="science_chat", public_content="first"
        )
        self.bridge._queue_public_post(
            dedupe_key="post:second", kind="science_chat", public_content="second"
        )
        claimed = self.bridge._claim_next_for_presentation()
        self.assertEqual(claimed["approval_id"], first["approval_id"])
        self.assertIsNone(self.bridge._claim_next_for_presentation())

    def test_only_exact_approver_can_deny_and_advance_queue(self) -> None:
        approval = self._awaiting_approval()
        self.bridge._present_next = AsyncMock(return_value=True)
        bot = SimpleNamespace()

        wrong_user = SimpleNamespace(
            message_id="prompt-1",
            user_id=APPROVER_USER_ID + 1,
            emoji=DENIAL_EMOJI,
            channel_id=99,
        )
        self.assertTrue(asyncio.run(self.bridge.handle_reaction(bot, wrong_user)))
        self.assertEqual(
            self.bridge._approval_for_prompt("prompt-1")["status"],
            "awaiting_approval",
        )
        self.bridge._present_next.assert_not_awaited()

        exact = SimpleNamespace(
            message_id="prompt-1",
            user_id=APPROVER_USER_ID,
            emoji=DENIAL_EMOJI,
            channel_id=99,
        )
        self.assertTrue(asyncio.run(self.bridge.handle_reaction(bot, exact)))
        denied = self.bridge._approval_for_prompt("prompt-1")
        self.assertEqual(denied["approval_id"], approval["approval_id"])
        self.assertEqual(denied["status"], "denied")
        self.assertIsNotNone(denied["denied_at"])
        self.bridge._present_next.assert_awaited_once_with(bot)

    def test_presenting_state_recovers_to_queue_after_restart(self) -> None:
        queued = self.bridge._queue_public_post(
            dedupe_key="post:recover", kind="science_chat", public_content="recover"
        )
        self.assertEqual(
            self.bridge._claim_next_for_presentation()["approval_id"],
            queued["approval_id"],
        )
        restarted = VeraRubinBridge(logging.getLogger("rubin-approval-restart-test"))
        self.assertEqual(
            restarted._approval_for_dedupe("post:recover")["status"], "queued"
        )

    def test_preview_seeds_only_the_denial_control(self) -> None:
        self.bridge._queue_public_post(
            dedupe_key="post:no-preseed",
            kind="science_chat",
            public_content="manual approval only",
        )
        notice = SimpleNamespace(id=1)
        preview = SimpleNamespace(id=2)
        prompt = SimpleNamespace(id=3, add_reaction=AsyncMock())
        dm = SimpleNamespace(send=AsyncMock(side_effect=[notice, preview, prompt]))
        user = SimpleNamespace(
            id=APPROVER_USER_ID,
            dm_channel=dm,
            create_dm=AsyncMock(return_value=dm),
        )
        bot = SimpleNamespace(get_user=lambda user_id: user)

        self.assertTrue(asyncio.run(self.bridge._present_next(bot)))
        prompt.add_reaction.assert_awaited_once_with(DENIAL_EMOJI)
        self.assertNotEqual(DENIAL_EMOJI, APPROVAL_EMOJI)
        self.assertEqual(
            self.bridge._approval_for_prompt("3")["status"], "awaiting_approval"
        )

    def test_restart_restores_denial_control_on_exact_active_prompt(self) -> None:
        approval = self._awaiting_approval()
        with sqlite3.connect(self.bridge.state_path) as connection:
            connection.execute(
                "UPDATE approvals SET prompt_message_id='1' WHERE approval_id=?",
                (approval["approval_id"],),
            )
            connection.commit()
        prompt = SimpleNamespace(
            author=SimpleNamespace(id=1082162256235737138),
            content=APPROVAL_PROMPT,
            add_reaction=AsyncMock(),
        )
        dm = SimpleNamespace(fetch_message=AsyncMock(return_value=prompt))
        user = SimpleNamespace(
            id=APPROVER_USER_ID,
            dm_channel=dm,
            create_dm=AsyncMock(return_value=dm),
        )
        bot = SimpleNamespace(
            get_user=lambda user_id: user,
            fetch_user=AsyncMock(return_value=user),
        )

        self.assertTrue(asyncio.run(self.bridge._ensure_active_denial_control(bot)))
        dm.fetch_message.assert_awaited_once_with(1)
        prompt.add_reaction.assert_awaited_once_with(DENIAL_EMOJI)

    def test_mail_delivery_dedupe_is_separate_from_public_approvals(self) -> None:
        alert_id = "a" * 64
        self.assertIsNone(self.bridge._mail_delivery(alert_id))
        self.bridge._record_mail_delivery(alert_id, "123456789")
        self.assertEqual(self.bridge._mail_delivery(alert_id), "123456789")
        self.assertIsNone(self.bridge._approval_for_dedupe(f"mail:{alert_id}"))

    def test_monthly_link_is_queued_without_a_discord_upload(self) -> None:
        share_id = "b" * 32
        public_url = f"https://discorddownloads.atlas3dss.com/rubin-share/{share_id}"
        payload = {
            "schema_version": "rubin-local.tom-monster-outbox.v1",
            "share": {
                "id": share_id,
                "product_id": "20260813T010125Z-dff706a6",
                "status": "active",
                "origin": "simulation",
                "publication_status": "pending",
                "target_name": "Andromeda Galaxy",
                "width": 43008,
                "height": 32256,
                "logical_pixels": 1387266048,
                "tile_size": 512,
                "manifest_sha256": "a" * 64,
            },
            "public_url": public_url,
            "poster_url": f"{public_url}/poster",
            "expected_tile_count": 7102,
            "claim_boundary": "procedural_simulation_not_sky_data",
            "delivery_marker": f"rubin-monster:{share_id}",
            "required_bot_id": 1082162256235737138,
            "required_channel_id": SCIENCE_CHANNEL_ID,
        }
        self.bridge._request = AsyncMock(
            return_value=(200, json.dumps(payload).encode("utf-8"))
        )
        asyncio.run(self.bridge._ingest_next_monster())
        approval = self.bridge._approval_for_dedupe(f"monster:{share_id}")
        self.assertEqual(approval["kind"], "monster")
        self.assertEqual(approval["monster_share_id"], share_id)
        self.assertIsNone(approval["artifact_path"])
        self.assertIn(public_url, approval["public_content"])

    def test_monthly_link_cannot_escape_the_pinned_https_origin(self) -> None:
        with self.assertRaises(RuntimeError):
            self.bridge._validate_monster_url(
                "https://evil.example/rubin-share/" + "c" * 32,
                "c" * 32,
            )


if __name__ == "__main__":
    unittest.main()
