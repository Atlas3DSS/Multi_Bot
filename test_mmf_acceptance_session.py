from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from mmf_acceptance_session import MMFAcceptanceSession
from mmf_user_groups import ARC_DISCORD_ID


BOB_DISCORD_ID = 1128960694172258344


class FakeChannel:
    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, object]]] = []

    async def send(self, content: str, **kwargs: object) -> None:
        self.sent.append((content, kwargs))


class FakeMessage:
    def __init__(
        self,
        *,
        content: str,
        author_id: int = ARC_DISCORD_ID,
        message_id: int = 1,
        guild: object | None = None,
        attachments: list[object] | None = None,
    ) -> None:
        self.content = content
        self.id = message_id
        self.author = SimpleNamespace(id=author_id)
        self.channel = FakeChannel()
        self.guild = guild
        self.attachments = attachments or []


class MMFAcceptanceSessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.state_path = Path(self.temporary.name) / "private" / "session.json"
        self.session = MMFAcceptanceSession(
            state_path=self.state_path,
            logger=logging.getLogger("mmf-acceptance-test"),
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    async def _handle(self, message: FakeMessage) -> bool:
        return await self.session.handle_message(
            message,
            bot_user_id=BOB_DISCORD_ID,
        )

    async def test_only_arc_can_open_session_and_only_in_dm(self) -> None:
        wrong_user = FakeMessage(
            content="!mmf test on",
            author_id=ARC_DISCORD_ID + 1,
        )
        self.assertTrue(await self._handle(wrong_user))
        self.assertIn("restricted to Arc", wrong_user.channel.sent[-1][0])
        self.assertFalse(self.session.snapshot()["enabled"])

        public = FakeMessage(content="!mmf test on", guild=object())
        self.assertTrue(await self._handle(public))
        self.assertIn("Bob's DM", public.channel.sent[-1][0])
        self.assertFalse(self.session.snapshot()["enabled"])

        private = FakeMessage(content="!mmf test on", message_id=20)
        self.assertTrue(await self._handle(private))
        state = self.session.snapshot()
        self.assertTrue(state["enabled"])
        self.assertEqual(state["started_message_id"], "20")

    async def test_note_is_consumed_without_storing_content(self) -> None:
        self.session.open_session(started_message_id=30)
        secret_note = "The browser failed after clicking the exact subgroup."
        note = FakeMessage(content=secret_note, message_id=31)

        self.assertTrue(await self._handle(note))
        payload = self.state_path.read_text(encoding="utf-8")
        self.assertNotIn(secret_note, payload)
        self.assertEqual(json.loads(payload)["last_message_id"], "31")
        self.assertIn("outside Bob's normal flow", note.channel.sent[-1][0])

    async def test_mmf_command_passes_to_deterministic_handler(self) -> None:
        self.session.open_session(started_message_id=40)
        command = FakeMessage(content="!mmf status", message_id=41)

        self.assertFalse(await self._handle(command))
        self.assertEqual(self.session.snapshot()["last_message_id"], "41")
        self.assertEqual(command.channel.sent, [])

    async def test_only_exact_go_records_approval(self) -> None:
        self.session.open_session(started_message_id=50)
        discussion = FakeMessage(
            content="I think we should go through one more test.",
            message_id=51,
        )
        self.assertTrue(await self._handle(discussion))
        self.assertIsNone(self.session.snapshot()["approval_message_id"])

        approval = FakeMessage(content="GO", message_id=52)
        self.assertTrue(await self._handle(approval))
        state = self.session.snapshot()
        self.assertEqual(state["approval_message_id"], "52")
        self.assertIsNotNone(state["approved_at"])
        self.assertIn("merge PR #1", approval.channel.sent[-1][0])

    async def test_attachment_is_not_inspected_or_stored(self) -> None:
        self.session.open_session(started_message_id=60)
        marker = object()
        message = FakeMessage(
            content="Please inspect this",
            message_id=61,
            attachments=[marker],
        )

        self.assertTrue(await self._handle(message))
        self.assertIn("did not inspect", message.channel.sent[-1][0])
        self.assertNotIn("Please inspect this", self.state_path.read_text("utf-8"))

    async def test_state_survives_restart_and_off_control(self) -> None:
        self.session.open_session(started_message_id=70)
        restarted = MMFAcceptanceSession(
            state_path=self.state_path,
            logger=logging.getLogger("mmf-acceptance-restart-test"),
        )
        self.assertTrue(restarted.snapshot()["enabled"])

        off = FakeMessage(content="!mmf test off", message_id=71)
        self.assertTrue(await restarted.handle_message(off, bot_user_id=BOB_DISCORD_ID))
        state = restarted.snapshot()
        self.assertFalse(state["enabled"])
        self.assertEqual(state["last_message_id"], "71")

    async def test_invalid_state_quarantines_arc_dm_until_reset(self) -> None:
        self.state_path.write_text('{"enabled":true,"extra":"content"}', "utf-8")
        message = FakeMessage(content="Do not send this to normal Bob", message_id=80)

        self.assertTrue(await self._handle(message))
        self.assertIn("did not enter", message.channel.sent[-1][0])

        reset = FakeMessage(content="!mmf test on", message_id=81)
        self.assertTrue(await self._handle(reset))
        self.assertTrue(self.session.snapshot()["enabled"])


if __name__ == "__main__":
    unittest.main()
