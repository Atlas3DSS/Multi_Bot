import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import palworld_arc_link as module


class FakeChannel:
    def __init__(self):
        self.sent = []

    async def send(self, content, **kwargs):
        self.sent.append(content)
        return SimpleNamespace(edit=self._edit)

    async def _edit(self, **kwargs):
        self.sent.append(kwargs.get("content"))


class FakeMessage:
    def __init__(self, user_id, content, *, guild=None, attachments=()):
        self.author = SimpleNamespace(id=user_id)
        self.content = content
        self.guild = guild
        self.attachments = attachments
        self.channel = FakeChannel()
        self.id = 123456789012345678


class FakeGameServerController:
    def __init__(self, status="updated_ready", *, configured=True):
        self.status = status
        self.configured = configured
        self.calls = 0

    def is_configured(self):
        return self.configured

    async def steam_update(self):
        self.calls += 1
        return module.GameServerResult(self.status)


class PalworldArcLinkTests(unittest.IsolatedAsyncioTestCase):
    def build(self, root, *, game_server_controller=None):
        with patch.object(module, "AsyncOpenAI", return_value=SimpleNamespace()):
            return module.PalworldArcLink(
                state_dir=Path(root),
                service_url="http://127.0.0.1:18093",
                service_token="a" * 43,
                model="test-model",
                logger=SimpleNamespace(warning=lambda *a, **k: None),
                game_server_controller=game_server_controller,
            )

    async def test_only_arc_can_toggle(self):
        with tempfile.TemporaryDirectory() as root:
            link = self.build(root)
            outsider = FakeMessage(450847938156167168, "!palworld")
            self.assertTrue(await link.handle_message(outsider, bot_user_id=1128960694172258344))
            self.assertFalse(await link.mode_enabled())
            self.assertIn("only for Arc", outsider.channel.sent[0])

            arc = FakeMessage(module.ARC_DISCORD_ID, "!palworld")
            self.assertTrue(await link.handle_message(arc, bot_user_id=1128960694172258344))
            self.assertTrue(await link.mode_enabled())

    async def test_enabled_arc_dm_is_always_consumed(self):
        with tempfile.TemporaryDirectory() as root:
            link = self.build(root)
            await link._set_setting("mode", "on")
            with patch.object(link, "_chat", return_value="Palworld answer") as chat:
                message = FakeMessage(module.ARC_DISCORD_ID, "how are my bases?")
                # Avoid Discord's typing context in this narrow route test.
                class Typing:
                    async def __aenter__(self): return None
                    async def __aexit__(self, *args): return None
                message.channel.typing = lambda: Typing()
                self.assertTrue(await link.handle_message(message, bot_user_id=1))
                chat.assert_awaited_once()
                self.assertEqual(message.channel.sent, ["Palworld answer"])

    async def test_arc_guild_command_redirects_to_dm(self):
        with tempfile.TemporaryDirectory() as root:
            link = self.build(root)
            message = FakeMessage(module.ARC_DISCORD_ID, "!sync", guild=object())
            self.assertTrue(await link.handle_message(message, bot_user_id=1))
            self.assertIn("Bob's DM", message.channel.sent[0])

    async def test_only_arc_can_run_steam_update(self):
        with tempfile.TemporaryDirectory() as root:
            controller = FakeGameServerController()
            link = self.build(root, game_server_controller=controller)
            owner = FakeMessage(450847938156167168, "!steam_update")
            self.assertTrue(await link.handle_message(owner, bot_user_id=1))
            self.assertIn("only for Arc", owner.channel.sent[0])
            self.assertEqual(controller.calls, 0)

    async def test_steam_update_bypasses_chat_and_reports_verified_result(self):
        with tempfile.TemporaryDirectory() as root:
            controller = FakeGameServerController()
            link = self.build(root, game_server_controller=controller)
            await link._set_setting("mode", "on")
            message = FakeMessage(module.ARC_DISCORD_ID, "!steam_update")
            with patch.object(link, "_chat") as chat:
                self.assertTrue(await link.handle_message(message, bot_user_id=1))
            chat.assert_not_awaited()
            self.assertEqual(controller.calls, 1)
            self.assertIn("Serializing maintenance", message.channel.sent[0])
            self.assertIn("passed its readiness check", message.channel.sent[1])

    def test_attachment_and_download_allowlists(self):
        good = SimpleNamespace(
            filename="Arc-Palworld-Sync-20260811T010203Z.zip",
            url="https://cdn.discordapp.com/attachments/1/2/file.zip",
            size=1024,
        )
        self.assertIsNotNone(module._safe_discord_attachment(good))
        good.url = "https://example.com/file.zip"
        self.assertIsNone(module._safe_discord_attachment(good))
        self.assertIsNotNone(
            module._safe_download_url(
                "https://discorddownloads.atlas3dss.com/palworld-files/abc/file.zip"
            )
        )


if __name__ == "__main__":
    unittest.main()
