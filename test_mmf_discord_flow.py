import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock


os.environ.setdefault("XAI_API_KEY", "test-key")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
os.environ.setdefault("GEMINI_API_KEY", "test-key")
for token_name in (
    "CLAUDE_BOT_TOKEN",
    "TOMMY_BOT_TOKEN",
    "BOB_BOT_TOKEN",
    "GEORGE_BOT_TOKEN",
):
    os.environ.setdefault(token_name, "test-token")

# Production owns this private allowlist file; the isolated source candidate
# intentionally excludes it.  Supply a non-secret test module before main loads.
allowed = types.ModuleType("allowed")
allowed.allowed_channels = {}
allowed.allowed_users = {}
sys.modules.setdefault("allowed", allowed)

from main import MMF_PARENT_GROUP_ID, MultiBot
from arc_bob_router import ArcPlan
from mmf_user_groups import (
    ARC_DISCORD_ID,
    CoordinatorResult,
    MMFJobStore,
    parse_group,
)
from mmf_worker.coordinator import CoordinatorBackend


class FakeChannel:
    def __init__(self):
        self.sent = []

    async def send(self, content, **kwargs):
        self.sent.append((content, kwargs))
        return FakeSentMessage(self, content)


class FakeSentMessage:
    def __init__(self, channel, content):
        self.channel = channel
        self.content = content

    async def edit(self, *, content):
        self.content = content
        self.channel.sent.append((content, {"edited": True}))


class FakeMessage:
    def __init__(self, *, content, author_id, message_id=9001):
        self.content = content
        self.id = message_id
        self.author = types.SimpleNamespace(id=author_id, mention=f"<@{author_id}>")
        self.channel = FakeChannel()
        self.reference = None
        self.guild = None


class LocalCoordinator:
    def __init__(self, store):
        self.backend = CoordinatorBackend(
            parent_group_id=MMF_PARENT_GROUP_ID,
            store=store,
        )

    async def submit_item(self, **kwargs):
        value = self.backend.submit_item(kwargs)
        return CoordinatorResult(value["status"], job_id=value["job_id"])

    async def submit_contact(self, **kwargs):
        value = self.backend.submit_contact({**kwargs, "consent": True})
        return CoordinatorResult(value["status"], job_id=value["job_id"])

    async def status(self, **kwargs):
        value = self.backend.status(kwargs, executor_configured=True)
        return CoordinatorResult(
            "ok",
            counts=value["counts"],
            group_id=value["group_id"],
            canonical_url=value["canonical_url"],
            executor_configured=value["executor_configured"],
        )

    async def retry(self, **kwargs):
        value = self.backend.retry(kwargs)
        return CoordinatorResult("ok", count=value["count"])


def command_bot(store):
    bot = types.SimpleNamespace()
    bot.name = "Bob"
    bot.user = types.SimpleNamespace(id=1128960694172258344)
    bot.mmf_coordinator = LocalCoordinator(store)
    bot._campaign_from_target = lambda *args, **kwargs: None
    bot._campaign_label = lambda campaign: "test campaign"
    return bot


class MMFDiscordCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = MMFJobStore(Path(self.temp.name) / "jobs.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    async def test_arc_box_setup_queues_exact_parent_scoped_job(self):
        bot = command_bot(self.store)
        message = FakeMessage(
            content='!mmf setup "Test_Item_1"', author_id=ARC_DISCORD_ID
        )
        handled = await MultiBot.handle_mmf_admin_command(bot, message)
        self.assertTrue(handled)
        job = self.store.claim_next(now_epoch=100)
        self.assertEqual(job.parent_group_id, MMF_PARENT_GROUP_ID)
        self.assertIsNone(job.group_id)
        self.assertEqual(job.source_ref, "Test_Item_1")
        self.assertEqual(job.created_by, ARC_DISCORD_ID)

    async def test_arc_human_named_child_queues_without_group_identifier(self):
        bot = command_bot(self.store)
        message = FakeMessage(
            content='!mmf group "Giveaway Test" | "Test_Item_1"',
            author_id=ARC_DISCORD_ID,
            message_id=9004,
        )
        handled = await MultiBot.handle_mmf_admin_command(bot, message)
        self.assertTrue(handled)
        job = self.store.claim_next(now_epoch=100)
        self.assertIsNone(job.group_id)
        self.assertEqual(job.group_name, "Giveaway Test")
        self.assertEqual(job.source_ref, "Test_Item_1")
        self.assertNotIn("40725", message.channel.sent[-1][0])

    async def test_parent_group_of_groups_is_never_queued(self):
        bot = command_bot(self.store)
        message = FakeMessage(
            content="!mmf existing 40725 | Test_Item_1",
            author_id=ARC_DISCORD_ID,
            message_id=9002,
        )
        handled = await MultiBot.handle_mmf_admin_command(bot, message)
        self.assertTrue(handled)
        self.assertIsNone(self.store.claim_next(now_epoch=100))
        self.assertIn("parent group of groups", message.channel.sent[-1][0])

    async def test_non_arc_cannot_queue_even_if_operator(self):
        bot = command_bot(self.store)
        message = FakeMessage(
            content="!mmf share 40727 | 817326", author_id=123456789
        )
        handled = await MultiBot.handle_mmf_admin_command(bot, message)
        self.assertTrue(handled)
        self.assertIsNone(self.store.claim_next(now_epoch=100))
        self.assertIn("restricted to Arc", message.channel.sent[-1][0])

class MMFDiscordContactTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = MMFJobStore(Path(self.temp.name) / "jobs.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    async def test_consenting_contact_queues_child_only_and_redeem_email(self):
        campaign_id = 77
        child = parse_group("40727")
        self.store.bind_campaign(
            campaign_id,
            parent_group_id=MMF_PARENT_GROUP_ID,
            group=child,
            bound_by=ARC_DISCORD_ID,
        )
        bot = types.SimpleNamespace(
            name="Bob",
            user=types.SimpleNamespace(id=1128960694172258344),
            user_to_campaign={555: campaign_id},
            campaigns={campaign_id: {"message_id": campaign_id, "model_name": "Drop"}},
            allowed_users={},
            contact_prompted=set(),
            mmf_coordinator=LocalCoordinator(self.store),
        )
        bot.llm_extract_contact_details = AsyncMock(
            return_value=("Person@Example.com", None)
        )
        bot.update_campaign_contact = AsyncMock()
        bot.compose_contact_acknowledgement = types.MethodType(
            MultiBot.compose_contact_acknowledgement, bot
        )

        message = FakeMessage(content="Person@Example.com", author_id=555)
        handled = await MultiBot.handle_campaign_contact_response(bot, message)
        self.assertTrue(handled)
        job = self.store.claim_next(now_epoch=100)
        self.assertEqual(job.parent_group_id, MMF_PARENT_GROUP_ID)
        self.assertEqual(job.group_id, 40727)
        self.assertNotEqual(job.group_id, MMF_PARENT_GROUP_ID)
        self.assertTrue(job.notify)
        self.assertEqual(job.email, "person@example.com")
        self.assertEqual(job.created_by, ARC_DISCORD_ID)
        acknowledgement = message.channel.sent[-1][0]
        self.assertNotIn("Person@Example.com", acknowledgement)
        self.assertIn("redeem email", acknowledgement)

    async def test_contact_before_binding_waits_without_needing_resend(self):
        campaign_id = 88
        bot = types.SimpleNamespace(
            name="Bob",
            user=types.SimpleNamespace(id=1128960694172258344),
            user_to_campaign={556: campaign_id},
            campaigns={campaign_id: {"message_id": campaign_id, "model_name": "Drop"}},
            allowed_users={},
            contact_prompted=set(),
            mmf_coordinator=LocalCoordinator(self.store),
        )
        bot.llm_extract_contact_details = AsyncMock(
            return_value=("waiting@example.com", None)
        )
        bot.update_campaign_contact = AsyncMock()
        bot.compose_contact_acknowledgement = types.MethodType(
            MultiBot.compose_contact_acknowledgement, bot
        )
        message = FakeMessage(content="waiting@example.com", author_id=556)
        handled = await MultiBot.handle_campaign_contact_response(bot, message)
        self.assertTrue(handled)
        self.assertEqual(self.store.summary(campaign_id), {"waiting_binding": 1})
        self.assertIsNone(self.store.claim_next(now_epoch=100))
        self.assertIn("do not need to resend", message.channel.sent[-1][0])


class ArcToolExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_human_named_item_waits_for_verified_completion(self):
        class Coordinator:
            async def submit_item(self, **kwargs):
                self.submitted = kwargs
                return CoordinatorResult("queued", job_id="a" * 32)

            async def job_result(self, **kwargs):
                return CoordinatorResult("completed", code="completed")

        bot = object.__new__(MultiBot)
        bot.mmf_coordinator = Coordinator()
        bot.campaigns = {}
        bot.get_most_recent_campaign = lambda **kwargs: None
        message = FakeMessage(
            content="add the item",
            author_id=ARC_DISCORD_ID,
            message_id=9010,
        )
        result = await bot.execute_arc_tool(
            message,
            ArcPlan(
                "mmf_item",
                group_name="Giveaway Test",
                item_ref="Test_Item_1",
            ),
        )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.remember_group)
        self.assertEqual(bot.mmf_coordinator.submitted["group_name"], "Giveaway Test")
        self.assertIsNone(bot.mmf_coordinator.submitted["group_id"])
        response = message.channel.sent[-1][0]
        self.assertIn("child group **Giveaway Test**", response)
        self.assertNotIn("40725", response)
        self.assertNotIn("aaaaaaaa", response)

    async def test_blocked_delete_reports_scoped_backup_without_ids(self):
        class Coordinator:
            async def delete_group(self, **kwargs):
                self.submitted = kwargs
                return CoordinatorResult(
                    "endpoint_changed",
                    code="backup_created_delete_failed",
                )

        bot = object.__new__(MultiBot)
        bot.mmf_coordinator = Coordinator()
        message = FakeMessage(
            content="delete Giveaway Test",
            author_id=ARC_DISCORD_ID,
            message_id=9011,
        )
        result = await bot.execute_arc_tool(
            message,
            ArcPlan("mmf_delete", group_name="Giveaway Test"),
        )

        self.assertEqual(result.status, "blocked_after_backup")
        self.assertTrue(result.remember_group)
        response = message.channel.sent[-1][0]
        self.assertIn("scoped backup", response)
        self.assertIn("child group remains", response)
        self.assertNotIn("40725", response)
        self.assertNotIn("109486", response)


if __name__ == "__main__":
    unittest.main()
