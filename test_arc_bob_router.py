import asyncio
import json
import logging
import os
from pathlib import Path
import tempfile
import types
import unittest

from arc_bob_router import (
    ARC_DISCORD_ID,
    ArcBobRouter,
    ArcPlan,
    ArcToolResult,
    ROUTE_TOOL,
    validate_plan,
)


class FakeChannel:
    def __init__(self):
        self.sent = []

    async def send(self, content, **kwargs):
        self.sent.append((content, kwargs))


class FakeMessage:
    def __init__(self, content, *, author_id=ARC_DISCORD_ID, message_id=1, guild=None):
        self.content = content
        self.author = types.SimpleNamespace(id=author_id)
        self.id = message_id
        self.guild = guild
        self.channel = FakeChannel()
        self.attachments = []


class FakeBot:
    def __init__(self):
        self.campaigns = {}
        self.executed = []

    async def execute_arc_tool(self, message, plan):
        self.executed.append(plan)
        return ArcToolResult("accepted", remember_group=plan.action == "mmf_item")


class SequencePlanner:
    def __init__(self, *plans):
        self.plans = list(plans)
        self.contexts = []

    async def __call__(self, content, context):
        self.contexts.append((content, context))
        return self.plans.pop(0)


class ArcBobRouterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.state_path = Path(self.temp.name) / "private" / "state.json"
        self.bot = FakeBot()

    def tearDown(self):
        self.temp.cleanup()

    def router(self, planner):
        return ArcBobRouter(
            state_path=self.state_path,
            model="test-model",
            logger=logging.getLogger("arc-router-test"),
            planner=planner,
        )

    async def test_non_arc_and_normal_chat_stay_in_normal_flow(self):
        planner = SequencePlanner(ArcPlan("not_tool_request"))
        router = self.router(planner)
        non_arc = FakeMessage("delete the group", author_id=7)
        normal = FakeMessage("how are you?")

        self.assertFalse(await router.handle_message(self.bot, non_arc, bot_user_id=99))
        self.assertFalse(await router.handle_message(self.bot, normal, bot_user_id=99))
        self.assertEqual(planner.contexts, [])

    async def test_exact_commands_continue_to_existing_deterministic_routes(self):
        planner = SequencePlanner(ArcPlan("not_tool_request"))
        router = self.router(planner)
        for command in ("!mmf status", "!palworld", "!steam_update", "!campaign status"):
            with self.subTest(command=command):
                self.assertFalse(
                    await router.handle_message(
                        self.bot, FakeMessage(command), bot_user_id=99
                    )
                )
        self.assertEqual(planner.contexts, [])

    async def test_one_question_completes_item_request_without_free_text_history(self):
        planner = SequencePlanner(
            ArcPlan("mmf_item", item_ref="Test_Item_1"),
            ArcPlan("not_tool_request"),
        )
        router = self.router(planner)
        first = FakeMessage("add Test_Item_1 to a user group", message_id=10)
        second = FakeMessage("Giveaway Test", message_id=11)

        self.assertTrue(await router.handle_message(self.bot, first, bot_user_id=99))
        self.assertIn("Which child group", first.channel.sent[-1][0])
        self.assertEqual(self.bot.executed, [])
        self.assertTrue(await router.handle_message(self.bot, second, bot_user_id=99))

        self.assertEqual(len(self.bot.executed), 1)
        plan = self.bot.executed[0]
        self.assertEqual(plan.group_name, "Giveaway Test")
        self.assertEqual(plan.item_ref, "Test_Item_1")
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.assertIsNone(state["pending"])
        self.assertEqual(state["last_group_name"], "Giveaway Test")
        self.assertEqual(os.stat(self.state_path).st_mode & 0o777, 0o600)
        serialized = self.state_path.read_text(encoding="utf-8")
        self.assertNotIn("add Test_Item_1 to a user group", serialized)

    async def test_same_group_uses_structured_last_group(self):
        first_planner = SequencePlanner(
            ArcPlan("mmf_item", group_name="Giveaway Test", item_ref="First Item")
        )
        router = self.router(first_planner)
        await router.handle_message(
            self.bot,
            FakeMessage("add First Item to the Giveaway Test group", message_id=20),
            bot_user_id=99,
        )

        second_planner = SequencePlanner(
            ArcPlan("mmf_item", group_name="same group", item_ref="Second Item")
        )
        router.planner = second_planner
        await router.handle_message(
            self.bot,
            FakeMessage("same group, add Second Item", message_id=21),
            bot_user_id=99,
        )
        self.assertEqual(self.bot.executed[-1].group_name, "Giveaway Test")

    async def test_parent_group_name_is_rejected_as_a_direct_target(self):
        planner = SequencePlanner(
            ArcPlan(
                "mmf_item",
                group_name="Atlas Coin Network",
                item_ref="Test Item",
            )
        )
        router = self.router(planner)
        message = FakeMessage("add Test Item to Atlas Coin Network")

        self.assertTrue(await router.handle_message(self.bot, message, bot_user_id=99))
        self.assertEqual(self.bot.executed, [])
        self.assertIn("Which child group", message.channel.sent[-1][0])

    async def test_named_delete_dispatches_without_numeric_target(self):
        planner = SequencePlanner(ArcPlan("mmf_delete", group_name="Giveaway Test"))
        router = self.router(planner)
        message = FakeMessage("delete the Giveaway Test group", message_id=30)

        self.assertTrue(await router.handle_message(self.bot, message, bot_user_id=99))
        self.assertEqual(self.bot.executed[-1].action, "mmf_delete")
        self.assertEqual(self.bot.executed[-1].group_name, "Giveaway Test")

    async def test_cancel_clears_pending_without_execution(self):
        planner = SequencePlanner(
            ArcPlan("mmf_delete"),
            ArcPlan("cancel_pending"),
        )
        router = self.router(planner)
        await router.handle_message(
            self.bot, FakeMessage("delete a user group", message_id=40), bot_user_id=99
        )
        cancel = FakeMessage("cancel that", message_id=41)
        self.assertTrue(await router.handle_message(self.bot, cancel, bot_user_id=99))
        self.assertIn("Cancelled", cancel.channel.sent[-1][0])
        self.assertEqual(self.bot.executed, [])
        self.assertIsNone(json.loads(self.state_path.read_text())["pending"])


class PlannerContractTests(unittest.IsolatedAsyncioTestCase):
    def test_arc_tools_precede_private_modes_and_normal_history(self):
        source = (Path(__file__).parent / "main.py").read_text(encoding="utf-8")
        start = source.index("    async def on_message(self, message):")
        end = source.index("    async def on_raw_reaction_add", start)
        route = source[start:end]
        arc_tools = route.index("await self.arc_bob_router.handle_message(")
        mmf = route.index("await self.handle_mmf_admin_command(message)")
        campaign = route.index("await self.handle_campaign_admin_command(message)")
        palworld = route.index("await self.palworld_arc_link.handle_message(")
        history = route.index("get_message_db().store_message(message)")
        self.assertLess(arc_tools, mmf)
        self.assertLess(mmf, palworld)
        self.assertLess(campaign, palworld)
        self.assertLess(arc_tools, palworld)
        self.assertLess(arc_tools, history)

    async def test_responses_call_is_strict_single_tool_and_not_stored(self):
        captured = {}
        arguments = {
            "action": "mmf_delete",
            "group_name": "Giveaway Test",
            "item_ref": None,
            "message_ref": None,
            "campaign_name": None,
            "all_campaigns": False,
        }

        class Responses:
            async def create(self, **kwargs):
                captured.update(kwargs)
                call = types.SimpleNamespace(
                    type="function_call",
                    name="route_arc_request",
                    arguments=json.dumps(arguments),
                )
                return types.SimpleNamespace(output=[call])

        client = types.SimpleNamespace(responses=Responses())
        with tempfile.TemporaryDirectory() as temp:
            router = ArcBobRouter(
                state_path=Path(temp) / "state.json",
                model="test-model",
                logger=logging.getLogger("arc-router-contract-test"),
                client=client,
            )
            plan = await router._plan_with_model(
                "delete Giveaway Test", {"pending": None}
            )

        self.assertEqual(plan.action, "mmf_delete")
        self.assertEqual(captured["tools"], [ROUTE_TOOL])
        self.assertEqual(
            captured["tool_choice"],
            {"type": "function", "name": "route_arc_request"},
        )
        self.assertFalse(captured["parallel_tool_calls"])
        self.assertFalse(captured["store"])

    def test_plan_rejects_extra_fields_and_numeric_names(self):
        valid = {
            "action": "mmf_status",
            "group_name": None,
            "item_ref": None,
            "message_ref": None,
            "campaign_name": None,
            "all_campaigns": False,
        }
        self.assertEqual(validate_plan(valid).action, "mmf_status")
        with self.assertRaises(ValueError):
            validate_plan({**valid, "extra": "no"})
        with self.assertRaises(ValueError):
            validate_plan({**valid, "group_name": 40725})


if __name__ == "__main__":
    unittest.main()
