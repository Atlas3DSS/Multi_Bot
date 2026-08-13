import asyncio
import logging
from pathlib import Path
import tempfile
import unittest

from game_server_control import (
    GameServerController,
    GameServerResult,
    discord_response,
    parse_control_response,
    parse_stability_status,
)


class GameServerControlTests(unittest.TestCase):
    def test_restart_responses_are_accepted(self):
        self.assertEqual(
            parse_control_response("RESTARTED_READY\n").status,
            "restarted_ready",
        )
        self.assertEqual(
            parse_control_response("RESTARTED_PENDING").status,
            "restarted_pending",
        )
        self.assertEqual(parse_control_response("anything else").status, "unavailable")
        self.assertEqual(parse_control_response("ARMED\n").status, "armed")
        self.assertEqual(
            parse_control_response("ALREADY_ARMED").status,
            "already_armed",
        )
        self.assertEqual(
            parse_control_response("UPDATED_READY\n").status,
            "updated_ready",
        )
        self.assertEqual(
            parse_control_response("UPDATED_PENDING").status,
            "updated_pending",
        )
        self.assertEqual(
            parse_control_response("UPDATED_STOPPED").status,
            "updated_stopped",
        )

    def test_stability_status_accepts_only_constrained_json(self):
        valid = (
            '{"status":"pending","event_id":"1750000000-deadbeef",'
            '"event_state":"pending","reason":"server-fps-critical",'
            '"deadline":1750000120,"updated_at":1750000000,'
            '"last_good_at":1749999990,"serverfps":4.5,'
            '"serverframetime":280.2,"save_ok":null}'
        )
        parsed = parse_stability_status(valid)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.event_state, "pending")
        self.assertEqual(parsed.deadline, 1750000120)

        self.assertIsNone(parse_stability_status(valid.replace('"save_ok":null', '"save_ok":1')))
        self.assertIsNone(parse_stability_status(valid.replace('"serverfps":4.5', '"serverfps":true')))
        self.assertIsNone(parse_stability_status(valid.replace('"deadline":1750000120', '"deadline":-1')))

    def test_issue_response_mentions_arc_once(self):
        result = GameServerResult("failed", "backup")
        response = discord_response(result, "<@450>", "<@373>")
        self.assertIn("<@450> <@373>", response)
        same_user = discord_response(result, "<@373>", "<@373>")
        self.assertEqual(same_user.count("<@373>"), 1)

    def test_reboot_uses_only_literal_forced_command(self):
        calls = []

        async def runner(command, timeout):
            calls.append((command, timeout))
            return 0, "RESTARTED_READY\n"

        with tempfile.TemporaryDirectory() as temp_dir:
            identity = Path(temp_dir) / "identity"
            known_hosts = Path(temp_dir) / "known_hosts"
            identity.touch()
            known_hosts.touch()
            controller = GameServerController(
                allowed_user_ids=frozenset({373}),
                host="127.0.0.1",
                port=22222,
                user="orwel",
                identity_file=identity,
                known_hosts_file=known_hosts,
                alert_user_id=373,
                logger=logging.getLogger("test"),
                runner=runner,
            )
            result = asyncio.run(controller.reboot())

        self.assertEqual(result.status, "restarted_ready")
        self.assertEqual(calls[0][0][-1], "reboot")
        self.assertEqual(calls[0][1], 150.0)

    def test_deny_uses_only_literal_forced_command(self):
        calls = []

        async def runner(command, timeout):
            calls.append((command, timeout))
            return 0, "DENIED\n"

        with tempfile.TemporaryDirectory() as temp_dir:
            identity = Path(temp_dir) / "identity"
            known_hosts = Path(temp_dir) / "known_hosts"
            identity.touch()
            known_hosts.touch()
            controller = GameServerController(
                allowed_user_ids=frozenset({373}),
                host="127.0.0.1",
                port=22222,
                user="orwel",
                identity_file=identity,
                known_hosts_file=known_hosts,
                alert_user_id=373,
                logger=logging.getLogger("test"),
                runner=runner,
            )
            result = asyncio.run(controller.deny_stability_reboot())

        self.assertEqual(result.status, "denied")
        self.assertEqual(calls[0][0][-1], "watchdog deny")
        self.assertEqual(calls[0][1], 20.0)

    def test_steam_update_uses_only_literal_forced_command(self):
        calls = []

        async def runner(command, timeout):
            calls.append((command, timeout))
            return 0, "UPDATED_READY\n"

        with tempfile.TemporaryDirectory() as temp_dir:
            identity = Path(temp_dir) / "identity"
            known_hosts = Path(temp_dir) / "known_hosts"
            identity.touch()
            known_hosts.touch()
            controller = GameServerController(
                allowed_user_ids=frozenset({373}),
                host="127.0.0.1",
                port=22222,
                user="orwel",
                identity_file=identity,
                known_hosts_file=known_hosts,
                alert_user_id=373,
                logger=logging.getLogger("test"),
                runner=runner,
            )
            result = asyncio.run(controller.steam_update())

        self.assertEqual(result.status, "updated_ready")
        self.assertEqual(calls[0][0][-1], "steam_update")
        self.assertEqual(calls[0][1], 1200.0)


if __name__ == "__main__":
    unittest.main()
