import asyncio
import json
import logging
from pathlib import Path
import tempfile
import unittest

from research_run_control import (
    ResearchRunController,
    ResearchRunResult,
    discord_response,
    parse_control_response,
)


class ResearchRunControlTests(unittest.TestCase):
    def test_parse_running_response(self):
        result = parse_control_response(
            json.dumps(
                {
                    "status": "running",
                    "stage": "wait_for_mmlu_pro",
                    "completed": 5178,
                    "expected": 12032,
                    "ignored": "/secret/path",
                }
            )
        )
        self.assertEqual(result.status, "running")
        self.assertEqual(result.stage, "wait_for_mmlu_pro")
        self.assertEqual(result.completed, 5178)
        self.assertEqual(result.expected, 12032)

    def test_parse_rejects_unbounded_or_invalid_payloads(self):
        self.assertEqual(parse_control_response("not json").status, "unavailable")
        self.assertEqual(
            parse_control_response('{"status":"root-shell"}').status,
            "unavailable",
        )
        result = parse_control_response(
            '{"status":"failed","stage":"../../etc/passwd"}'
        )
        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.stage)

    def test_controller_uses_fixed_remote_command(self):
        calls = []

        async def runner(command, timeout):
            calls.append((command, timeout))
            return 0, '{"status":"recovery_queued","stage":"triage"}'

        with tempfile.TemporaryDirectory() as temporary:
            key = Path(temporary) / "key"
            known = Path(temporary) / "known"
            key.touch()
            known.touch()
            controller = ResearchRunController(
                allowed_user_ids=frozenset({123}),
                host="127.0.0.1",
                port=22222,
                user="orwel",
                identity_file=key,
                known_hosts_file=known,
                logger=logging.getLogger("test"),
                runner=runner,
            )
            result = asyncio.run(controller.execute("restart"))

        self.assertEqual(result.status, "recovery_queued")
        self.assertEqual(calls[0][0][-1], "research restart")
        self.assertNotIn("shell", calls[0][0])

    def test_discord_response_is_sanitized(self):
        text = discord_response(
            ResearchRunResult(
                "running", "wait_for_mmlu_pro", completed=12, expected=100
            ),
            "@owner",
        )
        self.assertIn("12/100", text)
        self.assertNotIn("/home/", text)


if __name__ == "__main__":
    unittest.main()
