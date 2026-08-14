from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
import unittest

from bobbler_intake import BobblerError, BobblerIntake, _validate_endpoint, parse_command


class FakeResponse:
    def __init__(self, payload: dict):
        self.status = 200
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit: int) -> bytes:
        return self._body


class FakeChannel:
    def __init__(self):
        self.id = 123456789012345681
        self.sent: list[str] = []

    async def send(self, content: str, **_kwargs):
        self.sent.append(content)


class BobblerTests(unittest.TestCase):
    def test_parser_requires_the_exact_command_name_and_maps_worker_states(self):
        self.assertIsNone(parse_command("!bobblertest done file.lys"))
        self.assertEqual(parse_command("!BOBBLER done file.lys").kind, "done")
        self.assertEqual(
            parse_command("<@42> !bobbler need help file.lys — long reach", bot_user_id=42).kind,
            "need_help",
        )
        self.assertEqual(parse_command("!bobbler something odd").kind, "note")

    def test_endpoint_is_pinned_to_public_tls_or_the_local_reverse_tunnel(self):
        self.assertEqual(
            _validate_endpoint(
                "https://workers.atlas3dss.com/api/internal/bobbler/events"
            ),
            "https://workers.atlas3dss.com/api/internal/bobbler/events",
        )
        self.assertEqual(
            _validate_endpoint("http://127.0.0.1:18092/api/internal/bobbler/events"),
            "http://127.0.0.1:18092/api/internal/bobbler/events",
        )
        for unsafe in (
            "http://143.198.147.67:18092/api/internal/bobbler/events",
            "https://example.com/api/internal/bobbler/events",
            "http://127.0.0.1:18092/api/internal/bobbler/events?next=evil",
        ):
            with self.assertRaises(BobblerError):
                _validate_endpoint(unsafe)

    def test_validated_delivery_sends_metadata_only_and_acknowledges(self):
        seen: list[dict] = []

        def open_request(request, timeout):
            self.assertEqual(timeout, 1.0)
            payload = json.loads(request.data)
            seen.append(payload)
            return FakeResponse(
                {
                    "acknowledged": True,
                    "event_id": payload["event_id"],
                    "duplicate": False,
                    "status": "pending",
                    "worker_name": "Diego",
                }
            )

        bridge = BobblerIntake(
            endpoint="https://workers.atlas3dss.com/api/internal/bobbler/events",
            token="x" * 48,
            logger=logging.getLogger("test"),
            request_open=open_request,
            timeout_seconds=1.0,
        )
        channel = FakeChannel()
        message = SimpleNamespace(
            id=123456789012345679,
            content="!bobbler done Kadna",
            author=SimpleNamespace(id=123456789012345678, bot=False),
            channel=channel,
            guild=None,
            attachments=[
                SimpleNamespace(
                    filename="Kadna.lys",
                    url="https://discord.invalid/this-must-never-be-forwarded",
                )
            ],
        )
        handled = asyncio.run(
            bridge.handle_message(
                message,
                bot_user_id=1128960694172258344,
                allowed_user_ids={123456789012345678},
            )
        )
        self.assertTrue(handled)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["attachment_names"], ["Kadna.lys"])
        self.assertNotIn("url", json.dumps(seen[0]).lower())
        self.assertIn("safely queued", channel.sent[-1])

    def test_transient_delivery_retries_once(self):
        calls = 0

        def open_request(request, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("temporary")
            payload = json.loads(request.data)
            return FakeResponse(
                {
                    "acknowledged": True,
                    "event_id": payload["event_id"],
                    "duplicate": True,
                    "status": "pending",
                    "worker_name": "Diego",
                }
            )

        bridge = BobblerIntake(
            endpoint="https://workers.atlas3dss.com/api/internal/bobbler/events",
            token="x" * 48,
            logger=logging.getLogger("test"),
            request_open=open_request,
        )
        receipt = bridge.submit(
            {
                "event_id": "123456789012345679",
                "discord_message_id": "123456789012345679",
                "worker_discord_id": "123456789012345678",
                "kind": "done",
                "message_text": "Kadna",
                "discord_guild_id": None,
                "discord_channel_id": "123456789012345681",
                "attachment_names": [],
            }
        )
        self.assertEqual(calls, 2)
        self.assertTrue(receipt["duplicate"])

    def test_changed_or_invalid_receipt_never_claims_success(self):
        def open_request(_request, timeout):
            self.assertGreater(timeout, 0)
            return FakeResponse(
                {
                    "acknowledged": True,
                    "event_id": "999999999999999999",
                    "duplicate": False,
                    "status": "pending",
                }
            )

        bridge = BobblerIntake(
            endpoint="https://workers.atlas3dss.com/api/internal/bobbler/events",
            token="x" * 48,
            logger=logging.getLogger("test"),
            request_open=open_request,
        )
        with self.assertRaises(BobblerError):
            bridge.submit({"event_id": "123456789012345679"})


if __name__ == "__main__":
    unittest.main()
