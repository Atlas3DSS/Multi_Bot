import unittest

from campaign_control import (
    append_download_link,
    campaign_is_active,
    human_size,
    parse_campaign_command,
    parse_message_reference,
    parse_user_ids,
)


class CampaignControlTests(unittest.TestCase):
    def test_parse_operator_ids_fail_closed(self):
        self.assertEqual(parse_user_ids("7, bad, -1, 8, 7"), frozenset({7, 8}))

    def test_parse_commands_and_preserve_windows_path_spacing(self):
        command = parse_campaign_command(
            '<@1128> !campaign file "C:\\Atlas  Models\\Ezra.lys"',
            bot_user_id=1128,
        )
        self.assertEqual(command.action, "file")
        self.assertEqual(command.argument, "C:\\Atlas  Models\\Ezra.lys")
        box_command = parse_campaign_command(
            '<@1128> !campaign link "https://app.box.com/folder/123456"',
            bot_user_id=1128,
        )
        self.assertEqual(box_command.action, "file")
        self.assertEqual(
            box_command.argument,
            "https://app.box.com/folder/123456",
        )
        self.assertEqual(
            parse_campaign_command("!campaign", bot_user_id=1128).action,
            "csv",
        )
        self.assertIsNone(parse_campaign_command("campaign end", bot_user_id=1128))

    def test_parse_message_references(self):
        self.assertEqual(parse_message_reference("123"), (None, 123))
        self.assertEqual(
            parse_message_reference(
                "https://discord.com/channels/1/222/333"
            ),
            (222, 333),
        )
        self.assertIsNone(parse_message_reference("https://example.com/333"))

    def test_legacy_campaign_is_active_and_links_dedupe(self):
        campaign = {}
        self.assertTrue(campaign_is_active(campaign))
        link = {"url": "https://example.invalid/a"}
        self.assertTrue(append_download_link(campaign, link))
        self.assertFalse(append_download_link(campaign, link))
        campaign["status"] = "ended"
        self.assertFalse(campaign_is_active(campaign))

    def test_human_size(self):
        self.assertEqual(human_size(1), "1 B")
        self.assertEqual(human_size(1024 * 1024), "1.0 MiB")


if __name__ == "__main__":
    unittest.main()
