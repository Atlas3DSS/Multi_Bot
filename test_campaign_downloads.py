import logging
import unittest

from campaign_downloads import CampaignDownloadPublisher


class CampaignDownloadPublisherTests(unittest.TestCase):
    def test_configuration_is_restricted_to_pinned_loopback_and_public_urls(self):
        logger = logging.getLogger("test")
        valid = CampaignDownloadPublisher(
            origin_url="http://127.0.0.1:18082",
            public_base_url=(
                "https://discorddownloads.atlas3dss.com/campaign-files"
            ),
            admin_token="a" * 43,
            logger=logger,
        )
        self.assertTrue(valid.is_configured())

        public_origin = CampaignDownloadPublisher(
            origin_url="https://example.com",
            public_base_url=valid.public_base_url,
            admin_token=valid.admin_token,
            logger=logger,
        )
        self.assertFalse(public_origin.is_configured())

        wrong_public_host = CampaignDownloadPublisher(
            origin_url=valid.origin_url,
            public_base_url="https://example.com/campaign-files",
            admin_token=valid.admin_token,
            logger=logger,
        )
        self.assertFalse(wrong_public_host.is_configured())


if __name__ == "__main__":
    unittest.main()
