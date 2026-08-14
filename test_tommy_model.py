from pathlib import Path
import unittest


class TommyModelConfigurationTests(unittest.TestCase):
    def test_runtime_default_is_canonical_grok_4_6(self):
        source = Path(__file__).with_name("tommy_utils.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            'TOMMY_TEXT_MODEL = os.getenv("TOMMY_MODEL", "grok-4.6")',
            source,
        )
        self.assertNotIn(
            'TOMMY_TEXT_MODEL = os.getenv("TOMMY_MODEL", "grok-4.5")',
            source,
        )

    def test_settings_default_matches_runtime_default(self):
        source = Path(__file__).with_name("config.py").read_text(encoding="utf-8")
        self.assertIn('tommy_model: str = Field(default="grok-4.6")', source)


if __name__ == "__main__":
    unittest.main()
