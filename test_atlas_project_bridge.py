from pathlib import Path
import tempfile
import unittest

from atlas_project_bridge import (
    MAX_CONTEXT_CHARS,
    VELKHAN_DISCORD_USER_ID,
    build_velkhan_project_context,
)


class BridgeTests(unittest.TestCase):
    def fixture(self) -> tuple[tempfile.TemporaryDirectory[str], Path]:
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        (root / "README.md").write_text("Atlas overview", encoding="utf-8")
        (root / "ATLAS_LYS_GRAPH_BRIEF.md").write_text(
            "Brace graphs use parentTipId.", encoding="utf-8"
        )
        (root / "support_graph_corpus.py").write_text(
            "def brace_graph():\n    return 'scaffold diameter'\n", encoding="utf-8"
        )
        (root / "secret.json").write_text("never expose", encoding="utf-8")
        return temporary, root

    def test_wrong_user_has_no_context(self) -> None:
        temporary, root = self.fixture()
        self.addCleanup(temporary.cleanup)
        self.assertEqual(build_velkhan_project_context(1, "brace", root=root), "")

    def test_velkhan_gets_overview_and_matching_source(self) -> None:
        temporary, root = self.fixture()
        self.addCleanup(temporary.cleanup)
        result = build_velkhan_project_context(
            VELKHAN_DISCORD_USER_ID, "How are brace scaffold diameters decoded?", root=root
        )
        self.assertIn("Atlas overview", result)
        self.assertIn("support_graph_corpus.py", result)
        self.assertIn("scaffold diameter", result)
        self.assertNotIn("never expose", result)
        self.assertLessEqual(len(result), MAX_CONTEXT_CHARS)


if __name__ == "__main__":
    unittest.main()
