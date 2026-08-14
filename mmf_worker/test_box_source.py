from pathlib import Path
import sqlite3
import tempfile
import unittest

from mmf_worker.box_source import BoxSourceError, BoxSourceResolver, SourceIdentity


class BoxSourceResolverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.box_root = root / "Box"
        self.incoming_root = root / "Incoming"
        self.box_root.mkdir()
        self.incoming_root.mkdir()
        self.database_path = root / "sync.db"
        with sqlite3.connect(self.database_path) as database:
            database.execute(
                "CREATE TABLE box_item("
                "box_id TEXT,item_type INTEGER,parent_item_id TEXT,name TEXT)"
            )
            database.executemany(
                "INSERT INTO box_item VALUES(?,?,?,?)",
                [
                    ("10", 1, "0", "Models"),
                    ("11", 1, "10", "Test_Item_1"),
                    ("12", 0, "10", "Dragon.zip"),
                ],
            )
        (self.box_root / "Models" / "Test_Item_1").mkdir(parents=True)
        (self.box_root / "Models" / "Dragon.zip").write_bytes(b"test")
        self.resolver = BoxSourceResolver(
            box_root=self.box_root,
            incoming_root=self.incoming_root,
            box_sync_db=self.database_path,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_box_folder_url_returns_identity_only(self):
        self.assertEqual(
            self.resolver.resolve("https://app.box.com/folder/11"),
            SourceIdentity("Test_Item_1", ("Test_Item_1",), "folder"),
        )

    def test_file_name_returns_full_and_extensionless_object_refs(self):
        self.assertEqual(
            self.resolver.resolve("Dragon.zip"),
            SourceIdentity("Dragon", ("Dragon.zip", "Dragon"), "file"),
        )

    def test_duplicate_exact_names_fail_closed(self):
        with sqlite3.connect(self.database_path) as database:
            database.executemany(
                "INSERT INTO box_item VALUES(?,?,?,?)",
                [
                    ("20", 1, "0", "Archive"),
                    ("21", 0, "20", "Dragon.zip"),
                ],
            )
        (self.box_root / "Archive").mkdir()
        (self.box_root / "Archive" / "Dragon.zip").write_bytes(b"test")
        with self.assertRaisesRegex(BoxSourceError, "source_ambiguous"):
            self.resolver.resolve("Dragon.zip")

    def test_relative_traversal_is_rejected(self):
        with self.assertRaisesRegex(BoxSourceError, "source_not_found"):
            self.resolver.resolve("../outside")


if __name__ == "__main__":
    unittest.main()
