import json
import logging
from pathlib import Path
import tempfile
import threading
import unittest

from mmf_user_groups import (
    ARC_DISCORD_ID,
    MMFCoordinatorClient,
    MMFJobStore,
    ServiceResult,
    parse_group,
)
from mmf_worker.coordinator import (
    CoordinatorBackend,
    CoordinatorHTTPServer,
    Handler,
)


class CoordinatorHTTPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = MMFJobStore(Path(self.temp.name) / "jobs.sqlite3")
        self.backend = CoordinatorBackend(parent_group_id=40725, store=self.store)
        self.server = CoordinatorHTTPServer(
            ("127.0.0.1", 0),
            Handler,
            token="x" * 43,
            backend=self.backend,
            executor_configured=True,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = MMFCoordinatorClient(
            service_url=f"http://127.0.0.1:{self.server.server_port}",
            token="x" * 43,
            logger=logging.getLogger("test"),
        )
        self.executed = []

        class FakeExecutor:
            def execute_sync(inner_self, job):
                self.executed.append(job)
                return ServiceResult(
                    "endpoint_changed", "backup_created_delete_failed", 109486
                )

        self.server.executor_client = FakeExecutor()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    async def test_devbox_owns_item_binding_and_pending_contact_state(self):
        item = await self.client.submit_item(
            campaign_id=123,
            parent_group_id=40725,
            group_id=None,
            group_name=None,
            source_ref="Test_Item_1",
            object_ref=None,
            created_by=ARC_DISCORD_ID,
        )
        self.assertEqual(item.status, "queued")
        item_status = await self.client.job_result(
            job_id=item.job_id,
            created_by=ARC_DISCORD_ID,
        )
        self.assertEqual(item_status.status, "queued")
        self.assertEqual(item_status.code, "")

        contact = await self.client.submit_contact(
            campaign_id=123,
            parent_group_id=40725,
            email="person@example.com",
            mmf_username=None,
            discord_user_id=999,
            created_by=ARC_DISCORD_ID,
        )
        self.assertEqual(contact.status, "waiting_binding")
        self.assertNotIn("person", json.dumps(contact.__dict__))
        self.assertEqual(
            self.store.summary(123),
            {"queued": 1, "waiting_binding": 1},
        )

        self.store.bind_campaign(
            123,
            parent_group_id=40725,
            group=parse_group("40727"),
            bound_by=ARC_DISCORD_ID,
        )
        status = await self.client.status(
            campaign_id=123,
            created_by=ARC_DISCORD_ID,
        )
        self.assertEqual(status.status, "ok")
        self.assertEqual(status.group_id, 40727)
        self.assertEqual(status.counts, {"queued": 2})
        self.assertTrue(status.executor_configured)

    async def test_parent_group_and_non_arc_authorization_fail_closed(self):
        parent_target = await self.client.submit_item(
            campaign_id=123,
            parent_group_id=40725,
            group_id=40725,
            group_name=None,
            source_ref=None,
            object_ref="817326",
            created_by=ARC_DISCORD_ID,
        )
        non_arc = await self.client.submit_item(
            campaign_id=123,
            parent_group_id=40725,
            group_id=40727,
            group_name=None,
            source_ref=None,
            object_ref="817326",
            created_by=1,
        )
        self.assertEqual(parent_target.status, "unavailable")
        self.assertEqual(non_arc.status, "unavailable")
        self.assertEqual(self.store.summary(), {})

    async def test_delete_uses_human_name_and_returns_safe_backup_result(self):
        result = await self.client.delete_group(
            operation_id=987654,
            parent_group_id=40725,
            group_name="Giveaway Test",
            created_by=ARC_DISCORD_ID,
        )

        self.assertEqual(result.status, "endpoint_changed")
        self.assertEqual(result.code, "backup_created_delete_failed")
        self.assertEqual(len(self.executed), 1)
        job = self.executed[0]
        self.assertEqual(job.action, "delete_group")
        self.assertEqual(job.group_name, "Giveaway Test")
        self.assertIsNone(job.group_id)
        self.assertEqual(job.parent_group_id, 40725)

    async def test_delete_rejects_non_arc_before_executor(self):
        result = await self.client.delete_group(
            operation_id=987655,
            parent_group_id=40725,
            group_name="Giveaway Test",
            created_by=1,
        )
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(self.executed, [])

    async def test_job_result_rejects_non_arc(self):
        result = await self.client.job_result(
            job_id="a" * 32,
            created_by=1,
        )
        self.assertEqual(result.status, "unavailable")


if __name__ == "__main__":
    unittest.main()
