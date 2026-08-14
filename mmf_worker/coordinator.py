#!/usr/bin/env python3
"""Devbox-owned MMF queue, binding, and retry coordinator.

The Discord Droplet submits bounded events over a loopback SSH tunnel.  This
service owns durable state and serially dispatches idempotent work to the
Workstation's authenticated MMF executor over a second loopback tunnel.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import logging
from pathlib import Path
import re
import threading
from typing import Any

from mmf_user_groups import (
    ARC_DISCORD_ID,
    MMFDispatcher,
    MMFJob,
    MMFJobStore,
    MMFServiceClient,
    normalize_email,
    normalize_group_name,
    normalize_object_ref,
    normalize_source_ref,
    normalize_username,
)


MAX_REQUEST_BYTES = 16 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43,256}")
ITEM_FIELDS = frozenset(
    {
        "campaign_id",
        "parent_group_id",
        "group_id",
        "group_name",
        "source_ref",
        "object_ref",
        "created_by",
    }
)
CONTACT_FIELDS = frozenset(
    {
        "campaign_id",
        "parent_group_id",
        "email",
        "mmf_username",
        "discord_user_id",
        "consent",
        "created_by",
    }
)
CAMPAIGN_FIELDS = frozenset({"campaign_id", "created_by"})
RETRY_FIELDS = frozenset({"created_by"})
JOB_FIELDS = frozenset({"job_id", "created_by"})
DELETE_FIELDS = frozenset(
    {"operation_id", "parent_group_id", "group_name", "created_by"}
)


def _positive_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("validation_failed")
    return value


def _exact_dict(value: object, fields: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("validation_failed")
    return value


def load_token(path: Path) -> str:
    try:
        token = path.read_text(encoding="ascii").strip()
    except OSError as exc:
        raise RuntimeError("token_unavailable") from exc
    if not TOKEN_PATTERN.fullmatch(token):
        raise RuntimeError("token_invalid")
    return token


class CoordinatorBackend:
    def __init__(self, *, parent_group_id: int, store: MMFJobStore):
        self.parent_group_id = _positive_int(parent_group_id)
        self.store = store
        self.wake_event = threading.Event()

    def _authorization(self, parent_group_id: object, created_by: object) -> tuple[int, int]:
        parent = _positive_int(parent_group_id)
        creator = _positive_int(created_by)
        if parent != self.parent_group_id or creator != ARC_DISCORD_ID:
            raise ValueError("validation_failed")
        return parent, creator

    def submit_item(self, raw: object) -> dict[str, Any]:
        value = _exact_dict(raw, ITEM_FIELDS)
        campaign_id = _positive_int(value["campaign_id"])
        parent, creator = self._authorization(
            value["parent_group_id"], value["created_by"]
        )
        raw_group_id = value["group_id"]
        group_id = _positive_int(raw_group_id) if raw_group_id is not None else None
        if group_id == parent:
            raise ValueError("validation_failed")
        group_name = normalize_group_name(value["group_name"])
        source_ref = normalize_source_ref(value["source_ref"])
        object_ref = (
            normalize_object_ref(value["object_ref"])
            if value["object_ref"]
            else None
        )
        if (
            (value["group_name"] is not None and group_name is None)
            or (value["source_ref"] is not None and source_ref is None)
            or (value["object_ref"] is not None and object_ref is None)
        ):
            raise ValueError("validation_failed")
        job_id, inserted = self.store.enqueue_item(
            campaign_id=campaign_id,
            parent_group_id=parent,
            group_id=group_id,
            group_name=group_name,
            source_ref=source_ref,
            object_ref=object_ref,
            created_by=creator,
        )
        self.wake_event.set()
        return {
            "status": "queued" if inserted else "already_known",
            "job_id": job_id,
        }

    def submit_contact(self, raw: object) -> dict[str, Any]:
        value = _exact_dict(raw, CONTACT_FIELDS)
        campaign_id = _positive_int(value["campaign_id"])
        parent, creator = self._authorization(
            value["parent_group_id"], value["created_by"]
        )
        if value["consent"] is not True:
            raise ValueError("validation_failed")
        discord_user_id = _positive_int(value["discord_user_id"])
        email = normalize_email(value["email"])
        username = normalize_username(value["mmf_username"])
        if (
            (value["email"] is not None and email is None)
            or (value["mmf_username"] is not None and username is None)
            or (email is None and username is None)
        ):
            raise ValueError("validation_failed")
        binding = self.store.binding(campaign_id)
        if binding is not None and binding.parent_group_id != parent:
            raise ValueError("validation_failed")
        job_id, inserted = self.store.enqueue_member(
            campaign_id=campaign_id,
            parent_group_id=parent,
            group_id=(binding.group_id if binding else None),
            email=email,
            mmf_username=username,
            discord_user_id=discord_user_id,
            created_by=creator,
            notify=True,
        )
        if binding:
            self.wake_event.set()
        return {
            "status": (
                ("queued" if inserted else "already_known")
                if binding
                else "waiting_binding"
            ),
            "job_id": job_id,
        }

    def status(self, raw: object, *, executor_configured: bool) -> dict[str, Any]:
        value = _exact_dict(raw, CAMPAIGN_FIELDS)
        campaign_id = _positive_int(value["campaign_id"])
        if _positive_int(value["created_by"]) != ARC_DISCORD_ID:
            raise ValueError("validation_failed")
        binding = self.store.binding(campaign_id)
        return {
            "status": "ok",
            "counts": self.store.summary(campaign_id),
            "group_id": binding.group_id if binding else None,
            "canonical_url": binding.canonical_url if binding else None,
            "executor_configured": bool(executor_configured),
        }

    def retry(self, raw: object) -> dict[str, Any]:
        value = _exact_dict(raw, RETRY_FIELDS)
        if _positive_int(value["created_by"]) != ARC_DISCORD_ID:
            raise ValueError("validation_failed")
        count = self.store.retry_manual()
        self.wake_event.set()
        return {"status": "ok", "count": count}

    def job_result(self, raw: object) -> dict[str, Any]:
        value = _exact_dict(raw, JOB_FIELDS)
        if _positive_int(value["created_by"]) != ARC_DISCORD_ID:
            raise ValueError("validation_failed")
        job_id = value.get("job_id")
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("validation_failed")
        result = self.store.job_result(job_id)
        if result is None:
            return {"status": "not_found", "code": ""}
        status, code = result
        return {"status": status, "code": code}

    def delete_group(
        self,
        raw: object,
        *,
        executor: MMFServiceClient,
        lock: threading.Lock,
    ) -> dict[str, Any]:
        """Run one idempotent child-scoped backup and deletion synchronously."""
        value = _exact_dict(raw, DELETE_FIELDS)
        operation_id = _positive_int(value["operation_id"])
        parent, creator = self._authorization(
            value["parent_group_id"], value["created_by"]
        )
        group_name = normalize_group_name(value["group_name"])
        if group_name is None:
            raise ValueError("validation_failed")
        material = (
            f"mmf-delete-v1\0{operation_id}\0{parent}\0"
            f"{group_name.casefold()}\0{creator}"
        ).encode("utf-8")
        job = MMFJob(
            job_id=hashlib.sha256(material).hexdigest()[:32],
            action="delete_group",
            campaign_id=operation_id,
            parent_group_id=parent,
            group_id=None,
            group_name=group_name,
            source_ref=None,
            object_ref=None,
            email=None,
            mmf_username=None,
            discord_user_id=None,
            notify=False,
            created_by=creator,
            attempt_count=0,
        )
        if not lock.acquire(blocking=False):
            return {"status": "busy", "code": "busy"}
        try:
            result = executor.execute_sync(job)
        finally:
            lock.release()
        return {"status": result.status, "code": result.code}


class CoordinatorRunner:
    def __init__(self, *, backend: CoordinatorBackend, dispatcher: MMFDispatcher):
        self.backend = backend
        self.dispatcher = dispatcher
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._thread_main,
            name="mmf-coordinator-dispatcher",
            daemon=True,
        )

    async def _run(self) -> None:
        while not self.stop_event.is_set():
            result = await self.dispatcher.dispatch_one()
            if result is not None:
                continue
            self.backend.wake_event.clear()
            await asyncio.to_thread(self.backend.wake_event.wait, 30)

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception:
            logging.exception("MMF coordinator dispatcher stopped unexpectedly.")

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.backend.wake_event.set()
        self.thread.join(timeout=5)


class CoordinatorHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address,
        handler,
        *,
        token: str,
        backend: CoordinatorBackend,
        executor_configured: bool,
        executor_client: MMFServiceClient | None = None,
    ):
        super().__init__(address, handler)
        self.token = token
        self.backend = backend
        self.executor_configured = executor_configured
        self.executor_client = executor_client
        self.maintenance_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server: CoordinatorHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        logging.info("MMF coordinator HTTP %s", format % args)

    def _send(self, status: int, value: dict[str, Any]) -> None:
        encoded = json.dumps(value, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_RESPONSE_BYTES:
            status = 500
            encoded = b'{"status":"unavailable"}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(
                200,
                {
                    "status": "ok",
                    "executor_configured": self.server.executor_configured,
                },
            )
        else:
            self._send(404, {"status": "not_found"})

    def do_POST(self) -> None:
        supplied = self.headers.get("Authorization", "")
        if not hmac.compare_digest(supplied, f"Bearer {self.server.token}"):
            self._send(401, {"status": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if not 1 <= length <= MAX_REQUEST_BYTES:
            self._send(400, {"status": "validation_failed"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if self.path == "/v1/item":
                result = self.server.backend.submit_item(payload)
            elif self.path == "/v1/contact":
                result = self.server.backend.submit_contact(payload)
            elif self.path == "/v1/status":
                result = self.server.backend.status(
                    payload,
                    executor_configured=self.server.executor_configured,
                )
            elif self.path == "/v1/retry":
                result = self.server.backend.retry(payload)
            elif self.path == "/v1/delete":
                if self.server.executor_client is None:
                    self._send(503, {"status": "unavailable", "code": "not_configured"})
                    return
                result = self.server.backend.delete_group(
                    payload,
                    executor=self.server.executor_client,
                    lock=self.server.maintenance_lock,
                )
            elif self.path == "/v1/job":
                result = self.server.backend.job_result(payload)
            else:
                self._send(404, {"status": "not_found"})
                return
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self._send(400, {"status": "validation_failed"})
            return
        self._send(200, result)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18097)
    parser.add_argument("--parent-group-id", type=int, default=40725)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--state-db", type=Path, required=True)
    parser.add_argument("--executor-url", default="http://127.0.0.1:18096")
    parser.add_argument("--executor-token-file", type=Path, required=True)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "::1"} or not 1 <= args.port <= 65535:
        raise RuntimeError("unsafe_listener")
    coordinator_token = load_token(args.token_file)
    executor_token = load_token(args.executor_token_file)
    client = MMFServiceClient(
        service_url=args.executor_url,
        token=executor_token,
        logger=logging.getLogger("mmf-executor-client"),
    )
    if not client.configured:
        raise RuntimeError("executor_configuration_invalid")
    store = MMFJobStore(args.state_db)
    backend = CoordinatorBackend(parent_group_id=args.parent_group_id, store=store)
    dispatcher = MMFDispatcher(
        store=store,
        client=client,
        logger=logging.getLogger("mmf-dispatcher"),
    )
    runner = CoordinatorRunner(backend=backend, dispatcher=dispatcher)
    server = CoordinatorHTTPServer(
        (args.host, args.port),
        Handler,
        token=coordinator_token,
        backend=backend,
        executor_configured=client.configured,
        executor_client=client,
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    runner.start()
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        runner.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
