#!/usr/bin/env python3
"""Provision or arm one private one-download record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets

from one_shot_downloads import (
    DELETE_AFTER_DOWNLOAD,
    MANUAL_CONFIRMATION,
    OneShotDownloadStore,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--filename")
    parser.add_argument("--recipient-id", type=int)
    parser.add_argument("--recipient-label")
    parser.add_argument("--public-base", default="https://discorddownloads.atlas3dss.com")
    parser.add_argument("--initial-message-file", type=Path)
    parser.add_argument("--completion-message-file", type=Path)
    parser.add_argument("--result-file", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--arm-token")
    action.add_argument("--retire-token")
    parser.add_argument(
        "--retention-policy",
        choices=(DELETE_AFTER_DOWNLOAD, MANUAL_CONFIRMATION),
        default=DELETE_AFTER_DOWNLOAD,
    )
    args = parser.parse_args()

    store = OneShotDownloadStore(args.state_root)
    if args.arm_token:
        store.arm_initial_notice(args.arm_token)
        return 0
    if args.retire_token:
        store.retire(args.retire_token)
        return 0

    required = (
        args.source,
        args.filename,
        args.recipient_id,
        args.recipient_label,
        args.initial_message_file,
        args.completion_message_file,
        args.result_file,
    )
    if any(value is None for value in required):
        parser.error("provisioning requires every source, recipient, message, and result argument")

    token = secrets.token_urlsafe(32)
    url = f"{args.public_base.rstrip('/')}/downloads/once/{token}/{args.filename}"
    initial_message = args.initial_message_file.read_text(encoding="utf-8").replace(
        "{DOWNLOAD_URL}",
        url,
    )
    completion_message = args.completion_message_file.read_text(encoding="utf-8")
    record = store.provision(
        token=token,
        source=args.source,
        filename=args.filename,
        recipient_id=args.recipient_id,
        recipient_label=args.recipient_label,
        initial_message=initial_message,
        completion_message=completion_message,
        initial_status="held",
        retention_policy=args.retention_policy,
    )
    result = {
        "token": token,
        "url": url,
        "record": str(store._record_path(token)),
        "sha256": record["sha256"],
        "size": record["size"],
    }
    args.result_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.result_file.chmod(0o600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
