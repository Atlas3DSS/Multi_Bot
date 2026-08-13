#!/usr/bin/env python3
"""Reconstruct the pre-Rubin main.py after an accidentally followed release symlink."""

from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"expected exactly one {label} rollback point")
    return text.replace(old, new, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    args = parser.parse_args()
    path = args.release / "main.py"
    text = path.read_text(encoding="utf-8")
    if "# RUBIN_BRIDGE_INTEGRATION_V1" not in text:
        return 0
    text = replace_once(
        text,
        "from bobbler_intake import BobblerIntake\nfrom vera_rubin_bridge import VeraRubinBridge\n",
        "from bobbler_intake import BobblerIntake\n",
        "import",
    )
    text = replace_once(
        text,
        "        # RUBIN_BRIDGE_INTEGRATION_V1: exact-channel transport; Grok remains elsewhere.\n"
        "        if self.name == \"Tommy\":\n"
        "            self.vera_rubin_bridge = VeraRubinBridge(logger)\n\n",
        "",
        "constructor",
    )
    text = replace_once(
        text,
        "        if self.name == \"Tommy\":\n"
        "            await self.vera_rubin_bridge.start(self)\n",
        "",
        "ready hook",
    )
    text = replace_once(
        text,
        "        # The exact science channel is handled before history storage or any Grok path.\n"
        "        if self.name == \"Tommy\":\n"
        "            if await self.vera_rubin_bridge.handle_message(self, message):\n"
        "                return\n",
        "",
        "message boundary",
    )
    text = replace_once(
        text,
        "        if self.name == \"Tommy\":\n"
        "            if await self.vera_rubin_bridge.handle_reaction(self, payload):\n"
        "                return\n",
        "",
        "reaction hook",
    )
    text = replace_once(
        text,
        "        if self.name == \"Tommy\":\n"
        "            await self.vera_rubin_bridge.stop()\n",
        "",
        "shutdown hook",
    )
    path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
