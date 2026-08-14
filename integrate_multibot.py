#!/usr/bin/env python3
"""Apply the narrow Tommy/Rubin integration to a fresh immutable release copy."""

from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"expected exactly one {label} integration point")
    return text.replace(old, new, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    args = parser.parse_args()
    main_path = args.release / "main.py"
    bridge_path = args.release / "vera_rubin_bridge.py"
    if not main_path.is_file() or not bridge_path.is_file():
        raise FileNotFoundError("release must contain main.py and vera_rubin_bridge.py")
    text = main_path.read_text(encoding="utf-8")
    if "# RUBIN_BRIDGE_INTEGRATION_V1" in text:
        return 0
    text = replace_once(
        text,
        "from bobbler_intake import BobblerIntake\n",
        "from bobbler_intake import BobblerIntake\nfrom vera_rubin_bridge import VeraRubinBridge\n",
        "import",
    )
    text = replace_once(
        text,
        "        self.llm_semaphore = asyncio.Semaphore(5)\n\n        if self.name == \"Bob\":",
        "        self.llm_semaphore = asyncio.Semaphore(5)\n\n"
        "        # RUBIN_BRIDGE_INTEGRATION_V1: exact-channel transport; Grok remains elsewhere.\n"
        "        if self.name == \"Tommy\":\n"
        "            self.vera_rubin_bridge = VeraRubinBridge(logger)\n\n"
        "        if self.name == \"Bob\":",
        "constructor",
    )
    text = replace_once(
        text,
        "        logger.info(f\"{self.name} bot is ready and connected to Discord!\")\n        if self.name == \"Bob\":",
        "        logger.info(f\"{self.name} bot is ready and connected to Discord!\")\n"
        "        if self.name == \"Tommy\":\n"
        "            await self.vera_rubin_bridge.start(self)\n"
        "        if self.name == \"Bob\":",
        "ready hook",
    )
    text = replace_once(
        text,
        "        # Ignore messages from the bot itself.\n        if message.author == self.user:\n            return\n        # Arc's private Palworld boundary",
        "        # Ignore messages from the bot itself.\n"
        "        if message.author == self.user:\n"
        "            return\n"
        "        # The exact science channel is handled before history storage or any Grok path.\n"
        "        if self.name == \"Tommy\":\n"
        "            if await self.vera_rubin_bridge.handle_message(self, message):\n"
        "                return\n"
        "        # Arc's private Palworld boundary",
        "message boundary",
    )
    text = replace_once(
        text,
        "    async def on_raw_reaction_add(self, payload):\n        \"\"\"React to emoji events for image DMs and Bob's campaign tracking.\"\"\"\n        try:",
        "    async def on_raw_reaction_add(self, payload):\n"
        "        \"\"\"React to emoji events for image DMs and Bob's campaign tracking.\"\"\"\n"
        "        if self.name == \"Tommy\":\n"
        "            if await self.vera_rubin_bridge.handle_reaction(self, payload):\n"
        "                return\n"
        "        try:",
        "reaction hook",
    )
    text = replace_once(
        text,
        "    async def cleanup_tasks(self):\n        \"\"\"Clean up any active response tasks on shutdown.\"\"\"\n        if self.active_response_tasks:",
        "    async def cleanup_tasks(self):\n"
        "        \"\"\"Clean up any active response tasks on shutdown.\"\"\"\n"
        "        if self.name == \"Tommy\":\n"
        "            await self.vera_rubin_bridge.stop()\n"
        "        if self.active_response_tasks:",
        "shutdown hook",
    )
    main_path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
