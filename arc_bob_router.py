"""Arc-specific private tool routing before Bob's general Discord flow."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Awaitable, Callable

import discord
from openai import AsyncOpenAI

from mmf_user_groups import ARC_DISCORD_ID


ATLAS_PARENT_NAME = "Atlas Coin Network"
STATE_VERSION = 1
PENDING_TTL = timedelta(hours=1)
MAX_MESSAGE_LENGTH = 8_000
MAX_FIELD_LENGTH = 4_096
PASSTHROUGH_COMMANDS = (
    "!mmf",
    "!campaign",
    "!palworld",
    "!transfer",
    "!sync",
    "!packages",
    "!steam_update",
    "!server",
    "!reboot",
    "!deny",
)
OPERATIONAL_CUES = re.compile(
    r"\b(?:palworld|game server|steam update|transfer|sync|package|"
    r"myminifactory|mmf|atlas coin network|user group|subgroup|giveaway|campaign|"
    r"same group|item added|add (?:an? )?item|add .{0,80} group|"
    r"delete (?:the )?group|delete .{0,80} group|end (?:the )?campaign)\b",
    re.IGNORECASE,
)
PARENT_ALIASES = frozenset(
    {
        "atlas coin network",
        "giveaway atlas coin network",
        "main atlas coin network group",
        "main group",
        "group of groups",
    }
)
ACTIONS = frozenset(
    {
        "not_tool_request",
        "cancel_pending",
        "palworld_restart",
        "palworld_status",
        "palworld_cancel_restart",
        "palworld_transfer",
        "palworld_sync",
        "palworld_packages",
        "palworld_steam_update",
        "palworld_toggle",
        "palworld_help",
        "mmf_item",
        "mmf_delete",
        "mmf_status",
        "mmf_retry",
        "campaign_start",
        "campaign_end",
        "campaign_status",
        "campaign_publish",
    }
)
PLAN_FIELDS = (
    "group_name",
    "item_ref",
    "message_ref",
    "campaign_name",
)


ARC_TOOL_PROMPT = """You route Arc's private Bob messages to a small set of real tools.

Arc is Atlas's primary operator for Palworld, MyMiniFactory User Groups, and
Discord giveaway campaigns. Interpret her shorthand, typos, and short follow-up
answers charitably. Use the structured pending context and last child group when
she says "same group". Choose one action only.

Route an action only when Arc is asking Bob to do or check something. Discussion
about why a command failed is not a new action. If a required human name, item,
or post link is missing, choose the intended action and leave that field null.
The application will ask one focused question. Never invent a name, link, user,
or target. Never target Atlas Coin Network itself. It is a parent group of
groups. MMF items, members, and deletions may target only a named child.

Use human names in fields. Do not convert a human name into a numeric Discord,
MMF object, or MMF group identifier. Choose cancel_pending when Arc clearly
cancels the unfinished request. Choose not_tool_request for normal conversation.
"""


ROUTE_TOOL = {
    "type": "function",
    "name": "route_arc_request",
    "description": "Select one constrained Arc tool action and its human-named inputs.",
    "strict": True,
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": sorted(ACTIONS)},
            "group_name": {"type": ["string", "null"]},
            "item_ref": {"type": ["string", "null"]},
            "message_ref": {"type": ["string", "null"]},
            "campaign_name": {"type": ["string", "null"]},
            "all_campaigns": {"type": "boolean"},
        },
        "required": [
            "action",
            "group_name",
            "item_ref",
            "message_ref",
            "campaign_name",
            "all_campaigns",
        ],
    },
}


@dataclass(frozen=True)
class ArcPlan:
    action: str
    group_name: str | None = None
    item_ref: str | None = None
    message_ref: str | None = None
    campaign_name: str | None = None
    all_campaigns: bool = False


@dataclass(frozen=True)
class ArcToolResult:
    status: str
    remember_group: bool = False


Planner = Callable[[str, dict[str, Any]], Awaitable[ArcPlan]]


def _clean_optional(value: object, *, limit: int = MAX_FIELD_LENGTH) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("invalid_plan")
    candidate = re.sub(r"\s+", " ", value).strip().strip('"\'')
    if (
        not candidate
        or len(candidate) > limit
        or any(ord(char) < 32 for char in candidate)
    ):
        raise ValueError("invalid_plan")
    return candidate


def validate_plan(value: object) -> ArcPlan:
    """Validate the model output independently of its strict JSON schema."""
    expected = {"action", *PLAN_FIELDS, "all_campaigns"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("invalid_plan")
    action = value.get("action")
    if action not in ACTIONS or not isinstance(value.get("all_campaigns"), bool):
        raise ValueError("invalid_plan")
    return ArcPlan(
        action=action,
        group_name=_clean_optional(value.get("group_name"), limit=120),
        item_ref=_clean_optional(value.get("item_ref")),
        message_ref=_clean_optional(value.get("message_ref"), limit=500),
        campaign_name=_clean_optional(value.get("campaign_name"), limit=200),
        all_campaigns=bool(value["all_campaigns"]),
    )


class ArcBobRouter:
    """Give Arc private, bounded tools without Bob's normal history path."""

    def __init__(
        self,
        *,
        state_path: Path,
        model: str,
        logger: logging.Logger,
        planner: Planner | None = None,
        client: Any | None = None,
    ):
        self.state_path = state_path
        self.model = model
        self.logger = logger
        self.client = client or (AsyncOpenAI() if planner is None else None)
        self.planner = planner or self._plan_with_model
        self._lock = asyncio.Lock()
        state_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            state_path.parent.chmod(0o700)
        except OSError:
            pass

    @classmethod
    def from_environment(cls, logger: logging.Logger) -> "ArcBobRouter":
        return cls(
            state_path=Path(
                os.environ.get(
                    "ARC_BOB_ROUTER_STATE",
                    "/var/lib/multibot/arc-bob-router/state.json",
                )
            ),
            model=os.environ.get(
                "ARC_BOB_ROUTER_MODEL",
                os.environ.get("BOB_RESPONSE_MODEL", "gpt-5.5"),
            ),
            logger=logger,
        )

    def _default_state(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "pending": None,
            "last_group_name": None,
        }

    def _read_state(self) -> dict[str, Any]:
        try:
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return self._default_state()
        if (
            not isinstance(value, dict)
            or set(value) != {"version", "pending", "last_group_name"}
            or value.get("version") != STATE_VERSION
        ):
            return self._default_state()
        last_group = value.get("last_group_name")
        if last_group is not None:
            try:
                last_group = _clean_optional(last_group, limit=120)
            except ValueError:
                last_group = None
        pending = self._validate_pending(value.get("pending"))
        return {
            "version": STATE_VERSION,
            "pending": pending,
            "last_group_name": last_group,
        }

    def _validate_pending(self, value: object) -> dict[str, Any] | None:
        if not isinstance(value, dict) or set(value) != {
            "action",
            "fields",
            "missing",
            "expires_at",
        }:
            return None
        action = value.get("action")
        fields = value.get("fields")
        missing = value.get("missing")
        expires_at = value.get("expires_at")
        if (
            action not in ACTIONS
            or not isinstance(fields, dict)
            or set(fields) != {*PLAN_FIELDS, "all_campaigns"}
            or not isinstance(missing, list)
            or any(item not in {*PLAN_FIELDS, "all_campaigns"} for item in missing)
            or not isinstance(expires_at, str)
        ):
            return None
        try:
            expiry = datetime.fromisoformat(expires_at)
        except ValueError:
            return None
        if expiry.tzinfo is None or expiry <= datetime.now(timezone.utc):
            return None
        try:
            plan = validate_plan({"action": action, **fields})
        except ValueError:
            return None
        return {
            "action": plan.action,
            "fields": {
                field: getattr(plan, field)
                for field in (*PLAN_FIELDS, "all_campaigns")
            },
            "missing": list(dict.fromkeys(missing)),
            "expires_at": expiry.astimezone(timezone.utc).isoformat(),
        }

    def _write_state(self, value: dict[str, Any]) -> None:
        descriptor, temporary = tempfile.mkstemp(
            prefix=".arc-router-", suffix=".tmp", dir=self.state_path.parent
        )
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                descriptor = -1
                json.dump(value, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.state_path)
            os.chmod(self.state_path, 0o600)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    async def _plan_with_model(
        self, content: str, context: dict[str, Any]
    ) -> ArcPlan:
        if self.client is None:
            raise RuntimeError("planner_client_unavailable")
        response = await self.client.responses.create(
            model=self.model,
            instructions=ARC_TOOL_PROMPT,
            input=json.dumps(
                {"current_message": content, "structured_context": context},
                ensure_ascii=True,
                separators=(",", ":"),
            ),
            tools=[ROUTE_TOOL],
            tool_choice={"type": "function", "name": "route_arc_request"},
            parallel_tool_calls=False,
            reasoning={"effort": "low"},
            store=False,
        )
        calls = [
            item
            for item in (getattr(response, "output", None) or [])
            if getattr(item, "type", None) == "function_call"
            and getattr(item, "name", None) == "route_arc_request"
        ]
        if len(calls) != 1:
            raise RuntimeError("planner_output_invalid")
        try:
            value = json.loads(str(getattr(calls[0], "arguments", "")))
        except json.JSONDecodeError as exc:
            raise RuntimeError("planner_output_invalid") from exc
        return validate_plan(value)

    @staticmethod
    def _context(bot: Any, state: dict[str, Any]) -> dict[str, Any]:
        active_names: list[str] = []
        campaigns = getattr(bot, "campaigns", {})
        if isinstance(campaigns, dict):
            for campaign in campaigns.values():
                if campaign.get("status", "active") != "active":
                    continue
                name = str(campaign.get("model_name") or "").strip()
                if name and name not in active_names:
                    active_names.append(name[:200])
        return {
            "pending": state["pending"],
            "last_child_group": state["last_group_name"],
            "active_campaign_names": active_names[:20],
            "parent_group_name": ATLAS_PARENT_NAME,
        }

    @staticmethod
    def _merge_pending(
        content: str,
        plan: ArcPlan,
        pending: dict[str, Any] | None,
    ) -> ArcPlan:
        if pending is None:
            return plan
        if plan.action not in {"not_tool_request", pending["action"]}:
            return plan
        fields = dict(pending["fields"])
        for field in (*PLAN_FIELDS, "all_campaigns"):
            incoming = getattr(plan, field)
            if incoming not in {None, False}:
                fields[field] = incoming
        if plan.action == "not_tool_request" and len(pending["missing"]) == 1:
            missing = pending["missing"][0]
            if missing != "all_campaigns":
                try:
                    fields[missing] = _clean_optional(
                        content,
                        limit=120 if missing == "group_name" else MAX_FIELD_LENGTH,
                    )
                except ValueError:
                    pass
        return validate_plan({"action": pending["action"], **fields})

    @staticmethod
    def _apply_same_group(plan: ArcPlan, last_group_name: str | None) -> ArcPlan:
        if plan.group_name and plan.group_name.casefold() in {
            "same",
            "same group",
            "that group",
            "it",
        }:
            return ArcPlan(
                **{
                    **asdict(plan),
                    "group_name": last_group_name,
                }
            )
        return plan

    @staticmethod
    def _missing(plan: ArcPlan) -> list[str]:
        if plan.action == "mmf_item":
            return [
                field
                for field in ("group_name", "item_ref")
                if getattr(plan, field) is None
            ]
        if plan.action == "mmf_delete":
            return ["group_name"] if plan.group_name is None else []
        if plan.action == "campaign_start":
            return ["message_ref"] if plan.message_ref is None else []
        if plan.action == "campaign_end" and not plan.all_campaigns:
            return ["campaign_name"] if plan.campaign_name is None else []
        if plan.action == "campaign_publish":
            return ["item_ref"] if plan.item_ref is None else []
        return []

    @staticmethod
    def _question(plan: ArcPlan, missing: str) -> str:
        if missing == "group_name":
            if plan.item_ref:
                return (
                    f"Which child group should receive **{plan.item_ref}**? "
                    "Give me the human name."
                )
            return "Which child group should I use? Give me the human name."
        if missing == "item_ref":
            if plan.group_name:
                return (
                    f"What Box file, folder, or MyMiniFactory item should I add "
                    f"to **{plan.group_name}**?"
                )
            return "Which Box file, folder, or MyMiniFactory item should I use?"
        if missing == "message_ref":
            return "Which giveaway post should I watch? Paste its Discord message link."
        if missing == "campaign_name":
            return "Which campaign should I end? Give me its human name, or say all campaigns."
        return "What exact target should I use?"

    async def handle_message(
        self,
        bot: Any,
        message: Any,
        *,
        bot_user_id: int,
    ) -> bool:
        """Handle only Arc's private operational messages."""
        is_arc = int(getattr(getattr(message, "author", None), "id", 0)) == ARC_DISCORD_ID
        is_dm = getattr(message, "guild", None) is None
        if not is_arc or not is_dm:
            return False
        content = re.sub(
            rf"<@!?{bot_user_id}>", " ", str(getattr(message, "content", ""))
        )
        content = re.sub(r"\s+", " ", content).strip()
        normalized = content.casefold()
        if not content or len(content) > MAX_MESSAGE_LENGTH:
            return False
        if any(normalized == command or normalized.startswith(f"{command} ") for command in PASSTHROUGH_COMMANDS):
            return False

        async with self._lock:
            state = self._read_state()
            pending = state["pending"]
            if pending is None and not OPERATIONAL_CUES.search(content):
                return False
            try:
                plan = await self.planner(content, self._context(bot, state))
                plan = validate_plan(asdict(plan))
            except Exception:
                self.logger.warning(
                    "Arc tool routing failed safely for message %s.",
                    getattr(message, "id", "unknown"),
                )
                await message.channel.send(
                    "I could not safely interpret that tool request. Name the action and target once more.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return True

            if plan.action == "cancel_pending":
                state["pending"] = None
                self._write_state(state)
                await message.channel.send(
                    "Cancelled the unfinished request. Nothing was changed.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return True

            plan = self._merge_pending(content, plan, pending)
            plan = self._apply_same_group(plan, state["last_group_name"])
            if plan.action == "not_tool_request":
                return False

            if plan.group_name and plan.group_name.casefold() in PARENT_ALIASES:
                plan = ArcPlan(**{**asdict(plan), "group_name": None})
            missing = self._missing(plan)
            if missing:
                state["pending"] = {
                    "action": plan.action,
                    "fields": {
                        field: getattr(plan, field)
                        for field in (*PLAN_FIELDS, "all_campaigns")
                    },
                    "missing": missing,
                    "expires_at": (
                        datetime.now(timezone.utc) + PENDING_TTL
                    ).isoformat(),
                }
                self._write_state(state)
                await message.channel.send(
                    self._question(plan, missing[0]),
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return True

            handler = getattr(bot, "execute_arc_tool", None)
            if handler is None:
                await message.channel.send(
                    "Arc's private tools are temporarily unavailable. Nothing was changed.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return True
            state["pending"] = None
            self._write_state(state)
            try:
                result = await handler(message, plan)
            except Exception:
                self.logger.exception(
                    "Arc tool execution failed safely for action %s.", plan.action
                )
                await message.channel.send(
                    "That operation failed safely. I did not claim a change I could not verify.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return True
            if not isinstance(result, ArcToolResult):
                self.logger.error("Arc tool returned an invalid result for %s.", plan.action)
                return True
            if result.remember_group and plan.group_name:
                state = self._read_state()
                state["last_group_name"] = plan.group_name
                self._write_state(state)
            self.logger.info(
                "Arc private tool action=%s result=%s message=%s.",
                plan.action,
                result.status,
                getattr(message, "id", "unknown"),
            )
            return True
