"""Pure helpers for Bob's operator-only campaign commands."""

from __future__ import annotations

from dataclasses import dataclass
import re


DISCORD_MESSAGE_LINK = re.compile(
    r"https?://(?:www\.)?(?:discord(?:app)?\.com)/channels/"
    r"(?:@me|\d+)/(\d+)/(\d+)(?:\?.*)?$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class CampaignCommand:
    action: str
    argument: str = ""


def parse_user_ids(raw: str) -> frozenset[int]:
    """Parse a comma-separated immutable Discord-user allowlist."""
    values: set[int] = set()
    for item in raw.split(","):
        try:
            value = int(item.strip())
        except ValueError:
            continue
        if value > 0:
            values.add(value)
    return frozenset(values)


def _strip_wrapping_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1].strip()
    return value


def parse_campaign_command(
    raw_content: str | None,
    *,
    bot_user_id: int,
) -> CampaignCommand | None:
    """Parse only Bob's intentionally small campaign command language."""
    content = raw_content or ""
    for mention in (f"<@{bot_user_id}>", f"<@!{bot_user_id}>"):
        content = content.replace(mention, " ")
    content = content.strip()
    if not content:
        return None

    if re.fullmatch(r"!campaign", content, flags=re.IGNORECASE):
        return CampaignCommand("csv")

    aliases = {
        "help": "help",
        "status": "status",
        "list": "status",
        "files": "files",
        "links": "files",
        "csv": "csv",
        "export": "csv",
    }
    simple = re.fullmatch(
        r"!campaign\s+(help|status|list|files|links|csv|export)",
        content,
        flags=re.IGNORECASE,
    )
    if simple:
        return CampaignCommand(aliases[simple.group(1).lower()])

    structured = re.fullmatch(
        r"!campaign\s+(start|end|stop|link|publish|file|add-file)(?:\s+(.+))?",
        content,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not structured:
        return None

    action = structured.group(1).lower()
    if action == "stop":
        action = "end"
    if action in {"link", "publish", "add-file"}:
        action = "file"
    argument = _strip_wrapping_quotes(structured.group(2) or "")
    return CampaignCommand(action, argument)


def parse_message_reference(value: str) -> tuple[int | None, int] | None:
    """Return a Discord channel/message pair from a link or bare message ID."""
    candidate = value.strip()
    if candidate.isdigit() and int(candidate) > 0:
        return None, int(candidate)
    match = DISCORD_MESSAGE_LINK.fullmatch(candidate)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def campaign_is_active(campaign: dict) -> bool:
    """Treat legacy registry entries as active until an operator ends them."""
    return campaign.get("status", "active") == "active"


def append_download_link(campaign: dict, link: dict) -> bool:
    """Append a public link once, returning whether campaign state changed."""
    links = campaign.setdefault("download_links", [])
    if any(existing.get("url") == link.get("url") for existing in links):
        return False
    links.append(link)
    return True


def human_size(byte_count: int) -> str:
    """Render a compact base-2 file size for Discord responses."""
    size = float(max(0, byte_count))
    for suffix in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or suffix == "TiB":
            if suffix == "B":
                return f"{int(size)} {suffix}"
            return f"{size:.1f} {suffix}"
        size /= 1024
    raise AssertionError("unreachable")
