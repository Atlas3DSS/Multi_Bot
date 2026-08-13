"""Plain-HTTP client for the MMF User Group calls derived from live HARs.

Authentication is exported from the dedicated local Chrome context in memory
and is never returned to Bob, persisted by this module, or written to logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
import json
import re
from typing import Any, Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


MMF_ORIGIN = "https://www.myminifactory.com"
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
OBJECT_FIELDS = frozenset({"id", "name", "price", "visibility", "date_added"})


class MMFAPIError(RuntimeError):
    """An intentionally small, non-sensitive MMF failure code."""

    def __init__(self, code: str):
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
            code = "unavailable"
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class AuthSnapshot:
    cookie_header: str
    user_agent: str


@dataclass(frozen=True)
class HTTPResult:
    status: int
    content_type: str
    body: bytes

    def json(self) -> Any:
        try:
            return json.loads(self.body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MMFAPIError("endpoint_changed") from exc


@dataclass(frozen=True)
class GroupState:
    group_id: int
    name: str
    parent_id: int | None
    children: tuple[dict[str, Any], ...]
    objects: tuple[dict[str, Any], ...]
    users: tuple[dict[str, Any], ...]
    html: str
    json_values: tuple[Any, ...]


@dataclass(frozen=True)
class ItemResult:
    group_id: int
    group_created: bool
    object_added: bool


@dataclass(frozen=True)
class MemberResult:
    group_id: int
    member_id: int
    member_added: bool
    notification_sent: bool


Transport = Callable[[AuthSnapshot, str, str, dict[str, Any] | None], HTTPResult]
AuthProvider = Callable[[], AuthSnapshot]


def _valid_id(value: object) -> int:
    if isinstance(value, bool):
        raise MMFAPIError("validation_failed")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise MMFAPIError("validation_failed") from exc
    if not 1 <= parsed <= 2**63 - 1:
        raise MMFAPIError("validation_failed")
    return parsed


def _normalize_email(value: str | None) -> str | None:
    if not value:
        return None
    candidate = value.strip().lower()
    if len(candidate) > 254 or not re.fullmatch(
        r"[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9-]+(?:\.[A-Z0-9-]+)+",
        candidate,
        re.IGNORECASE,
    ):
        return None
    return candidate


def _normalize_username(value: str | None) -> str | None:
    if not value:
        return None
    candidate = value.strip().lstrip("@").casefold()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{1,63}", candidate):
        return None
    return candidate


def _normalize_group_name(value: str) -> str:
    candidate = re.sub(r"\s+", " ", value).strip()
    if not 1 <= len(candidate) <= 120 or any(ord(char) < 32 for char in candidate):
        raise MMFAPIError("validation_failed")
    return candidate


def _normalize_object_ref(value: str) -> str:
    candidate = re.sub(r"\s+", " ", value).strip().strip('"\'')
    if not 1 <= len(candidate) <= 500 or any(ord(char) < 32 for char in candidate):
        raise MMFAPIError("validation_failed")
    if candidate.startswith(("http://", "https://")):
        try:
            parsed = urlsplit(candidate)
        except ValueError as exc:
            raise MMFAPIError("validation_failed") from exc
        if (
            parsed.scheme != "https"
            or parsed.hostname not in {"myminifactory.com", "www.myminifactory.com"}
            or parsed.port not in {None, 443}
            or parsed.username
            or parsed.password
        ):
            raise MMFAPIError("validation_failed")
    return candidate


def _walk_json(value: Any) -> Iterable[Any]:
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


class _JSONCarrierParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.values: list[Any] = []
        self._script_type = ""
        self._script_parts: list[str] | None = None

    def _try_json(self, raw: str) -> None:
        candidate = unescape(raw).strip()
        if not candidate.startswith(("{", "[")):
            return
        try:
            self.values.append(json.loads(candidate))
        except json.JSONDecodeError:
            pass

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for _, value in attrs:
            if value:
                self._try_json(value)
        if tag.casefold() == "script":
            self._script_type = next(
                (value or "" for name, value in attrs if name.casefold() == "type"),
                "",
            ).casefold()
            self._script_parts = []

    def handle_data(self, data: str) -> None:
        if self._script_parts is not None:
            self._script_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() != "script" or self._script_parts is None:
            return
        value = "".join(self._script_parts).strip()
        if "json" in self._script_type or value.startswith(("{", "[")):
            self._try_json(value)
        self._script_parts = None
        self._script_type = ""


def extract_json_values(html: str) -> tuple[Any, ...]:
    parser = _JSONCarrierParser()
    parser.feed(html)
    return tuple(parser.values)


def _sequence_of_dicts(value: object) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, dict))


def parse_group_state(html: str, expected_group_id: int) -> GroupState:
    expected_group_id = _valid_id(expected_group_id)
    values = extract_json_values(html)
    candidates: list[dict[str, Any]] = []
    for root in values:
        for value in _walk_json(root):
            if not isinstance(value, dict):
                continue
            try:
                value_id = int(value.get("id"))
            except (TypeError, ValueError):
                continue
            if value_id != expected_group_id:
                continue
            if {"name", "objects", "users"}.issubset(value):
                candidates.append(value)
    if not candidates:
        raise MMFAPIError("endpoint_changed")
    candidates.sort(
        key=lambda value: sum(
            key in value for key in ("childrens", "parent", "type_number", "users")
        ),
        reverse=True,
    )
    group = candidates[0]
    parent = group.get("parent")
    parent_id = None
    if isinstance(parent, dict) and parent.get("id") is not None:
        parent_id = _valid_id(parent["id"])
    name = group.get("name")
    if not isinstance(name, str) or not name:
        raise MMFAPIError("endpoint_changed")
    return GroupState(
        group_id=expected_group_id,
        name=name,
        parent_id=parent_id,
        children=_sequence_of_dicts(group.get("childrens")),
        objects=_sequence_of_dicts(group.get("objects")),
        users=_sequence_of_dicts(group.get("users")),
        html=html,
        json_values=values,
    )


def object_candidates(state: GroupState) -> tuple[dict[str, Any], ...]:
    candidates: dict[int, dict[str, Any]] = {}
    for root in state.json_values:
        for value in _walk_json(root):
            if not isinstance(value, dict) or not OBJECT_FIELDS.issubset(value):
                continue
            try:
                object_id = _valid_id(value["id"])
            except MMFAPIError:
                continue
            if not isinstance(value.get("name"), str):
                continue
            candidates[object_id] = value
    return tuple(candidates.values())


def _object_id_from_ref(value: str) -> int | None:
    if value.isdigit():
        return _valid_id(value)
    if not value.startswith("https://"):
        return None
    path = urlsplit(value).path.rstrip("/")
    match = re.search(r"(?:^|[-:])(\d+)$", path)
    return _valid_id(match.group(1)) if match else None


def resolve_object(state: GroupState, object_ref: str) -> dict[str, Any]:
    return resolve_object_refs(state, (object_ref,))


def resolve_object_refs(
    state: GroupState, object_refs: Iterable[str]
) -> dict[str, Any]:
    """Resolve one unique object across exact, deterministic source aliases."""
    candidates = object_candidates(state)
    matches: dict[int, dict[str, Any]] = {}
    normalized_refs = tuple(
        dict.fromkeys(_normalize_object_ref(value) for value in object_refs)
    )
    if not normalized_refs:
        raise MMFAPIError("validation_failed")
    for object_ref in normalized_refs:
        target_id = _object_id_from_ref(object_ref)
        if target_id is not None:
            ref_matches = [
                item for item in candidates if int(item["id"]) == target_id
            ]
        else:
            folded = object_ref.casefold()
            ref_matches = [
                item
                for item in candidates
                if str(item.get("name", "")).strip().casefold() == folded
            ]
        for item in ref_matches:
            matches[_valid_id(item["id"])] = item
    if not matches:
        raise MMFAPIError("not_found")
    if len(matches) != 1:
        raise MMFAPIError("ambiguous")
    selected = next(iter(matches.values()))
    return {key: selected[key] for key in OBJECT_FIELDS}


def _plain_http_transport(
    auth: AuthSnapshot,
    method: str,
    path: str,
    payload: dict[str, Any] | None,
) -> HTTPResult:
    if not path.startswith("/") or path.startswith("//"):
        raise MMFAPIError("validation_failed")
    data = None
    headers = {
        "Accept": "application/json, text/plain, */*",
        "Cookie": auth.cookie_header,
        "Referer": f"{MMF_ORIGIN}/settings/groups",
        "User-Agent": auth.user_agent,
    }
    if payload is not None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = Request(
        f"{MMF_ORIGIN}{path}", data=data, method=method, headers=headers
    )
    try:
        with urlopen(request, timeout=60) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
            result = HTTPResult(
                response.status,
                response.headers.get("content-type", ""),
                body,
            )
    except HTTPError as exc:
        if exc.code in {401, 403}:
            raise MMFAPIError("auth_required") from exc
        if exc.code == 404:
            raise MMFAPIError("not_found") from exc
        if 400 <= exc.code < 500:
            raise MMFAPIError("validation_failed") from exc
        raise MMFAPIError("unavailable") from exc
    except (OSError, TimeoutError, URLError) as exc:
        raise MMFAPIError("unavailable") from exc
    if len(result.body) > MAX_RESPONSE_BYTES:
        raise MMFAPIError("endpoint_changed")
    return result


def cdp_auth_provider(cdp_url: str = "http://127.0.0.1:9223") -> AuthProvider:
    parsed = urlsplit(cdp_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "::1"}
        or parsed.port is None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise MMFAPIError("validation_failed")

    def snapshot() -> AuthSnapshot:
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as playwright:
                browser = playwright.chromium.connect_over_cdp(cdp_url)
                if not browser.contexts:
                    raise MMFAPIError("auth_required")
                context = browser.contexts[0]
                pages = [
                    page
                    for page in context.pages
                    if urlsplit(page.url).hostname
                    in {"myminifactory.com", "www.myminifactory.com"}
                ]
                if not pages:
                    raise MMFAPIError("auth_required")
                cookies = context.cookies(MMF_ORIGIN)
                user_agent = pages[0].evaluate("() => navigator.userAgent")
        except MMFAPIError:
            raise
        except Exception as exc:
            raise MMFAPIError("auth_required") from exc
        cookie_header = "; ".join(
            f"{cookie['name']}={cookie['value']}" for cookie in cookies
        )
        if not cookie_header or not isinstance(user_agent, str) or not user_agent:
            raise MMFAPIError("auth_required")
        return AuthSnapshot(cookie_header=cookie_header, user_agent=user_agent)

    return snapshot


class MMFAPI:
    """Idempotent high-level operations over the four derived MMF routes."""

    def __init__(
        self,
        *,
        auth_provider: AuthProvider,
        transport: Transport = _plain_http_transport,
    ):
        self.auth_provider = auth_provider
        self.transport = transport

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> HTTPResult:
        result = self.transport(self.auth_provider(), method, path, payload)
        if result.status in {401, 403}:
            raise MMFAPIError("auth_required")
        return result

    def group(self, group_id: int) -> GroupState:
        group_id = _valid_id(group_id)
        result = self._request("GET", f"/settings/groups/{group_id}")
        if result.status != 200 or "html" not in result.content_type.casefold():
            raise MMFAPIError("endpoint_changed")
        return parse_group_state(
            result.body.decode("utf-8", errors="replace"), group_id
        )

    def validate_child(self, parent_group_id: int, child_group_id: int) -> GroupState:
        parent_group_id = _valid_id(parent_group_id)
        child = self.group(child_group_id)
        if child.parent_id != parent_group_id:
            raise MMFAPIError("validation_failed")
        return child

    def ensure_child_group(
        self,
        *,
        parent_group_id: int,
        group_name: str,
    ) -> tuple[GroupState, bool]:
        parent_group_id = _valid_id(parent_group_id)
        group_name = _normalize_group_name(group_name)
        parent = self.group(parent_group_id)
        matches = [
            child
            for child in parent.children
            if str(child.get("name", "")).strip().casefold() == group_name.casefold()
        ]
        if len(matches) > 1:
            raise MMFAPIError("ambiguous")
        if matches:
            child_id = _valid_id(matches[0].get("id"))
            return self.validate_child(parent_group_id, child_id), False
        response = self._request(
            "POST",
            "/group",
            {"name": group_name, "parent": parent_group_id, "type": 0},
        )
        if response.status != 200:
            raise MMFAPIError("endpoint_changed")
        created = response.json()
        if not isinstance(created, dict):
            raise MMFAPIError("endpoint_changed")
        child_id = _valid_id(created.get("id"))
        parent_value = created.get("parent")
        if (
            not isinstance(parent_value, dict)
            or _valid_id(parent_value.get("id")) != parent_group_id
            or str(created.get("name", "")).strip() != group_name
        ):
            raise MMFAPIError("endpoint_changed")
        return self.validate_child(parent_group_id, child_id), True

    def ensure_object(
        self,
        *,
        parent_group_id: int,
        group_id: int,
        object_ref: str | Iterable[str],
        group_state: GroupState | None = None,
    ) -> bool:
        if group_state is None:
            group = self.validate_child(parent_group_id, group_id)
        else:
            group = group_state
            if group.group_id != group_id or group.parent_id != parent_group_id:
                raise MMFAPIError("validation_failed")
        refs = (object_ref,) if isinstance(object_ref, str) else tuple(object_ref)
        selected = resolve_object_refs(group, refs)
        selected_id = _valid_id(selected["id"])
        if any(
            _valid_id(item.get("id")) == selected_id
            for item in group.objects
            if item.get("id") is not None
        ):
            return False
        response = self._request(
            "POST", f"/group/{group.group_id}/objects", {"objects": [selected]}
        )
        if response.status != 200:
            raise MMFAPIError("endpoint_changed")
        value = response.json()
        if not isinstance(value, list) or not any(
            isinstance(item, dict) and item.get("id") == selected_id for item in value
        ):
            raise MMFAPIError("endpoint_changed")
        return True

    @staticmethod
    def _matching_members(
        users: Iterable[dict[str, Any]],
        *,
        email: str | None,
        username: str | None,
    ) -> list[dict[str, Any]]:
        return [
            user
            for user in users
            if (
                email
                and str(user.get("email", "")).strip().casefold() == email.casefold()
            )
            or (
                username
                and str(user.get("username", "")).strip().lstrip("@").casefold()
                == username.casefold()
            )
        ]

    def ensure_member(
        self,
        *,
        parent_group_id: int,
        group_id: int,
        email: str | None,
        username: str | None,
        notify: bool,
    ) -> MemberResult:
        clean_email = _normalize_email(email)
        clean_username = _normalize_username(username)
        if not clean_email and not clean_username:
            raise MMFAPIError("validation_failed")
        group = self.validate_child(parent_group_id, group_id)
        matches = self._matching_members(
            group.users, email=clean_email, username=clean_username
        )
        if len(matches) > 1:
            raise MMFAPIError("ambiguous")
        member_added = False
        if matches:
            member = matches[0]
        else:
            response = self._request(
                "POST",
                f"/group/{group.group_id}/users",
                {
                    "emailList": clean_email or "",
                    "usernameList": clean_username or "",
                },
            )
            if response.status != 200:
                raise MMFAPIError("endpoint_changed")
            value = response.json()
            if not isinstance(value, dict):
                raise MMFAPIError("endpoint_changed")
            if int(value.get("total_failed", 0)) > 0:
                raise MMFAPIError("not_found")
            inserted = _sequence_of_dicts(value.get("users"))
            if inserted:
                member = inserted[0]
                member_added = True
            else:
                refreshed = self.group(group.group_id)
                matches = self._matching_members(
                    refreshed.users, email=clean_email, username=clean_username
                )
                if len(matches) != 1:
                    raise MMFAPIError("endpoint_changed")
                member = matches[0]
        member_id = _valid_id(member.get("id"))
        already_notified = bool(member.get("email_sent"))
        notification_sent = False
        if notify and not already_notified:
            response = self._request(
                "PATCH",
                f"/group/{group.group_id}/notification",
                {
                    "messageUpdate": None,
                    "update": False,
                    "usergroupUserIds": [member_id],
                },
            )
            if response.status != 204:
                raise MMFAPIError("endpoint_changed")
            notification_sent = True
        return MemberResult(
            group_id=group.group_id,
            member_id=member_id,
            member_added=member_added,
            notification_sent=notification_sent,
        )

    def ensure_item(
        self,
        *,
        parent_group_id: int,
        object_ref: str | Iterable[str],
        group_id: int | None = None,
        group_name: str | None = None,
    ) -> ItemResult:
        if group_id is not None:
            group = self.validate_child(parent_group_id, group_id)
            group_created = False
        elif group_name:
            group, group_created = self.ensure_child_group(
                parent_group_id=parent_group_id, group_name=group_name
            )
        else:
            raise MMFAPIError("validation_failed")
        object_added = self.ensure_object(
            parent_group_id=parent_group_id,
            group_id=group.group_id,
            object_ref=object_ref,
            group_state=group,
        )
        return ItemResult(
            group_id=group.group_id,
            group_created=group_created,
            object_added=object_added,
        )
