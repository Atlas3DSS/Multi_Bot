import html
import json
import unittest

from mmf_worker.mmf_api import (
    AuthSnapshot,
    HTTPResult,
    MMFAPI,
    MMFAPIError,
    parse_group_state,
    resolve_object,
    resolve_object_refs,
)


AUTH = AuthSnapshot("session=test", "Test Browser")
OBJECT = {
    "id": 817326,
    "name": "Exact Test Object",
    "price": "0.00",
    "visibility": 0,
    "date_added": {
        "date": "2026-08-13 00:00:00.000000",
        "timezone_type": 3,
        "timezone": "UTC",
    },
}


def state_html(group, available_objects=None):
    page = {
        "props": {
            "group": group,
            "availableObjects": available_objects or [],
        }
    }
    return '<div id="app" data-page="{}"></div>'.format(
        html.escape(json.dumps(page), quote=True)
    )


def html_result(group, available_objects=None):
    return HTTPResult(
        200,
        "text/html; charset=UTF-8",
        state_html(group, available_objects).encode(),
    )


class ScriptedTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, auth, method, path, payload):
        self.requests.append((auth, method, path, payload))
        if not self.responses:
            raise AssertionError(f"unexpected request: {method} {path}")
        return self.responses.pop(0)


class MMFParserTests(unittest.TestCase):
    def test_group_and_object_parse_from_embedded_json(self):
        group = {
            "id": 109387,
            "name": "Test_Item_1",
            "parent": {"id": 40725, "name": "Giveaway"},
            "childrens": [],
            "objects": [],
            "users": [],
            "type_number": 0,
        }
        state = parse_group_state(state_html(group, [OBJECT]), 109387)
        self.assertEqual(state.parent_id, 40725)
        self.assertEqual(resolve_object(state, "Exact Test Object")["id"], 817326)
        self.assertEqual(resolve_object(state, "817326")["name"], "Exact Test Object")
        self.assertEqual(
            resolve_object_refs(state, ("Exact Test Object.zip", "Exact Test Object"))[
                "id"
            ],
            817326,
        )

    def test_missing_or_ambiguous_object_fails_closed(self):
        group = {
            "id": 1,
            "name": "g",
            "parent": {"id": 2},
            "childrens": [],
            "objects": [],
            "users": [],
        }
        state = parse_group_state(state_html(group, [OBJECT, {**OBJECT, "id": 9}]), 1)
        with self.assertRaisesRegex(MMFAPIError, "ambiguous"):
            resolve_object(state, "Exact Test Object")
        with self.assertRaisesRegex(MMFAPIError, "not_found"):
            resolve_object(state, "Missing")


class MMFAPITests(unittest.TestCase):
    def api(self, responses):
        transport = ScriptedTransport(responses)
        return MMFAPI(auth_provider=lambda: AUTH, transport=transport), transport

    def test_create_group_and_share_object(self):
        parent = {
            "id": 40725,
            "name": "Giveaway",
            "parent": None,
            "childrens": [],
            "objects": [],
            "users": [],
        }
        child = {
            "id": 109387,
            "name": "Test_Item_1",
            "parent": {"id": 40725, "name": "Giveaway"},
            "childrens": [],
            "objects": [],
            "users": [],
        }
        created = {**child, "type_number": 0, "products": []}
        api, transport = self.api(
            [
                html_result(parent),
                HTTPResult(200, "application/json", json.dumps(created).encode()),
                html_result(child, [OBJECT]),
                HTTPResult(200, "application/json", json.dumps([OBJECT]).encode()),
            ]
        )
        result = api.ensure_item(
            parent_group_id=40725,
            group_name="Test_Item_1",
            object_ref="Exact Test Object",
        )
        self.assertTrue(result.group_created)
        self.assertTrue(result.object_added)
        self.assertEqual(result.group_id, 109387)
        self.assertIn(
            (AUTH, "POST", "/group", {"name": "Test_Item_1", "parent": 40725, "type": 0}),
            transport.requests,
        )
        self.assertEqual(transport.requests[-1][3], {"objects": [OBJECT]})

    def test_existing_child_and_object_are_idempotent(self):
        parent = {
            "id": 40725,
            "name": "Giveaway",
            "parent": None,
            "childrens": [{"id": 40727, "name": "Existing Item"}],
            "objects": [],
            "users": [],
        }
        child = {
            "id": 40727,
            "name": "Existing Item",
            "parent": {"id": 40725},
            "childrens": [],
            "objects": [OBJECT],
            "users": [],
        }
        api, transport = self.api(
            [html_result(parent), html_result(child, [OBJECT])]
        )
        result = api.ensure_item(
            parent_group_id=40725,
            group_name="Existing Item",
            object_ref="Exact Test Object",
        )
        self.assertFalse(result.group_created)
        self.assertFalse(result.object_added)
        self.assertFalse(any(request[1] == "POST" for request in transport.requests))

    def test_add_member_then_send_notification(self):
        child = {
            "id": 40727,
            "name": "Existing Item",
            "parent": {"id": 40725},
            "childrens": [],
            "objects": [],
            "users": [],
        }
        member = {"id": 36919980, "email": "test@example.com", "email_sent": False}
        add_response = {
            "total_failed": 0,
            "total_inserted": 1,
            "total_processed": 1,
            "total_skipted": 0,
            "users": [member],
        }
        api, transport = self.api(
            [
                html_result(child),
                HTTPResult(200, "application/json", json.dumps(add_response).encode()),
                HTTPResult(204, "", b""),
            ]
        )
        result = api.ensure_member(
            parent_group_id=40725,
            group_id=40727,
            email="TEST@example.com",
            username=None,
            notify=True,
        )
        self.assertTrue(result.member_added)
        self.assertTrue(result.notification_sent)
        self.assertEqual(
            transport.requests[-1][3],
            {"messageUpdate": None, "update": False, "usergroupUserIds": [36919980]},
        )

    def test_existing_notified_member_is_a_noop(self):
        member = {"id": 99, "email": "test@example.com", "email_sent": True}
        child = {
            "id": 40727,
            "name": "Existing Item",
            "parent": {"id": 40725},
            "childrens": [],
            "objects": [],
            "users": [member],
        }
        api, transport = self.api([html_result(child)])
        result = api.ensure_member(
            parent_group_id=40725,
            group_id=40727,
            email="test@example.com",
            username=None,
            notify=True,
        )
        self.assertFalse(result.member_added)
        self.assertFalse(result.notification_sent)
        self.assertEqual(len(transport.requests), 1)

    def test_main_container_can_never_receive_a_member(self):
        main = {
            "id": 40725,
            "name": "Giveaway",
            "parent": None,
            "childrens": [],
            "objects": [],
            "users": [],
        }
        api, transport = self.api([html_result(main)])
        with self.assertRaisesRegex(MMFAPIError, "validation_failed"):
            api.ensure_member(
                parent_group_id=40725,
                group_id=40725,
                email="test@example.com",
                username=None,
                notify=True,
            )
        self.assertEqual(len(transport.requests), 1)
        self.assertEqual(transport.requests[0][1], "GET")

    def test_parent_mismatch_fails_before_mutation(self):
        child = {
            "id": 40727,
            "name": "Existing Item",
            "parent": {"id": 999},
            "childrens": [],
            "objects": [],
            "users": [],
        }
        api, transport = self.api([html_result(child)])
        with self.assertRaisesRegex(MMFAPIError, "validation_failed"):
            api.ensure_item(
                parent_group_id=40725,
                group_id=40727,
                object_ref="Exact Test Object",
            )
        self.assertEqual(len(transport.requests), 1)


if __name__ == "__main__":
    unittest.main()
