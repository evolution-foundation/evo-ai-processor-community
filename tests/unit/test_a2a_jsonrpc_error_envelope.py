"""Every error answered by POST /a2a/{agent_id} carries a top-level JSON-RPC 2.0 frame.

The HTTP status of each branch is part of the contract: clients decide on it and
do not read the error body, so these tests pin status and envelope together.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, Request

from src.api import a2a_routes


def _request(body: bytes) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/a2a/agent",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
        "state": {"user_context": {"is_agent_bot": True}},
    }
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


def _body(response) -> dict:
    return json.loads(response.body)


def _assert_jsonrpc_error(response, status_code: int, rpc_code: int, request_id) -> dict:
    assert response.status_code == status_code
    body = _body(response)
    assert set(body) == {"jsonrpc", "id", "error"}
    assert body["jsonrpc"] == "2.0"
    assert body["id"] == request_id
    assert body["error"]["code"] == rpc_code
    assert isinstance(body["error"]["message"], str)
    return body


def _dispatch(body: bytes, agent=None):
    """Run the POST /a2a/{agent_id} dispatcher with the agent lookup stubbed."""
    agent_id = uuid.uuid4()
    allow = SimpleNamespace(validate_permission=AsyncMock(return_value=None))
    with patch.object(a2a_routes, "get_agent", new=AsyncMock(return_value=agent)), \
         patch.object(a2a_routes, "permission_service", return_value=allow):
        return asyncio.run(
            a2a_routes.process_a2a_message(
                agent_id=agent_id,
                request=_request(body),
                x_api_key=None,
                db=None,
            )
        )


def _agent(config: dict | None = None):
    return SimpleNamespace(id=uuid.uuid4(), name="agent", description=None, config=config or {})


class TestDispatcherErrors:
    def test_agent_not_found_returns_envelope_with_request_id(self) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": "req-1", "method": "tasks/get"}).encode()
        response = _dispatch(body, agent=None)
        _assert_jsonrpc_error(response, 404, -32001, "req-1")

    def test_external_sharing_refusal_returns_envelope(self) -> None:
        agent = _agent({"external_sharing": {"enabled": True, "publish_state": "draft"}})
        body = json.dumps({"jsonrpc": "2.0", "id": "req-2", "method": "tasks/get"}).encode()
        response = _dispatch(body, agent=agent)
        body_out = _assert_jsonrpc_error(response, 403, -32600, "req-2")
        assert "not published" in body_out["error"]["message"]
        assert body_out["error"]["data"]["error"] == "AGENT_NOT_PUBLISHED"

    def test_invalid_jsonrpc_version_returns_envelope(self) -> None:
        body = json.dumps({"jsonrpc": "1.0", "id": 7, "method": "tasks/get"}).encode()
        response = _dispatch(body, agent=_agent())
        _assert_jsonrpc_error(response, 400, -32600, 7)

    def test_unknown_method_returns_envelope_with_method_data(self) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": "req-3", "method": "nope/nope"}).encode()
        response = _dispatch(body, agent=_agent())
        body_out = _assert_jsonrpc_error(response, 400, -32601, "req-3")
        assert body_out["error"]["data"]["method"] == "nope/nope"
        assert "tasks/get" in body_out["error"]["data"]["supported_methods"]

    def test_unparseable_body_returns_parse_error_with_null_id(self) -> None:
        response = _dispatch(b"{not json", agent=_agent())
        _assert_jsonrpc_error(response, 400, -32700, None)

    def test_non_object_body_returns_internal_error_envelope(self) -> None:
        body = json.dumps([{"jsonrpc": "2.0", "id": 1}]).encode()
        response = _dispatch(body, agent=_agent())
        _assert_jsonrpc_error(response, 500, -32603, None)

    def test_handler_exception_returns_internal_error_envelope(self) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": "req-4", "method": "tasks/get", "params": {"taskId": "t"}}).encode()
        with patch.object(
            a2a_routes, "handle_tasks_get", new=AsyncMock(side_effect=RuntimeError("boom"))
        ):
            response = _dispatch(body, agent=_agent())
        body_out = _assert_jsonrpc_error(response, 500, -32603, "req-4")
        assert body_out["error"]["data"]["error"] == "boom"

    def test_handler_exception_text_is_redacted(self) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": "req-5", "method": "tasks/get", "params": {"taskId": "t"}}).encode()
        leak = RuntimeError("GET https://api.example.com/v1?key=AIzaSyA-secret-value failed")
        with patch.object(a2a_routes, "handle_tasks_get", new=AsyncMock(side_effect=leak)):
            response = _dispatch(body, agent=_agent())
        body_out = _assert_jsonrpc_error(response, 500, -32603, "req-5")
        assert "AIzaSyA-secret-value" not in body_out["error"]["data"]["error"]


class TestRequestId:
    def _method_not_found(self, raw_id: str):
        body = ('{"jsonrpc": "2.0", "method": "nope", "id": ' + raw_id + "}").encode()
        return _dispatch(body, agent=_agent())

    def test_invalid_ids_are_answered_with_null(self) -> None:
        for raw_id in ("NaN", "Infinity", "true", '{"a": 1}', "[1]"):
            _assert_jsonrpc_error(self._method_not_found(raw_id), 400, -32601, None)

    def test_valid_ids_are_echoed(self) -> None:
        for raw_id, expected in (('"r-1"', "r-1"), ("7", 7), ("1.5", 1.5), ("null", None)):
            _assert_jsonrpc_error(self._method_not_found(raw_id), 400, -32601, expected)


class TestTasksGetErrors:
    def _call(self, params, request_id="req-get"):
        return asyncio.run(
            a2a_routes.handle_tasks_get(
                agent_id=uuid.uuid4(),
                params=params,
                request_id=request_id,
                request=_request(b"{}"),
                db=None,
            )
        )

    def test_missing_task_id_returns_400_envelope(self) -> None:
        response = self._call({})
        body = _assert_jsonrpc_error(response, 400, -32602, "req-get")
        assert body["error"]["data"]["missing"] == "taskId"

    def test_malformed_params_return_500_envelope(self) -> None:
        response = self._call(None)
        _assert_jsonrpc_error(response, 500, -32603, "req-get")


class TestOtherMethodErrors:
    """These branches already answer with the envelope; pinned so they stay that way."""

    @staticmethod
    def _call(handler, params, request_id="req-m"):
        return asyncio.run(
            handler(
                agent_id=uuid.uuid4(),
                params=params,
                request_id=request_id,
                request=_request(b"{}"),
                db=None,
            )
        )

    def test_tasks_cancel_missing_task_id(self) -> None:
        response = self._call(a2a_routes.handle_tasks_cancel, {})
        _assert_jsonrpc_error(response, 200, -32602, "req-m")

    def test_push_config_set_missing_task_id(self) -> None:
        response = self._call(a2a_routes.handle_tasks_push_notification_config_set, {})
        _assert_jsonrpc_error(response, 200, -32602, "req-m")

    def test_push_config_get_unknown_task(self) -> None:
        response = self._call(
            a2a_routes.handle_tasks_push_notification_config_get, {"taskId": "missing-task"}
        )
        _assert_jsonrpc_error(response, 200, -32001, "req-m")

    def test_resubscribe_missing_task_id(self) -> None:
        response = self._call(a2a_routes.handle_tasks_resubscribe, {})
        _assert_jsonrpc_error(response, 200, -32602, "req-m")

    def test_authenticated_extended_card_agent_not_found(self) -> None:
        with patch.object(a2a_routes, "get_agent", new=AsyncMock(return_value=None)):
            response = self._call(a2a_routes.handle_agent_authenticated_extended_card, {})
        _assert_jsonrpc_error(response, 200, -32001, "req-m")


class TestOpenApiDescribesEnvelope:
    def test_post_responses_reference_jsonrpc_error_schema(self) -> None:
        app = FastAPI()
        app.include_router(a2a_routes.router)
        schema = app.openapi()

        responses = schema["paths"]["/a2a/{agent_id}"]["post"]["responses"]
        for status_code in ("400", "401", "403", "404", "500"):
            ref = responses[status_code]["content"]["application/json"]["schema"]["$ref"]
            assert ref.endswith("/JSONRPCErrorResponse")

        component = schema["components"]["schemas"]["JSONRPCErrorResponse"]
        assert set(component["required"]) == {"jsonrpc", "id", "error"}
        assert "error" in component["properties"]
        assert "success" not in component["properties"]
