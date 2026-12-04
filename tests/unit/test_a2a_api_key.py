"""The A2A routes accept a non-bot caller only with the API key of the agent in the path.

Agent bots are checked against that agent by EvoAuthMiddleware and skip this.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException, Request

from src.api import a2a_routes, session_routes
from src.services.agent_service import AgentValidationError

AGENT_ID = uuid.uuid4()
AGENT_KEY = "key-of-this-agent"


def _request(body: bytes = b"{}", is_agent_bot: bool = False) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": f"/api/v1/a2a/{AGENT_ID}",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
        "state": {"user_context": {"is_agent_bot": is_agent_bot, "user_id": "u-1"}},
    }
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


def _db_with_agent_key(stored_key: str | None) -> MagicMock:
    """Session whose agent lookup by id returns an agent holding stored_key."""
    db = MagicMock()
    agent = SimpleNamespace(id=AGENT_ID, name="agent", config={"api_key": stored_key} if stored_key else {})
    db.query.return_value.filter.return_value.first.return_value = agent
    return db


def _allow():
    return SimpleNamespace(validate_permission=AsyncMock(return_value=None))


def _send(x_api_key, db, is_agent_bot=False, permissions=None):
    # Version 1.0 makes an admitted request stop right after the auth checks.
    body = json.dumps({"jsonrpc": "1.0", "id": "r-1", "method": "message/send"}).encode()
    agent = SimpleNamespace(id=AGENT_ID, name="agent", description=None, config={})
    with patch.object(a2a_routes, "get_agent", new=AsyncMock(return_value=agent)), \
         patch.object(a2a_routes, "permission_service", return_value=permissions or _allow()):
        return asyncio.run(
            a2a_routes.process_a2a_message(
                agent_id=AGENT_ID,
                request=_request(body, is_agent_bot),
                x_api_key=x_api_key,
                db=db,
            )
        )


def _jsonrpc(response) -> dict:
    body = json.loads(response.body)
    assert set(body) == {"jsonrpc", "id", "error"}
    return body


class TestMessageEndpoint:
    def test_missing_key_is_401(self) -> None:
        response = _send(None, _db_with_agent_key(AGENT_KEY))
        assert response.status_code == 401
        assert _jsonrpc(response)["error"]["message"] == "API key not provided"

    def test_wrong_key_is_401(self) -> None:
        response = _send("not-a-key", _db_with_agent_key(AGENT_KEY))
        assert response.status_code == 401
        assert _jsonrpc(response)["error"]["message"] == "Invalid API key"

    def test_own_key_is_admitted(self) -> None:
        db = _db_with_agent_key(AGENT_KEY)
        with patch.object(
            a2a_routes, "validate_agent_api_key", new=AsyncMock(wraps=a2a_routes.validate_agent_api_key)
        ) as validate:
            response = _send(AGENT_KEY, db)
        assert response.status_code == 400
        assert _jsonrpc(response)["error"]["message"] == "Invalid JSON-RPC version"
        validate.assert_awaited_once_with(db, AGENT_ID, AGENT_KEY)

    def test_agent_bot_needs_no_key(self) -> None:
        response = _send(None, _db_with_agent_key(AGENT_KEY), is_agent_bot=True)
        assert response.status_code == 400

    def test_validation_infra_error_is_503(self) -> None:
        with patch.object(
            a2a_routes, "validate_agent_api_key", new=AsyncMock(side_effect=AgentValidationError("db down"))
        ):
            response = _send(AGENT_KEY, MagicMock())
        assert response.status_code == 503
        assert _jsonrpc(response)["error"]["code"] == -32603

    def test_permission_refusal_is_a_jsonrpc_error(self) -> None:
        detail = {"error": "Insufficient permissions", "code": "ERR_FORBIDDEN", "message": "Not allowed here"}
        deny = SimpleNamespace(
            validate_permission=AsyncMock(side_effect=HTTPException(status_code=403, detail=detail))
        )
        response = _send(AGENT_KEY, _db_with_agent_key(AGENT_KEY), permissions=deny)
        assert response.status_code == 403
        body = _jsonrpc(response)
        # Refused before the body is read, so the request id is not known.
        assert body["id"] is None
        assert body["error"]["code"] == -32600
        assert body["error"]["message"] == "Not allowed here"
        assert body["error"]["data"] == detail


class TestSessionRoutes:
    def _routes(self, x_api_key, db):
        request = _request()
        with patch.object(a2a_routes, "get_agent", new=AsyncMock(return_value=None)):
            return [
                asyncio.run(a2a_routes.list_agent_sessions(
                    agent_id=AGENT_ID, external_id="e", request=request, x_api_key=x_api_key, _=None, db=db)),
                asyncio.run(a2a_routes.get_session_history(
                    agent_id=AGENT_ID, session_id="s", request=_request(), x_api_key=x_api_key, _=None, db=db)),
                asyncio.run(a2a_routes.get_conversation_history(
                    agent_id=AGENT_ID, request=_request(), x_api_key=x_api_key, _=None, db=db)),
            ]

    def test_missing_or_foreign_key_is_401(self) -> None:
        for key in (None, "not-a-key"):
            for response in self._routes(key, _db_with_agent_key(AGENT_KEY)):
                assert response.status_code == 401

    def test_own_key_is_admitted(self) -> None:
        db = _db_with_agent_key(AGENT_KEY)
        with patch.object(
            a2a_routes, "validate_agent_api_key", new=AsyncMock(wraps=a2a_routes.validate_agent_api_key)
        ) as validate:
            responses = self._routes(AGENT_KEY, db)
        for response in responses:
            assert response.status_code != 401
        assert all(call.args == (db, AGENT_ID, AGENT_KEY) for call in validate.await_args_list)
        assert validate.await_count == 3


class TestSessionSyncRoutes:
    """The sync routes called verify_api_key with a stale signature and failed with TypeError."""

    def _delete(self, session_id, x_api_key, db):
        with patch.object(session_routes, "delete_session", new=AsyncMock(return_value=None)):
            return asyncio.run(session_routes.delete_session_sync(
                session_id=session_id, request=_request(), x_api_key=x_api_key, db=db))

    def test_missing_key_is_401(self) -> None:
        response = self._delete(f"display_{AGENT_ID}", None, _db_with_agent_key(AGENT_KEY))
        assert response.status_code == 401

    def test_malformed_session_id_is_401(self) -> None:
        response = self._delete("no-agent-here", AGENT_KEY, _db_with_agent_key(AGENT_KEY))
        assert response.status_code == 401

    def test_own_key_passes_the_check(self) -> None:
        db = _db_with_agent_key(AGENT_KEY)
        with patch.object(
            a2a_routes, "validate_agent_api_key", new=AsyncMock(wraps=a2a_routes.validate_agent_api_key)
        ) as validate:
            response = self._delete(f"display_{AGENT_ID}", AGENT_KEY, db)
        assert response.status_code == 204
        assert str(validate.await_args.args[1]) == str(AGENT_ID)
