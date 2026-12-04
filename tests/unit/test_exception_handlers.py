"""Unit tests for ``generic_exception_handler``.

Unhandled exceptions return the standardized error envelope with a fixed
message. Internal class names and exception text stay out of production
bodies: ``details.error_class`` is attached only when ``settings.DEBUG`` is on.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.exceptions import HTTPException
from fastapi.testclient import TestClient

from src.config.settings import settings
from src.core.exception_handlers import (
    generic_exception_handler,
    http_exception_handler,
)


def _app() -> FastAPI:
    app = FastAPI()

    @app.get("/boom")
    async def boom():
        raise RuntimeError("kaboom")

    @app.get("/teapot")
    async def teapot():
        raise HTTPException(status_code=418, detail="teapot")

    @app.get("/typed/{n}")
    async def typed(n: int):
        return {"n": n}

    # Same registration as src/main.py.
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(Exception, generic_exception_handler)
    return app


@pytest.fixture
def _no_debug(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "DEBUG", False)
    yield


@pytest.fixture
def _debug(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "DEBUG", True)
    yield


class TestGenericExceptionHandler:
    def test_production_response_omits_error_class_and_message(self, _no_debug) -> None:
        client = TestClient(_app(), raise_server_exceptions=False)

        response = client.get("/boom")

        assert response.status_code == 500
        assert response.headers["content-type"].startswith("application/json")
        body = response.json()
        assert body["success"] is False
        assert body["error"]["code"] == "INTERNAL_ERROR"
        assert body["error"]["message"] == (
            "An internal error occurred while processing the request."
        )
        # No information disclosure: class name and exception text MUST NOT leak.
        assert body["error"].get("details") is None
        assert "kaboom" not in response.text

    def test_debug_response_includes_qualified_error_class(self, _debug) -> None:
        client = TestClient(_app(), raise_server_exceptions=False)

        response = client.get("/boom")

        assert response.status_code == 500
        body = response.json()
        # Builtins keep their short name; anything else gets `module.Class`.
        assert body["error"]["details"]["error_class"] == "RuntimeError"


class TestHandledExceptionsUnchanged:
    def test_http_exception_keeps_its_status_and_envelope(self, _no_debug) -> None:
        client = TestClient(_app(), raise_server_exceptions=False)

        response = client.get("/teapot")

        assert response.status_code == 418
        assert response.json()["error"]["message"] == "teapot"

    def test_validation_error_stays_422_with_fastapi_body(self, _no_debug) -> None:
        client = TestClient(_app(), raise_server_exceptions=False)

        response = client.get("/typed/abc")

        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["path", "n"]
