import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.api.chat_routes import websocket_live_chat


def _websocket(receive_error):
    websocket = MagicMock()
    websocket.accept = AsyncMock()
    websocket.receive_json = AsyncMock(side_effect=receive_error)
    websocket.close = AsyncMock(side_effect=asyncio.CancelledError())
    return websocket


@pytest.mark.parametrize(
    "receive_error",
    [json.JSONDecodeError("bad json", "{", 0), ValueError("bad auth frame")],
    ids=["json-decode-error", "generic-error"],
)
def test_cancellation_while_closing_rejected_live_socket_propagates(receive_error):
    websocket = _websocket(receive_error)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            websocket_live_chat(websocket, "agent", "user", "session", db=MagicMock())
        )
