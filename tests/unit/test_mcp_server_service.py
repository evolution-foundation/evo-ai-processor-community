import uuid
from unittest.mock import MagicMock

from src.models.models import MCPServer as MCPServerModel
from src.services import mcp_server_service


def test_get_mcp_server_queries_orm_model_and_returns_row():
    row = MagicMock(name="mcp_server_row")
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = row

    result = mcp_server_service.get_mcp_server(db, uuid.uuid4())

    assert result is row
    db.query.assert_called_once_with(MCPServerModel)
