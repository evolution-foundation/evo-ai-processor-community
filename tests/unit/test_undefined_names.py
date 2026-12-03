"""Names that the code reads but never defines.

Both paths were reached by no test, so a NameError sat there unseen: the stdio
MCP branch of mcp_context, and the contact-info log line of the agent builder,
which turned every agent without the placeholder into an error log with a
traceback.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.adk import mcp_context
from src.services.adk.agents import llm_agent_builder
from src.services.adk.agents.llm_agent_builder import LlmAgentBuilder


@pytest.mark.asyncio
async def test_stdio_mcp_config_opens_without_name_error():
    toolset = MagicMock()
    toolset.get_tools = AsyncMock(return_value=["tool"])
    toolset.close = AsyncMock()
    server_cfg = {"command": "echo", "args": ["hi"], "env": {"TOKEN": "x"}}

    with patch.object(mcp_context, "MCPToolset", return_value=toolset) as cls:
        async with mcp_context.mcp_context(server_cfg) as tools:
            assert tools == ["tool"]

    params = cls.call_args.kwargs["connection_params"]
    assert type(params).__name__ == "StdioServerParameters"
    assert params.command == "echo"
    assert params.args == ["hi"]
    assert params.env == {"TOKEN": "x"}


@pytest.mark.asyncio
async def test_agent_without_system_data_placeholder_logs_no_error():
    builder = LlmAgentBuilder(db=MagicMock())
    builder.tool_builder.build_tools = MagicMock(return_value=[])
    agent = SimpleNamespace(
        id="00000000-0000-0000-0000-000000000001",
        name="agent_without_placeholder",
        model="openai/gpt-4o",
        instruction="Instruction with no placeholder at all.",
        description="",
        goal=None,
        role=None,
        config={},
        _integrations=[],
    )

    with patch.object(llm_agent_builder, "get_api_key", AsyncMock(return_value=(None, None))), \
         patch.object(llm_agent_builder, "logger") as log:
        llm_agent, _ = await builder._create_llm_agent(agent)
        ctx = SimpleNamespace(
            state={},
            agent=SimpleNamespace(instruction=agent.instruction),
        )
        await llm_agent.before_agent_callback(ctx)

    errors = [c.args[0] for c in log.error.call_args_list]
    assert not any("Error trying to update agent instruction" in e for e in errors), errors
