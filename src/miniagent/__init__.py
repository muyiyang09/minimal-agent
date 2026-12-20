from .agent import Agent, AgentConfig, AgentResult
from .llm import LLMError, LLMOutput, Message, OpenAICompatibleLLM, ToolCall
from .session import Session, SessionStore
from .tools.base import Tool, ToolContext, ToolError, ToolRegistry
from .tools.calculator import calculator_tool
from .tools.search import search_tool
from .tools.todo import todo_tool
from .tools.weather import weather_tool

__all__ = [
    "Agent", "AgentConfig", "AgentResult",
    "LLMError", "LLMOutput", "Message", "OpenAICompatibleLLM", "ToolCall",
    "Session", "SessionStore",
    "Tool", "ToolContext", "ToolError", "ToolRegistry",
    "calculator_tool", "search_tool", "todo_tool", "weather_tool",
]


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for tool in (calculator_tool, search_tool, todo_tool, weather_tool):
        registry.register(tool)
    return registry
