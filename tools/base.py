"""
Unified tool protocol for the DriveARM reasoning framework.

Every tool inherits from BaseTool and returns a ToolResult. ToolRegistry
manages discovery and dispatch.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ToolResult:
    """Structured output returned by any tool invocation."""

    evidence_type: str
    structured_data: Dict[str, Any] = field(default_factory=dict)
    text_summary: str = ""
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ToolResult":
        return cls(**d)


class BaseTool(ABC):
    """Abstract base class for all DriveARM tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short unique name used in tool-call JSON, e.g. 'read_memory'."""

    @property
    @abstractmethod
    def evidence_type(self) -> str:
        """Category of evidence returned by this tool (e.g. 'memory', 'working_memory')."""

    @property
    @abstractmethod
    def info(self) -> Dict[str, Any]:
        """Canonical function-call schema describing this tool."""

    @abstractmethod
    def __call__(
        self,
        sample_token: str,
        question: str = "",
        context: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """Execute the tool and return a ToolResult."""

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r}>"


class ToolRegistry:
    """Register, look-up, and dispatch tool calls."""

    def __init__(self) -> None:
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool '{name}'. Registered: {list(self._tools)}")
        return self._tools[name]

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def list_infos(self) -> List[Dict[str, Any]]:
        """Return all tool schemas (for prompt construction)."""
        return [t.info for t in self._tools.values()]

    def by_evidence_type(self, etype: str) -> List[BaseTool]:
        return [t for t in self._tools.values() if t.evidence_type == etype]

    def call(
        self,
        name: str,
        sample_token: str,
        question: str = "",
        context: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        tool = self.get(name)
        return tool(sample_token, question, context)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        return f"<ToolRegistry tools={self.list_tools()}>"
