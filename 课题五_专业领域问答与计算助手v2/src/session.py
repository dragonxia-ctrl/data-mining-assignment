# -*- coding: utf-8 -*-
"""多轮会话：把“缺参数追问”之后的补充参数合并回原问题。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .agent import Agent


@dataclass
class Turn:
    role: str
    text: str
    response_type: str = ""
    formula_id: Optional[str] = None


@dataclass
class Session:
    agent: Agent
    context: Optional[Dict[str, Any]] = None
    history: List[Turn] = field(default_factory=list)

    def ask(self, text: str) -> Dict[str, Any]:
        response = self.agent.run(text, context=self.context)
        self.history.append(Turn("user", text))
        self.history.append(Turn("assistant", response.get("text", ""),
                                 response.get("response_type", ""), response.get("formula_id")))
        if response.get("response_type") == "needs_clarification":
            self.context = response.get("pending_context")
        else:
            self.context = None
        response["session_turns"] = len(self.history)
        return response

    def reset(self) -> None:
        self.context = None
        self.history.clear()

    def summary(self) -> Dict[str, Any]:
        return {
            "turns": len(self.history),
            "pending": bool(self.context),
            "formula_id": (self.context or {}).get("formula_id"),
        }
