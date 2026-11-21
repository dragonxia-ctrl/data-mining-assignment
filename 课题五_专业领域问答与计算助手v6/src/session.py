# -*- coding: utf-8 -*-
"""多轮会话：把“缺参数追问”之后的补充参数合并回原问题。

会话状态只保存 `pending_context`：
- 当上一轮返回 `needs_clarification` 时，把其中的目标/公式/已有参数带到下一轮；
- 下一轮是正常回答时清空上下文，避免污染后续问题。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .agent import Agent


@dataclass
class Turn:
    """一轮对话记录（用户或助手）。"""
    role: str
    text: str
    response_type: str = ""
    formula_id: Optional[str] = None


@dataclass
class Session:
    """多轮会话封装；每次 `ask` 都调用同一个 Agent。"""
    agent: Agent
    context: Optional[Dict[str, Any]] = None
    history: List[Turn] = field(default_factory=list)

    def ask(self, text: str) -> Dict[str, Any]:
        """发送一轮用户输入，返回回答；自动维护 pending_context。"""
        response = self.agent.run(text, context=self.context)
        self.history.append(Turn("user", text))
        self.history.append(Turn("assistant", response.get("text", ""),
                                 response.get("response_type", ""), response.get("formula_id")))

        # 只有“缺参数追问”才把上下文带到下一轮。
        if response.get("response_type") == "needs_clarification":
            self.context = response.get("pending_context")
        else:
            self.context = None
        response["session_turns"] = len(self.history)
        return response

    def reset(self) -> None:
        """清空上下文与历史（CLI `/reset`）。"""
        self.context = None
        self.history.clear()
