# -*- coding: utf-8 -*-
"""可选 LLM 客户端：Anthropic 兼容 / OpenAI 兼容；只读环境变量，不保存密钥。

本文件只服务于评测中的“通用大模型”基线（closed-book 与 RAG 两种），不参与
主系统的检索、计算、页码或拒答。任何 LLM 输出都不会进入最终答案。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import requests

from .config import (
    LLM_API_KEY, LLM_BASE_URL, LLM_MAX_RETRIES, LLM_MAX_TOKENS, LLM_MODEL,
    LLM_PROVIDER, LLM_TEMPERATURE, LLM_TIMEOUT, LOG_DIR,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class LLMResponse:
    ok: bool
    text: str = ""
    error: str = ""
    model: str = ""
    latency_ms: float = 0.0
    usage: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok, "text": self.text, "error": self.error, "model": self.model,
            "latency_ms": self.latency_ms, "usage": self.usage,
        }


class LLMClient:
    def __init__(self, base_url: str = "", api_key: str = "", model: str = "",
                 provider: str = "", timeout: float = 0, max_retries: int = -1,
                 log_path: Path | None = None):
        self.base_url = (base_url or LLM_BASE_URL).rstrip("/")
        self.api_key = api_key or LLM_API_KEY
        self.model = model or LLM_MODEL
        self.provider = (provider or LLM_PROVIDER).lower()
        self.timeout = timeout or LLM_TIMEOUT
        self.max_retries = LLM_MAX_RETRIES if max_retries < 0 else max_retries
        self.log_path = Path(log_path or (LOG_DIR / "llm_calls.jsonl"))

    def available(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def _is_anthropic(self) -> bool:
        return ("anthropic" in self.provider or "anthropic" in self.base_url.lower()
                or self.base_url.rstrip("/").endswith("/v1/messages"))

    def chat(self, system: str, user: str, max_tokens: int = 0,
             temperature: Optional[float] = None, json_mode: bool = False) -> LLMResponse:
        if not self.available():
            return LLMResponse(False, error="LLM 未配置（缺少 base_url/api_key/model）")
        started = time.perf_counter()
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                if self._is_anthropic():
                    response = self._anthropic(system, user, max_tokens or LLM_MAX_TOKENS,
                                               temperature, json_mode)
                else:
                    response = self._openai(system, user, max_tokens or LLM_MAX_TOKENS,
                                            temperature, json_mode)
                response.latency_ms = round((time.perf_counter() - started) * 1000, 3)
                self._log(system, user, response)
                if response.ok:
                    return response
                last_error = response.error
                if not _retryable(response.error):
                    return response
            except requests.Timeout:
                last_error = f"timeout after {self.timeout}s"
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < self.max_retries:
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
        response = LLMResponse(False, error=last_error or "未知 LLM 错误",
                               model=self.model,
                               latency_ms=round((time.perf_counter() - started) * 1000, 3))
        self._log(system, user, response)
        return response

    def _anthropic(self, system: str, user: str, max_tokens: int,
                   temperature: Optional[float], json_mode: bool) -> LLMResponse:
        url = self.base_url
        if not url.endswith("/messages"):
            url = url + "/v1/messages"
        headers = {
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": self.api_key,
            "authorization": "Bearer " + self.api_key,
        }
        body = {
            "model": self.model, "max_tokens": max_tokens,
            "temperature": LLM_TEMPERATURE if temperature is None else temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if json_mode:
            # Anthropic 兼容接口不保证支持 response_format；用提示约束并在解析端容错。
            body["system"] = system + "\n只输出一个 JSON 对象，不要输出 Markdown 代码围栏或额外解释。"
        r = requests.post(url, headers=headers, json=body, timeout=self.timeout)
        if r.status_code >= 400:
            return LLMResponse(False, error=f"HTTP {r.status_code}: {r.text[:500]}", model=self.model)
        data = r.json()
        blocks = data.get("content") or []
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        return LLMResponse(True, text="\n".join(t for t in texts if t).strip(),
                           model=str(data.get("model") or self.model),
                           usage=data.get("usage") or {}, raw=data)

    def _openai(self, system: str, user: str, max_tokens: int,
                temperature: Optional[float], json_mode: bool) -> LLMResponse:
        url = self.base_url
        if not url.endswith("/chat/completions"):
            url = url + "/chat/completions"
        headers = {
            "content-type": "application/json",
            "authorization": "Bearer " + self.api_key,
        }
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": LLM_TEMPERATURE if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = requests.post(url, headers=headers, json=body, timeout=self.timeout)
        if r.status_code >= 400:
            return LLMResponse(False, error=f"HTTP {r.status_code}: {r.text[:500]}", model=self.model)
        data = r.json()
        choices = data.get("choices") or []
        text = ""
        if choices:
            text = (choices[0].get("message") or {}).get("content") or ""
        return LLMResponse(True, text=text.strip(), model=str(data.get("model") or self.model),
                           usage=data.get("usage") or {}, raw=data)

    def _log(self, system: str, user: str, response: LLMResponse) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "timestamp": _now(), "model": self.model, "provider": self.provider,
                "prompt_sha256": hashlib.sha256((system + "\n" + user).encode("utf-8")).hexdigest()[:16],
                "prompt_chars": len(system) + len(user),
                "ok": response.ok, "error": response.error,
                "latency_ms": response.latency_ms, "usage": response.usage,
                "response_chars": len(response.text),
            }
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """从 LLM 输出中提取第一个 JSON 对象；容忍代码围栏与前后解释。"""
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            value = json.loads(cleaned[start:i + 1])
                            if isinstance(value, dict):
                                return value
                        except json.JSONDecodeError:
                            pass
                        break
        start = cleaned.find("{", start + 1)
    return None


def _retryable(error: str) -> bool:
    m = re.search(r"HTTP (\d{3})", error or "")
    if not m:
        return True
    code = int(m.group(1))
    return code == 429 or code >= 500


class LLMBaseline:
    """通用大模型基线：closed-book 与 RAG 两种提示。"""

    def __init__(self, client: Optional[LLMClient] = None):
        self.client = client or LLMClient()

    def answer(self, question: str, mode: str = "closed_book",
               context_cards: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
        if not self.client.available():
            return {"ok": False, "error": "LLM 未配置", "response": None}
        system = (
            "你是一个通用大模型，正在参加摄影光学与曝光计算的问答评测。"
            "回答必须用中文。若你不确定或资料中没有，请明确说不知道，不要编造。"
        )
        if mode == "rag" and context_cards:
            context = _format_context(context_cards)
            system += (
                "\n下面是检索到的资料卡。你只能依据资料卡回答；资料卡没有的内容必须拒答。"
                "仍要自己完成计算，并给出公式、代入过程和出处页码。\n" + context
            )
        user = f"""问题：{question}

请只输出一个 JSON 对象，不要 Markdown 代码围栏：
{{"response_type":"answer|formula|refusal|needs_clarification",
  "formula_id":"公式id或null",
  "value":数值或null,
  "unit":"单位或null",
  "page":页码整数或null,
  "missing":["缺少的参数符号"],
  "explanation":"简要说明",
  "confidence":0.0}}
要求：
- 需要计算时给出数值；缺参数时 response_type=needs_clarification 并列出 missing。
- 知识库没有或你不确定时 response_type=refusal，不要编造 value/page/formula_id。
- page 只能是资料卡里出现的页码；closed-book 模式下不知道就填 null。"""
        response = self.client.chat(system, user, max_tokens=900, json_mode=True)
        if not response.ok:
            return {"ok": False, "error": response.error, "raw": response.text,
                    "latency_ms": response.latency_ms, "usage": response.usage}
        parsed = extract_json(response.text)
        return {
            "ok": True, "parsed": parsed, "raw": response.text,
            "latency_ms": response.latency_ms, "usage": response.usage,
            "model": response.model,
        }


def _format_context(cards: Sequence[Mapping[str, Any]]) -> str:
    lines = []
    for card in cards:
        lines.append(
            f"[{card.get('id')}] {card.get('name')} | {card.get('display')} | 第 {card.get('source', {}).get('page')} 页\n"
            f"变量：" + "；".join(
                f"{v['symbol']}({v.get('name')},{v.get('unit')},{v.get('role')})"
                for v in card.get("variables", [])
            ) + "\n条件：" + "；".join(c.get("text", "") for c in card.get("conditions", []))
        )
    return "\n\n".join(lines)
