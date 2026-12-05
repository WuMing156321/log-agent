# -*- coding: utf-8 -*-
"""最小 LLM 客户端：只用标准库，兼容 OpenAI / DeepSeek / 通义等 chat/completions 接口。

为什么自己写而不装 SDK：装 SDK 动辄几十兆，这个项目只需要一个 POST；
顺带看清"一次模型调用"到底发了什么、回了什么。
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def load_env(path: str | Path | None = None) -> dict[str, str]:
    """读取项目根目录的 .env（KEY=VALUE，# 开头是注释），不覆盖已有的环境变量。

    这样 key 存在一个被 .gitignore 排除的文件里，既不用每次开窗口 set，
    也不会被误提交到 Git。
    """
    env_path = Path(path) if path else Path(__file__).resolve().parent / ".env"
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


load_env()

DEFAULT_BASE = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")


class LLMError(Exception):
    pass


class ChatClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: int = 90):
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.base_url = (base_url or DEFAULT_BASE).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             temperature: float = 0.2) -> dict[str, Any]:
        if not self.configured:
            raise LLMError("没有配置 LLM_API_KEY，无法调用模型")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise LLMError(f"HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"网络错误: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"响应不是 JSON: {exc}") from exc

        try:
            return body["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"响应结构异常: {str(body)[:300]}") from exc
