# -*- coding: utf-8 -*-
"""Agent 可调用的工具集合。

设计原则（面试可以讲的点）：
1. 每个工具只做一件小事、返回结构化 JSON——模型拿到的不是整份日志，而是"已经算好的事实"。
2. 所有输出都有上限（limit / 截断），防止一次调用把上下文撑爆。
3. 工具只读，唯一的写操作（save_report）被限制在 out/ 目录内。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LOG = BASE_DIR.parent / "srun-autologin" / "srun-login.log"
OUT_DIR = BASE_DIR / "out"

TS_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}T[\d:.]+Z)\]\s*(.*)$")
MAX_LINE_CHARS = 200


class ToolError(Exception):
    """工具执行失败：会作为错误文本回给模型，让它自己决定下一步。"""


def _resolve(path: str | None) -> Path:
    """只允许访问工作区里的文件，避免模型乱跑。"""
    p = Path(path) if path else DEFAULT_LOG
    if not p.is_absolute():
        p = BASE_DIR / p
    p = p.resolve()
    roots = [BASE_DIR, DEFAULT_LOG.parent.resolve()]
    if not any(p == r or r in p.parents for r in roots):
        raise ToolError(f"路径不在允许范围内: {p}")
    if not p.is_file():
        raise ToolError(f"文件不存在: {p}")
    return p


def _read_lines(path: str | None) -> list[str]:
    text = _resolve(path).read_text(encoding="utf-8", errors="replace")
    return text.replace("\r\n", "\n").split("\n")


def _classify(body: str) -> str:
    if "登录成功" in body:
        return "login_ok"
    if "登录失败" in body:
        return "login_fail"
    if "检测到未认证" in body:
        return "login_attempt"
    if "在线，跳过" in body or body.strip() == "在线":
        return "online_skip"
    if "退避" in body:
        return "backoff"
    if body.startswith("（错误码"):
        return "hint"
    if "启动" in body or "配置" in body:
        return "startup"
    return "other"


def overview(path: str | None = None) -> dict[str, Any]:
    """整体画像：行数、时间范围、各类事件数量、失败原因前几名。"""
    lines = [ln for ln in _read_lines(path) if ln.strip()]
    counts: dict[str, int] = {}
    reasons: dict[str, int] = {}
    first_ts = last_ts = None

    for ln in lines:
        m = TS_RE.match(ln)
        body = m.group(2) if m else ln
        if m:
            first_ts = first_ts or m.group(1)
            last_ts = m.group(1)
        kind = _classify(body)
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "login_fail":
            # 形如 "登录失败 @login-page: error=  timeout"
            tail = body.split("error=", 1)[-1].strip()
            tail = tail.split("(", 1)[0].strip() or "unknown"
            reasons[tail] = reasons.get(tail, 0) + 1

    top_reasons = sorted(reasons.items(), key=lambda kv: -kv[1])[:5]
    return {
        "file": str(_resolve(path)),
        "lines": len(lines),
        "first_line": lines[0][:MAX_LINE_CHARS] if lines else "",
        "last_line": lines[-1][:MAX_LINE_CHARS] if lines else "",
        "first_ts": first_ts,
        "last_ts": last_ts,
        "counts": counts,
        "fail_reasons": [{"reason": r, "count": c} for r, c in top_reasons],
    }


def grep(pattern: str, path: str | None = None, limit: int = 20) -> dict[str, Any]:
    """正则检索：返回命中总数 + 前 limit 条（已截断）。"""
    limit = max(1, min(int(limit), 50))
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"正则不合法: {exc}") from exc

    hits = [ln for ln in _read_lines(path) if rx.search(ln)]
    return {
        "pattern": pattern,
        "total": len(hits),
        "shown": min(len(hits), limit),
        "lines": [h[:MAX_LINE_CHARS] for h in hits[:limit]],
    }


def read_log(path: str | None = None, start: int = 1, count: int = 30) -> dict[str, Any]:
    """按行号读取原文片段，用于看上下文。"""
    count = max(1, min(int(count), 80))
    lines = _read_lines(path)
    begin = max(1, int(start))
    chunk = lines[begin - 1 : begin - 1 + count]
    return {
        "start": begin,
        "count": len(chunk),
        "total_lines": len(lines),
        "lines": [f"{begin + i}: {ln[:MAX_LINE_CHARS]}" for i, ln in enumerate(chunk)],
    }


def save_report(content: str, name: str = "report.md") -> dict[str, Any]:
    """把最终结论写成 Markdown，落在 out/ 下。"""
    if not content or len(content.strip()) < 80:
        raise ToolError("报告内容太短，至少 80 字")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w.\-]", "_", Path(name).name) or "report.md"
    target = OUT_DIR / safe
    target.write_text(content, encoding="utf-8")
    return {"saved": str(target), "chars": len(content)}


REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "log_overview": overview,
    "grep_log": grep,
    "read_log": read_log,
    "save_report": save_report,
}

SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "log_overview",
            "description": "返回日志整体画像：行数、时间范围、成功/失败/跳过/退避次数，以及失败原因Top5。先调用它。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_log",
            "description": "用正则检索日志，返回命中总数和前若干条原文。用于定位某类失败的时间点。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Python 正则表达式"},
                    "limit": {"type": "integer", "description": "返回条数，1-50，默认 20"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_log",
            "description": "按行号读取日志原文片段，用于看前后上下文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "integer", "description": "起始行号，从 1 开始"},
                    "count": {"type": "integer", "description": "读取行数，1-80，默认 30"},
                },
                "required": ["start"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_report",
            "description": "把最终分析写成 Markdown 报告保存。任务完成的唯一标志。",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Markdown 正文，需包含结论、证据、建议"},
                    "name": {"type": "string", "description": "文件名，默认 report.md"},
                },
                "required": ["content"],
            },
        },
    },
]


def call(name: str, args: dict[str, Any] | None = None) -> str:
    """执行工具，永远返回字符串（错误也变成字符串，交给模型处理）。"""
    fn = REGISTRY.get(name)
    if fn is None:
        return json.dumps({"error": f"未知工具: {name}"}, ensure_ascii=False)
    try:
        return json.dumps(fn(**(args or {})), ensure_ascii=False)
    except ToolError as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
    except TypeError as exc:
        return json.dumps({"error": f"参数不匹配: {exc}"}, ensure_ascii=False)
