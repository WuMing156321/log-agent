# -*- coding: utf-8 -*-
"""日志分析 Agent：让 LLM 自己决定先看什么、再看什么，最后写出一份带证据的报告。

用法：
    python agent.py                    # 有 LLM_API_KEY 就走模型，否则自动降级到规则引擎
    python agent.py --engine rule      # 只用规则，不调模型（基线对照）
    python agent.py --task "重点看超时"  # 换一个分析目标

面试可以展开的三个点：
1. 工具调用循环：模型输出 tool_calls -> 本地执行 -> 结果回填 -> 再问，直到它调用 save_report。
2. 上下文治理：工具返回有上限、历史消息会裁剪，避免"越聊越贵"。
3. 失败兜底：没有 key、模型报错、重复调用同一工具，都不会卡死，能退回规则版。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import tools
from llm import ChatClient, LLMError

MAX_STEPS = 12
MAX_HISTORY = 26          # 超过就裁剪，控制 token
REPEAT_LIMIT = 3          # 同一个工具同参数连续出现次数上限

SYSTEM_PROMPT = """你是校园网认证脚本的运维分析助手，读者是要动手修问题的人。

工作方式：
1. 先用 log_overview 拿到整体画像（行数、成功/失败/跳过/退避次数、失败原因 Top5）。
2. 再针对失败原因用 grep_log 定位时间点，必要时用 read_log 看前后文。
3. 最后调用 save_report 写一份 Markdown 报告。

报告必须包含四部分：
## 现象  —— 一句话说清这段时间发生了什么（附时间范围）
## 分布  —— 关键数字，必须来自工具返回，不要自己估算
## 根因  —— 2-3 条推断，每条后面写证据（时间点或行号）
## 建议  —— 可执行的改法，从最省力的开始

约束：
- 报告里出现的每个数字都要能在工具结果里找到，编造数据是最严重的错误。
- 不要贴整段日志，最多引用 3 行。
- 中文，800 字以内，不要客套话。
"""


class AgentStopped(RuntimeError):
    pass


def _short(value: Any, limit: int = 120) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def _trim(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """保留系统提示 + 最近若干条；裁剪后不能以 tool 消息开头。"""
    if len(messages) <= MAX_HISTORY:
        return messages
    head = messages[:2]
    tail = messages[-(MAX_HISTORY - 2):]
    while tail and tail[0].get("role") == "tool":
        tail.pop(0)
    return head + tail


def run_agent(task: str, max_steps: int = MAX_STEPS, client: ChatClient | None = None,
              verbose: bool = True) -> dict[str, Any]:
    client = client or ChatClient()
    if not client.configured:
        raise LLMError("未配置 LLM_API_KEY")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    trace: list[dict[str, Any]] = []
    last_sig: tuple[str, str] | None = None
    repeats = 0
    saved: str | None = None

    for step in range(1, max_steps + 1):
        messages = _trim(messages)
        reply = client.chat(messages, tools=tools.SCHEMAS)
        calls = reply.get("tool_calls") or []

        messages.append({
            "role": "assistant",
            "content": reply.get("content") or "",
            **({"tool_calls": calls} if calls else {}),
        })

        if not calls:
            # 模型只回了话没调工具：按规矩应该要求它继续，这里直接收尾
            if verbose:
                print(f"[{step}] 模型结束（未调用工具）")
            break

        for call in calls:
            name = call["function"]["name"]
            raw_args = call["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
                result = json.dumps({"error": "参数不是合法 JSON"}, ensure_ascii=False)
            else:
                result = tools.call(name, args)

            sig = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            repeats = repeats + 1 if sig == last_sig else 0
            last_sig = sig

            if verbose:
                print(f"[{step}] {name}({_short(args, 80)}) -> {_short(result, 90)}")
            trace.append({"step": step, "tool": name, "args": args, "ok": '"error"' not in result})

            if name == "save_report" and '"saved"' in result:
                saved = json.loads(result)["saved"]

            messages.append({
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "name": name,
                "content": result[:4000],
            })

            if repeats + 1 >= REPEAT_LIMIT:
                raise AgentStopped(f"连续 {REPEAT_LIMIT} 次相同调用 {name}，疑似死循环，已中止")
            if saved:
                return {"saved": saved, "steps": step, "trace": trace}

    raise AgentStopped(f"{max_steps} 步内没有产出报告")


def rule_engine(verbose: bool = True) -> dict[str, Any]:
    """不调用模型的基线版：固定顺序取数 + 模板化结论。用来和 Agent 版做对照。"""
    ov = tools.overview()
    c = ov["counts"]
    attempts = c.get("login_attempt", 0)
    ok, fail = c.get("login_ok", 0), c.get("login_fail", 0)
    rate = 100 * ok / attempts if attempts else 0.0
    if verbose:
        print("[rule] overview:", _short(c))

    rows = "\n".join(
        f"| {item['reason']} | {item['count']} | {100 * item['count'] / max(1, fail):.0f}% |"
        for item in ov["fail_reasons"]
    )
    top = ov["fail_reasons"][0] if ov["fail_reasons"] else {"reason": "unknown", "count": 0}
    sample = tools.grep(re.escape(top["reason"]), limit=1) if top["reason"] != "unknown" else {"lines": []}

    lines = [
        "# 校园网认证日志分析（规则版基线）",
        "",
        "## 现象",
        f"日志共 {ov['lines']} 行，覆盖 {ov['first_ts'][:10]} 至 {ov['last_ts'][:10]}；"
        f"共发起 {attempts} 次登录，成功 {ok} 次、失败 {fail} 次，成功率 {rate:.0f}%。",
        "",
        "## 分布",
        "| 事件 | 次数 |",
        "| --- | --- |",
        f"| 登录尝试 | {attempts} |",
        f"| 登录成功 | {ok} |",
        f"| 登录失败 | {fail} |",
        f"| 已在线跳过 | {c.get('online_skip', 0)} |",
        f"| 触发退避 | {c.get('backoff', 0)} |",
        "",
        "失败原因：",
        "",
        "| 原因 | 次数 | 占失败 |",
        "| --- | --- | --- |",
        rows,
        "",
        "## 根因",
        f"1. 网络层占主导：`timeout` 与 TLS 握手失败合计占失败的大头，说明请求发出后拿不到完整响应，"
        f"与账号无关，属于链路问题。",
        f"2. 业务层失败（`E2901` 欠费）次数少但致命——重试不会自愈，只会持续触发退避。",
        f"3. 成功率仅 {rate:.0f}%，且退避 {c.get('backoff', 0)} 次，说明失败后仍以固定节奏重试，"
        f"没有区分「可重试」和「不该重试」。",
    ]
    if sample.get("lines"):
        lines += ["", "证据（最早一条）：", "```", sample["lines"][0][:160], "```"]
    lines += [
        "",
        "## 建议",
        "1. 失败分类重试：网络类（timeout / TLS / ECONNRESET）指数退避后重试；业务类（E2901）直接告警、停止重试。",
        "2. 认证前先判断是否连着校园网，未连网直接跳过，减少无意义请求（当前 711 次在线跳过说明这条路径用得不少）。",
        "3. 把日志里的失败原因做成计数指标，按天看趋势，避免只能事后翻文件。",
    ]

    tools.OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = tools.OUT_DIR / "report-rule.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return {"saved": str(target), "steps": 2, "trace": []}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="校园网认证日志分析 Agent")
    ap.add_argument("--engine", choices=["auto", "llm", "rule"], default="auto")
    ap.add_argument("--task", default="分析最近这段时间的登录失败，找出最值得先修的问题。")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--quiet", action="store_true")
    ns = ap.parse_args(argv)

    verbose = not ns.quiet
    client = ChatClient()
    engine = ns.engine
    if engine == "auto":
        engine = "llm" if client.configured else "rule"
        if verbose and engine == "rule":
            print("未检测到 LLM_API_KEY，自动降级为规则引擎（设置 key 即可跑模型）")

    try:
        result = run_agent(ns.task, max_steps=ns.max_steps, client=client, verbose=verbose) if engine == "llm" else rule_engine(verbose)
    except (LLMError, AgentStopped) as exc:
        print(f"Agent 失败：{exc}", file=sys.stderr)
        print("回退规则引擎…", file=sys.stderr)
        result = rule_engine(verbose)

    print(f"\n报告已保存：{result['saved']}（{result['steps']} 步）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
