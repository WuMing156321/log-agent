# -*- coding: utf-8 -*-
"""工具与循环的测试（不依赖网络、不依赖 pytest，直接 python -m unittest 跑）。"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent  # noqa: E402
import tools  # noqa: E402


class FakeClient:
    """按剧本返回预设响应，用来验证循环逻辑而不花钱调真模型。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    @property
    def configured(self):
        return True

    def chat(self, messages, tools=None, temperature=0.2):
        self.calls += 1
        if not self.script:
            return {"role": "assistant", "content": "结束"}
        return self.script.pop(0)


def tool_call(name, args, call_id="c1"):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }],
    }


class TestTools(unittest.TestCase):
    def test_overview_counts_add_up(self):
        ov = tools.overview()
        self.assertGreater(ov["lines"], 1000)
        self.assertEqual(sum(ov["counts"].values()), ov["lines"])
        # 每次尝试要么成功要么失败（日志末尾可能有一次未收尾，允许 1-2 条误差）
        self.assertLessEqual(abs(ov["counts"].get("login_ok", 0) + ov["counts"].get("login_fail", 0)
                                 - ov["counts"].get("login_attempt", 0)), 2)

    def test_grep_returns_total_and_bounded_lines(self):
        res = tools.grep("登录失败", limit=5)
        self.assertGreater(res["total"], 0)
        self.assertLessEqual(len(res["lines"]), 5)

    def test_bad_regex_becomes_error_string(self):
        payload = json.loads(tools.call("grep_log", {"pattern": "([a-z"}))
        self.assertIn("error", payload)

    def test_unknown_tool(self):
        self.assertIn("未知工具", tools.call("nope", {}))

    def test_save_report_rejects_traversal_and_short_text(self):
        self.assertIn("error", json.loads(tools.call("save_report", {"content": "太短"})))
        path = tools.save_report("x" * 200, name="../evil.md")["saved"]
        self.assertTrue(Path(path).name.endswith(".md"))
        self.assertNotIn("..", Path(path).parts)
        Path(path).unlink(missing_ok=True)


class TestLoop(unittest.TestCase):
    def test_full_chain_saves_report(self):
        script = [
            tool_call("log_overview", {}),
            tool_call("grep_log", {"pattern": "timeout", "limit": 3}),
            tool_call("save_report", {"content": "# 报告\n\n" + "现象与证据。" * 20}),
        ]
        client = FakeClient(script)
        result = agent.run_agent("分析日志", client=client, verbose=False)
        self.assertEqual(result["steps"], 3)
        self.assertTrue(Path(result["saved"]).exists())
        self.assertEqual(len(result["trace"]), 3)
        Path(result["saved"]).unlink(missing_ok=True)

    def test_repeat_call_aborts(self):
        same = tool_call("grep_log", {"pattern": "timeout"})
        client = FakeClient([same, same, same, same])
        with self.assertRaises(agent.AgentStopped):
            agent.run_agent("分析日志", client=client, verbose=False)

    def test_no_tool_call_ends_without_report(self):
        client = FakeClient([{"role": "assistant", "content": "我看不出问题"}])
        with self.assertRaises(agent.AgentStopped):
            agent.run_agent("分析日志", client=client, verbose=False)

    def test_step_cap(self):
        endless = [tool_call("log_overview", {}, call_id=f"c{i}") for i in range(20)]
        client = FakeClient(endless)
        with self.assertRaises(agent.AgentStopped):
            agent.run_agent("分析日志", max_steps=4, client=client, verbose=False)


class TestEnvFile(unittest.TestCase):
    def test_load_env_handles_bom_and_keeps_existing(self):
        import llm

        tmp = Path(tools.OUT_DIR.parent) / "_tmp_test.env"
        tmp.write_text("\ufeffDSH_TEST_KEY_ONE=abc\nDSH_TEST_KEY_TWO=\"quoted\"\n# 注释行\n",
                       encoding="utf-8")
        os.environ.pop("DSH_TEST_KEY_ONE", None)
        os.environ["DSH_TEST_KEY_TWO"] = "keep-me"
        try:
            llm.load_env(tmp)
            self.assertEqual(os.environ["DSH_TEST_KEY_ONE"], "abc")
            self.assertEqual(os.environ["DSH_TEST_KEY_TWO"], "keep-me")  # 不覆盖已有变量
        finally:
            os.environ.pop("DSH_TEST_KEY_ONE", None)
            os.environ.pop("DSH_TEST_KEY_TWO", None)
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
