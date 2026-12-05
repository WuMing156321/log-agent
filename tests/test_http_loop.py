# -*- coding: utf-8 -*-
"""用一个本地假服务器验证 HTTP 调用链路：不发真请求、不花钱，但走完 socket -> JSON -> tool_calls。

这是"能跑"的证据：llm.py 里拼的 payload、解析的响应、agent 的循环都真实执行了一遍。
接真模型时只需把 LLM_BASE_URL / LLM_API_KEY 换成真的，其余代码一行不改。
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent  # noqa: E402
from llm import ChatClient  # noqa: E402


class _Handler(BaseHTTPRequestHandler):
    script: list[dict] = []
    seen: list[dict] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        _Handler.seen.append(body)
        msg = _Handler.script.pop(0) if _Handler.script else {"role": "assistant", "content": "done"}
        payload = json.dumps({"choices": [{"message": msg}]}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # 静音
        pass


def _call(name: str, args: dict, cid: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": cid,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }],
    }


class TestHTTPLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_agent_runs_over_http(self):
        _Handler.script = [
            _call("log_overview", {}, "c1"),
            _call("grep_log", {"pattern": "timeout", "limit": 2}, "c2"),
            _call("save_report", {"content": "# HTTP 链路验证\n\n" + "工具返回的数字都来自日志。" * 10}, "c3"),
        ]
        _Handler.seen = []
        client = ChatClient(api_key="test", base_url=f"http://127.0.0.1:{self.port}/v1", model="fake")
        result = agent.run_agent("验证链路", client=client, verbose=False)

        self.assertTrue(Path(result["saved"]).exists())
        self.assertEqual(result["steps"], 3)
        # 第一次请求里应该带着工具定义，说明 payload 拼对了
        self.assertIn("tools", _Handler.seen[0])
        self.assertEqual(len(_Handler.seen[0]["tools"]), 4)
        # 第三次请求里应该能看到工具结果被回填成 role=tool
        roles = [m["role"] for m in _Handler.seen[2]["messages"]]
        self.assertIn("tool", roles)
        Path(result["saved"]).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
