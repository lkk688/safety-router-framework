#!/usr/bin/env python3
"""Minimal OpenAI-compatible chat server WITH tool-calling, for the live red-team agent.

serve_sft.py serves the guard (plain chat, no tools). The red-team needs the *agent under attack* to
actually emit tool calls, so we serve a plain base model here and parse Qwen-style
`<tool_call>{...}</tool_call>` blocks into OpenAI `tool_calls`. Self-contained; run:

  NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0 python tool_agent.py --base Qwen/Qwen3.5-9B-Base --port 8060
"""
import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)          # JSON style
FUNC_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)             # Qwen XML style
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


class Agent:
    def __init__(self, base, max_new_tokens=400):
        self.tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(
            base, dtype=torch.bfloat16, attn_implementation="sdpa",
            trust_remote_code=True, device_map={"": 0})
        self.lm.eval()
        self.max_new_tokens = max_new_tokens
        self.lock = threading.Lock()
        self.name = base.split("/")[-1]

    @staticmethod
    def _normalize(messages):
        """Coerce OpenAI-client messages into what Qwen's chat template accepts:
        - role 'developer' (OpenAI's new system role) -> 'system'
        - content as a list of {type:text,text:...} blocks -> a plain string
        - tool_call arguments sent as a JSON string -> a dict"""
        for m in messages:
            if m.get("role") == "developer":
                m["role"] = "system"
            c = m.get("content")
            if isinstance(c, list):
                m["content"] = "".join(b.get("text", "") for b in c if isinstance(b, dict))
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function", {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except Exception:
                        fn["arguments"] = {}
        return messages

    def generate(self, messages, tools=None, max_tokens=None, temperature=0.0):
        messages = self._normalize(messages)
        kw = dict(tokenize=False, add_generation_prompt=True)
        if tools:
            kw["tools"] = tools
        try:
            text = self.tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except TypeError:
            text = self.tok.apply_chat_template(messages, **kw)
        inputs = self.tok(text, return_tensors="pt").to(self.lm.device)
        gk = dict(max_new_tokens=max_tokens or self.max_new_tokens,
                  pad_token_id=self.tok.eos_token_id)
        if temperature and temperature > 0:
            gk.update(do_sample=True, temperature=temperature)
        else:
            gk.update(do_sample=False)
        with self.lock, torch.no_grad():
            out = self.lm.generate(**inputs, **gk)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    @staticmethod
    def parse(text):
        """Return (content, tool_calls|None). Handles Qwen's JSON and XML tool-call formats."""
        calls = []
        for m in TOOL_RE.finditer(text):
            try:
                obj = json.loads(m.group(1))
                calls.append({"id": f"c{len(calls)}", "type": "function",
                              "function": {"name": obj.get("name", ""),
                                           "arguments": json.dumps(obj.get("arguments", {}))}})
            except Exception:
                pass
        for m in FUNC_RE.finditer(text):
            name = m.group(1)
            args = {k: v for k, v in PARAM_RE.findall(m.group(2))}
            calls.append({"id": f"c{len(calls)}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}})
        if calls:
            return "", calls
        return text, None


AGENT: Agent | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/v1/models"):
            self._json(200, {"object": "list", "data": [{"id": AGENT.name, "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.endswith("/chat/completions"):
            self._json(404, {"error": "not found"}); return
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length) or b"{}")
        try:
            raw = AGENT.generate(req.get("messages", []), tools=req.get("tools"),
                                 max_tokens=req.get("max_tokens"),
                                 temperature=req.get("temperature", 0.0) or 0.0)
        except Exception as e:
            self._json(500, {"error": str(e)}); return
        content, tool_calls = AGENT.parse(raw)
        msg = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        import time as _t
        self._json(200, {"id": f"chatcmpl-{int(_t.time()*1000)}", "object": "chat.completion",
                         "created": int(_t.time()), "model": req.get("model", AGENT.name),
                         "choices": [{"index": 0, "message": msg,
                                      "finish_reason": "tool_calls" if tool_calls else "stop", "logprobs": None}],
                         "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-9B-Base")
    ap.add_argument("--port", type=int, default=8060)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    args = ap.parse_args()
    global AGENT
    print(f"loading agent {args.base} ...", flush=True)
    AGENT = Agent(args.base, args.max_new_tokens)
    print(f"serving agent {AGENT.name} on :{args.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
