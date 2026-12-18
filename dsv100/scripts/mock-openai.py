#!/usr/bin/env python3
"""mock-openai.py PORT [--nondeterministic]: minimal OpenAI-compatible server used
to exercise the bench/determinism/smoke scripts without a loaded model.

Deterministic mode returns the same text every call. --nondeterministic appends a
per-call counter so a reproducibility check has something to detect.
"""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
NONDET = "--nondeterministic" in sys.argv
CALLS = {"n": 0}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "max_model_len": 524288})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        prompt = (req.get("messages") or [{}])[-1].get("content") or ""
        CALLS["n"] += 1

        text = "2\n3\n5\n7\n11\n13\n17\n19"
        if NONDET:
            text += "\n#%d" % CALLS["n"]

        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def emit(obj):
                data = ("data: " + json.dumps(obj) + "\n\n").encode()
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")

            time.sleep(0.05)  # prefill stand-in
            for piece in text.split("\n"):
                emit({"choices": [{"delta": {"content": piece + "\n"}}]})
            emit({"choices": [], "usage": {"prompt_tokens": len(prompt.split()),
                                           "completion_tokens": 8}})
            done = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n" % len(done) + done + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            return

        self._send(200, {
            "id": "mock", "object": "chat.completion", "model": req.get("model", "mock"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text,
                                     "reasoning_content": "thinking..."}}],
            "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": 8,
                      "total_tokens": len(prompt.split()) + 8},
        })


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    srv.serve_forever()
