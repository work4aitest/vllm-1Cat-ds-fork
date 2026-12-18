#!/usr/bin/env python3
"""Minimal reproduction: one long prompt, one request.

The crash in the rotation benchmark was an AssertionError inside
gpu_model_runner._prepare_inputs (num_scheduled_tokens[req_idx] >= draft_len+1).
This isolates whether a single long prefill is enough to trigger it.
"""
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:18042"


def filler(tokens):
    lines = []
    i = 0
    chars = 0
    while chars < tokens * 3.4:
        line = (f"Fact {i}: the recorded sample at step {i} shows the measured "
                f"value {i * 7919 % 100000} with tolerance {i % 13}.\n")
        lines.append(line)
        chars += len(line)
        i += 1
    return "".join(lines)


def one(text, max_tokens):
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": "Answer with one short sentence."},
            {"role": "user", "content": text + "\n\nSummarise the last fact."},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            ev = json.loads(p)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if (d.get("content") or d.get("reasoning_content")) and first is None:
                    first = time.perf_counter() - t0
    total = time.perf_counter() - t0
    print(f"ttft={1000*(first or total):9.1f} ms  total={total:7.2f} s  "
          f"prompt={usage.get('prompt_tokens', 0):7,d}  "
          f"completion={usage.get('completion_tokens', 0):4d}", flush=True)


tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
print(f"building ~{tokens:,} token prompt", flush=True)
text = filler(tokens)
one(text, 16)
