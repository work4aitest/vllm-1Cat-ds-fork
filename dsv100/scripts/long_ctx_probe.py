#!/usr/bin/env python3
"""Long-context probe: one prefill at a given token count, then a concurrent
burst of the same length. Reports TTFT, prompt tokens, and whether any request
failed, so a crash in the async path shows up as an exception rather than a
silent timeout.

usage: long_ctx_probe.py <tokens-per-request> [concurrency] [baseline-mode]
  baseline-mode=unique gives every concurrent request distinct filler text, which
  defeats prefix caching and forces N real prefills instead of N cache hits.
"""
import json
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:18042"


def filler(tokens, salt=0):
    lines = []
    i = salt
    chars = 0
    while chars < tokens * 3.4:
        line = (
            f"Fact {i}: the recorded sample at step {i} shows the measured "
            f"value {i * 7919 % 100000} with tolerance {i % 13}.\n"
        )
        lines.append(line)
        chars += len(line)
        i += 1
    return "".join(lines)


def one(text, max_tokens, out, key):
    body = json.dumps(
        {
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
        }
    ).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    usage = {}
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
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
        out[key] = (
            f"ttft={1000 * (first or total):9.1f} ms  total={total:8.2f} s  "
            f"prompt={usage.get('prompt_tokens', 0):8,d}  "
            f"completion={usage.get('completion_tokens', 0):4d}"
        )
    except Exception as exc:  # noqa: BLE001 - a failure is the result
        out[key] = f"FAILED after {time.perf_counter() - t0:.1f}s: {type(exc).__name__}: {exc}"


tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 131072
conc = int(sys.argv[2]) if len(sys.argv) > 2 else 1
mode = sys.argv[3] if len(sys.argv) > 3 else "shared"

print(f"building ~{tokens:,} token prompt x{conc} ({mode})", flush=True)
texts = [filler(tokens, 0 if mode == "shared" else i * 1000003) for i in range(conc)]

out = {}
if conc == 1:
    one(texts[0], 16, out, "solo")
else:
    threads = [
        threading.Thread(target=one, args=(texts[i], 16, out, f"c{i}"))
        for i in range(conc)
    ]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out["wall"] = f"wall={time.perf_counter() - t0:.2f} s  completed={sum(1 for k in out if k.startswith('c') and 'ttft' in out[k])}/{conc}"

for k in sorted(out):
    print(f"{k:>6}: {out[k]}", flush=True)
