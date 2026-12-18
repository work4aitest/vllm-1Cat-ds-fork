#!/usr/bin/env python3
"""Smoke test: one short completion plus a concurrency probe.

Prints TTFT and decode rate per request from the byte stream, and for the
concurrent part reports whether three sessions overlap on one engine.
"""
import json
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:18042"


def stream(prompt, max_tokens, tag, out):
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        BASE + "/v1/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if d.get("usage"):
                usage = d["usage"]
            ch = d.get("choices") or []
            if ch and ch[0].get("text"):
                if first is None:
                    first = time.perf_counter() - t0
                chunks += 1
    total = time.perf_counter() - t0
    ct = (usage or {}).get("completion_tokens", chunks)
    dec = (ct - 1) / (total - first) if first and total > first else 0.0
    out[tag] = (first or 0.0, total, ct, dec)
    print(f"{tag}: ttft={1000*(first or 0):8.1f} ms  total={total:7.2f} s  "
          f"completion={ct:5d}  decode={dec:6.1f} tok/s", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "single"

    if mode == "single":
        out = {}
        stream("def fibonacci(n):", 128, "single", out)
        return

    # Concurrent: three different prompts, launched together.
    prompts = [
        "Summarise the CAP theorem in two sentences.\n\nAnswer:",
        "Write a haiku about winter.\n\nHaiku:",
        "Explain TCP slow start in one paragraph.\n\nExplanation:",
    ]
    out = {}
    threads = [
        threading.Thread(target=stream, args=(p, 96, f"conc{i}", out))
        for i, p in enumerate(prompts)
    ]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    ok = sum(1 for v in out.values() if v[2] > 0)
    print(f"concurrent: {ok}/3 completed, wall={wall:.2f} s")


main()
