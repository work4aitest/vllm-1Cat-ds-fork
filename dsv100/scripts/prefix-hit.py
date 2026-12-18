#!/usr/bin/env python3
"""Measure whether a repeated prompt is served from the prefix cache.

The other build advertises a follow-up snapshot: a question asked after a long
context starts in under a second instead of re-reading the context. This profile
has enable-prefix-caching on, so the question is whether that path is live here
too. Same prompt twice: the first call pays prefill, the second should not.

Usage: prefix-hit.py [port] [context_tokens]
"""
import json
import sys
import time
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "18042"
WANT = int(sys.argv[2]) if len(sys.argv) > 2 else 32000
URL = "http://127.0.0.1:%s/v1/chat/completions" % PORT

# Distinct filler so no two runs share content and no real cache entry is reused
# between invocations; the two calls inside one run share it deliberately.
import random

rng = random.Random(20261122)
filler = " ".join(
    "Item %d records the measured value %d against token budget %d."
    % (i, rng.randrange(10**6), rng.randrange(10**4))
    for i in range(WANT // 12 + 1)
)
PROMPT = ("Read the record below, then answer with the single word READY.\n\n"
          + filler + "\n\nAnswer: ")


def tok_count(text):
    req = urllib.request.Request(
        "http://127.0.0.1:%s/tokenize" % PORT,
        data=json.dumps({"prompt": text}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["count"]


def once(label):
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": 2,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    ptok = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            ev = json.loads(p)
            u = ev.get("usage") or {}
            if u:
                ptok = u.get("prompt_tokens", ptok) or ptok
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") and t_first is None:
                    t_first = time.perf_counter()
    print("%-10s prompt_tok=%-7d ttft=%.3fs"
          % (label, ptok, (t_first or time.perf_counter()) - t0), flush=True)
    return (t_first or time.perf_counter()) - t0


n = tok_count(PROMPT)
print("prompt tokens: %d (target %d)" % (n, WANT), flush=True)
cold = once("cold")
warm = once("warm")
print("\nfollow-up TTFT: %.3fs vs cold %.3fs  -> %.1fx faster"
      % (warm, cold, cold / warm if warm else 0))
