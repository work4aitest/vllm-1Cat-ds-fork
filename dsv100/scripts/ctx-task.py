#!/usr/bin/env python3
"""Decide whether low acceptance deep in a document is context decay or a
prompt artifact.

The plain sweep prepends N tokens of real source and asks for 1,024 tokens out
with no task. The model then continues the document however it likes, and its
choices are less predictable than when it is told what to write, so draft
acceptance falls for reasons that have nothing to do with context length.

This probe holds the document fixed and only changes the trailing instruction:
  A  document only            -> the plain sweep's shape
  B  document + "write X"     -> a real task, same context

If B keeps acceptance near the short-prompt figure, the sweep was measuring the
prompt. If B also decays with N, the decay is in the engine.

Usage: ctx-task.py [port] [lengths...]
"""
import glob
import json
import os
import sys
import time
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "18042"
BASE = "http://127.0.0.1:%s" % PORT
LENGTHS = [int(x) for x in (sys.argv[2:] or ["1024", "8192", "32768"])]
SRC = "/opt/dsv100-engine/src-pp2/vllm"
OUT_TOK = 1024

# MODES=task skips the document-only arm. At 256K the two arms together cost
# about four minutes of prefill, so a long sweep usually wants only one.
MODES = os.environ.get("MODES", "doc,task").split(",")

TASK = ("\n\nUsing the code above only as reference material, write a complete "
        "Python module implementing a red-black tree with insert, delete, "
        "lookup and in-order traversal. Include type hints, docstrings, and a "
        "worked example at the end.")

COUNTERS = {"drafts": "vllm:spec_decode_num_drafts_total",
            "accepted": "vllm:spec_decode_num_accepted_tokens_total"}


def corpus():
    files = sorted(glob.glob(SRC + "/**/*.py", recursive=True),
                   key=os.path.getsize, reverse=True)
    parts, total = [], 0
    for f in files:
        try:
            text = open(f, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        parts.append(text)
        total += len(text)
        if total > 3_000_000:
            break
    return "\n\n".join(parts)


def tokenize(text):
    body = json.dumps({"model": "deepseek-v4.1-flash", "prompt": text}).encode()
    req = urllib.request.Request(BASE + "/tokenize", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["count"]


def cut_to(body, want):
    lo, hi, best = 0, len(body), ""
    best_n = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        n = tokenize(body[:mid])
        if best_n < 0 or abs(n - want) < abs(best_n - want):
            best, best_n = body[:mid], n
        if n < want:
            lo = mid + 1
        elif n > want:
            hi = mid - 1
        else:
            return body[:mid]
    return best


def counters():
    text = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    out = dict.fromkeys(COUNTERS, 0.0)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        for short, full in COUNTERS.items():
            if line.startswith(full + "{"):
                out[short] = float(line.rsplit(" ", 1)[-1])
    return out


def post(text):
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": OUT_TOK,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    ctok = ptok = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except ValueError:
                continue
            u = ev.get("usage") or {}
            if u:
                ptok = u.get("prompt_tokens", ptok) or ptok
                ctok = u.get("completion_tokens", ctok) or ctok
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
    return t0, t_first, time.perf_counter(), ptok, ctok


print("%-6s %-4s %8s %7s %9s %10s %9s" %
      ("REQ", "MODE", "P_TOK", "C_TOK", "TTFT_s", "TOK/S", "TOK/RND"))
print("-" * 62)

body = corpus()
for want in LENGTHS:
    doc = cut_to(body, want)
    for mode, text in (("doc", doc), ("task", doc + TASK)):
        if MODES and mode not in MODES:
            continue
        salt = "# probe %s\n" % os.urandom(8).hex()
        before = counters()
        t0, t_first, t_end, ptok, ctok = post(salt + text)
        after = counters()
        ttft = (t_first or t_end) - t0
        dec = t_end - (t_first or t0)
        rate = (ctok - 1) / dec if ctok > 1 and dec > 0 else 0.0
        drafts = after["drafts"] - before["drafts"]
        acc = after["accepted"] - before["accepted"]
        per_round = 1 + (acc / drafts if drafts else 0.0)
        print("%-6d %-4s %8d %7d %9.2f %10.2f %9.2f" %
              (want, mode, ptok, ctok, ttft, rate, per_round))
