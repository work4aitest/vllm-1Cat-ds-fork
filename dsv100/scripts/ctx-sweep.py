#!/usr/bin/env python3
"""Context sweep on the upstream benchmark's own code corpus, with exact lengths.

The upstream speed table says its code prompt is "vLLM's Python source". This
probe uses that corpus and cuts it to an exact token count with the server's own
/tokenize endpoint, so the row's prompt length is what the label says. The
earlier version scaled by a characters-per-token guess and delivered 461 tokens
for a 1024 request, which made the labels wrong.

The other upstream kinds (legal, prose, chat) are unpublished documents, so no
honest comparison is possible for them; a substitute of the same name would
compare prompts, not machines.

Protocol copied from upstream: a random salt keeps every prompt out of the
prefix cache; decode is (tokens-1)/(last-first) client side; acceptance per
round comes from the server's own spec-decode counters, because a throughput
gap can come from the round time or from the acceptance and those are different
problems.

Usage: ctx-sweep.py [port] [lengths...]
"""
import glob
import json
import os
import sys
import time
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "18042"
BASE = "http://127.0.0.1:%s" % PORT
LENGTHS = [int(x) for x in (sys.argv[2:] or ["1024", "8192", "32768", "131072"])]
SRC = "/opt/dsv100-engine/src-pp2/vllm"
OUT_TOK = 1024

COUNTERS = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
}


def corpus():
    """Concatenate the running tree's own Python source, largest files first."""
    files = sorted(glob.glob(SRC + "/**/*.py", recursive=True),
                   key=os.path.getsize, reverse=True)
    parts = []
    total = 0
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
    """Binary-search a character prefix whose token count is closest to `want`."""
    lo, hi = 0, len(body)
    best = body
    while lo <= hi:
        mid = (lo + hi) // 2
        n = tokenize(body[:mid])
        if n < want:
            lo = mid + 1
        elif n > want:
            hi = mid - 1
        else:
            return body[:mid]
        if abs(n - want) < abs(tokenize(best) - want):
            best = body[:mid]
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


print("%-8s %8s %7s %9s %10s %9s" %
      ("REQ_TOK", "P_TOK", "C_TOK", "TTFT_s", "TOK/S", "TOK/RND"))
print("-" * 60)

body = corpus()
for want in LENGTHS:
    # Unique salt: a prefix the cache has never seen, so this request pays a
    # cold prefill. Without it an 8K row would partly reuse the 256K row.
    salt = "# probe %s\n" % os.urandom(8).hex()
    text = salt + cut_to(body, want)
    before = counters()
    t0, t_first, t_end, ptok, ctok = post(text)
    after = counters()
    ttft = (t_first or t_end) - t0
    dec = t_end - (t_first or t0)
    rate = (ctok - 1) / dec if ctok > 1 and dec > 0 else 0.0
    drafts = after["drafts"] - before["drafts"]
    acc = after["accepted"] - before["accepted"]
    per_round = 1 + (acc / drafts if drafts else 0.0)
    print("%-8d %8d %7d %9.2f %10.2f %9.2f" %
          (want, ptok, ctok, ttft, rate, per_round))
