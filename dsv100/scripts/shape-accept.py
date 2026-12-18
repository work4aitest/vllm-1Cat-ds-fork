#!/usr/bin/env python3
"""Per-shape speculative-decoding acceptance, measured from the server's own
counters rather than from wall-clock arithmetic.

Why this exists: decode rate is (1 + accepted drafts a round) / round time, so a
throughput difference between two hosts can come from either term. The counters
below separate them. Drafts, accepted tokens and draft tokens are cumulative in
/api/metrics; the delta across one request is that request's own behaviour.

Usage: shape-accept.py [port]
"""
import json
import sys
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "18042"
BASE = "http://127.0.0.1:%s" % PORT

SHAPES = [
    ("code",
     "Write a complete Python module implementing a red-black tree with insert, "
     "delete, lookup and in-order traversal. Include type hints, docstrings, and "
     "a worked example at the end."),
    ("json",
     'Return a JSON array of 200 objects, each with keys "id", "name", "tags", '
     '"score" and "readings" (three numeric values). Emit the entries as a single '
     'flat array, no prose, no wrapping object.'),
    ("prose",
     "Write a long essay on why memory bandwidth, not compute, limits decoding "
     "throughput on Volta-class GPUs. Discuss the roofline model, the "
     "sparse-attention index cost, and expert routing."),
]

KEYS = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
}


def counters():
    text = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    out = dict.fromkeys(KEYS, 0.0)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        for short, full in KEYS.items():
            if line.startswith(full + "{"):
                out[short] = float(line.rsplit(" ", 1)[-1])
    return out


def run(text, out_tok=1024):
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": out_tok,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        for _ in r:
            pass


print("%-7s %8s %8s %10s %9s %9s" %
      ("SHAPE", "DRAFTS", "ACCEPT", "TOK/ROUND", "D_TOK", "ACC_RATE"))
for name, text in SHAPES:
    before = counters()
    run(text)
    after = counters()
    drafts = after["drafts"] - before["drafts"]
    accepted = after["accepted"] - before["accepted"]
    draft_tokens = after["draft_tokens"] - before["draft_tokens"]
    per_round = 1 + (accepted / drafts if drafts else 0.0)
    acc_rate = accepted / draft_tokens if draft_tokens else 0.0
    print("%-7s %8.0f %8.0f %10.2f %9.0f %9.3f" %
          (name, drafts, accepted, per_round, draft_tokens, acc_rate))
