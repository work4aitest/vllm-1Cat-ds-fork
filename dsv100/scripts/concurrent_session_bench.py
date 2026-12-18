#!/usr/bin/env python3
"""Measure the multi-slot session-cache benefit the way the engine's design
requires: three long sessions ALIVE AT THE SAME TIME, taking turns, each
request streamed to completion.

Why the serial rotation measured 1.1x: `V41SchedulerMultiSeq.begin_step`
rotates among *running* requests. A request that finishes is forgotten, so a
serial bench never has three sessions alive and can never exercise the slots.
The reference measurement holds the chats together (docs/levers.md:211).

Protocol per round: open all three requests concurrently, each with its own
thread and its own streaming response. The scheduler then interleaves them one
step at a time. Round 1 pays prefill; rounds 2-3 should return from the
retained KV.

usage: concurrent_session_bench.py [rounds] [sizes...]
"""
import json
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:18042"
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
SIZES = [int(x) for x in sys.argv[2:]] or [60_000, 100_000, 150_000]


def filler(tokens, salt):
    """Distinct per-session prose. The salt keeps the three sessions from
    sharing a prefix, so each one's cache is its own."""
    lines = []
    chars = 0
    i = 0
    while chars < tokens * 3.4:
        line = (
            f"Session {salt} fact {i}: the recorded sample at step {i} shows "
            f"the measured value {(i * 7919 + salt * 104729) % 100000} with "
            f"tolerance {i % 13}.\n"
        )
        lines.append(line)
        chars += len(line)
        i += 1
    return "".join(lines)


def one_request(text, max_tokens, tag, round_no, out):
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
    ptok = ctok = 0
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                u = ev.get("usage") or {}
                if u:
                    ptok = u.get("prompt_tokens", ptok) or ptok
                    ctok = u.get("completion_tokens", ctok) or ctok
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    if (d.get("content") or d.get("reasoning_content")) and first is None:
                        first = time.perf_counter() - t0
        out[tag] = {
            "tag": tag, "round": round_no,
            "ttft": first if first is not None else time.perf_counter() - t0,
            "prompt": ptok, "completion": ctok,
            "total": time.perf_counter() - t0, "err": None,
        }
    except Exception as exc:  # noqa: BLE001 - bench must report, not crash
        out[tag] = {
            "tag": tag, "round": round_no, "ttft": float("nan"),
            "prompt": ptok, "completion": ctok,
            "total": time.perf_counter() - t0, "err": f"{type(exc).__name__}: {exc}",
        }


def main():
    prompts = {}
    for idx, size in enumerate(SIZES):
        prompts[size] = filler(size, idx + 1)
        print(f"s{size // 1000}k: built {len(prompts[size]):,} chars", flush=True)

    rows = []
    for rnd in range(1, ROUNDS + 1):
        out = {}
        threads = [
            threading.Thread(
                target=one_request,
                args=(prompts[size], 24, f"s{size // 1000}k", rnd, out),
            )
            for size in SIZES
        ]
        wall0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - wall0
        for size in SIZES:
            tag = f"s{size // 1000}k"
            r = out.get(tag) or {}
            rows.append(r)
            err = r.get("err")
            if err:
                print(f"round{rnd} {tag:7s} FAILED {err}", flush=True)
            else:
                print(
                    f"round{rnd} {tag:7s} prompt={r['prompt']:7,d} "
                    f"ttft={1000 * r['ttft']:9.1f} ms  total={r['total']:7.2f} s",
                    flush=True,
                )
        print(f"  round{rnd} wall={wall:.2f} s", flush=True)

    print("\nsummary (concurrent hold)")
    for size in SIZES:
        tag = f"s{size // 1000}k"
        sub = [r for r in rows if r.get("tag") == tag and not r.get("err")]
        if len(sub) < 2:
            print(f"  {tag:7s} insufficient data ({len(sub)} clean rows)")
            continue
        cold = 1000 * sub[0]["ttft"]
        warm = [1000 * r["ttft"] for r in sub[1:]]
        print(
            f"  {tag:7s} cold={cold:9.1f} ms   "
            f"warm={', '.join(f'{w:.1f}' for w in warm)} ms   "
            f"speedup={cold / max(min(warm), 1e-9):6.1f}x"
        )


main()
