#!/usr/bin/env python3
"""Measure the three-session cache benefit: rotate three long sessions, three
rounds each, and report TTFT per visit.

Round 1 pays the prefill. Rounds 2 and 3 should hit the retained slot state and
return in roughly one decode step, which is the whole point of MULTI_SEQ.
"""
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:18042"
TARGETS = [(60_000, "s60k"), (100_000, "s100k"), (150_000, "s150k")]


def filler(tokens):
    """Deterministic prose that tokenises near one token per three chars.

    Padding is a numbered list so every line is distinct: identical lines would
    let the prefix cache answer from a shorter prefix than the length we claim.
    """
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


def one_request(text, max_tokens, tag):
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
    with urllib.request.urlopen(req, timeout=3600) as r:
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
    total = time.perf_counter() - t0
    return {"tag": tag, "ttft": first or total, "prompt": ptok,
            "completion": ctok, "total": total}


def main():
    prompts = {}
    for target, name in TARGETS:
        prompts[name] = filler(target)
        print(f"{name}: built {len(prompts[name]):,} chars", flush=True)

    rows = []
    for rnd in (1, 2, 3):
        for _, name in TARGETS:
            r = one_request(prompts[name], 24, name)
            r["round"] = rnd
            rows.append(r)
            print(f"round{rnd} {name:7s} prompt={r['prompt']:7,d} "
                  f"ttft={1000*r['ttft']:9.1f} ms  total={r['total']:7.2f} s",
                  flush=True)

    print("\nsummary")
    for _, name in TARGETS:
        sub = [r for r in rows if r["tag"] == name]
        cold = 1000 * sub[0]["ttft"]
        warm = [1000 * r["ttft"] for r in sub[1:]]
        print(f"  {name:7s} cold={cold:9.1f} ms   "
              f"warm={', '.join(f'{w:.1f}' for w in warm)} ms   "
              f"speedup={cold / max(min(warm), 1e-9):6.1f}x")


main()
