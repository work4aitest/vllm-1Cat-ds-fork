#!/usr/bin/env bash
# longctx.sh: check that the service actually accepts long prompts, at the
# lengths where the packed-KV path changes behaviour.
#
# Usage: longctx.sh [port] [tokens...]     (default: 8192 65536 262144)
#
# The reason this is a separate script: max_model_len 524288 is a promise, and
# the packed-KV hot ring (VLLM_V41_KV_HOT_POSITIONS) plus the chunked-prefill
# path only engage past a few thousand tokens. A short smoke request exercises
# none of it.
#
# Each length is sent once, greedy, no sampling, thinking off, with max_tokens
# small: what is being measured is whether prefill survives, not the answer.
set -uo pipefail

PORT=${1:-18042}
shift || true
LENGTHS=${*:-"8192 65536 262144"}
URL="http://127.0.0.1:$PORT/v1/chat/completions"
PY=${PY:-/opt/dsv100-engine/.venv-pp2/bin/python}
[ -x "$PY" ] || PY=python3

PORT="$PORT" LENGTHS="$LENGTHS" "$PY" - <<'PY'
import json, os, sys, time, urllib.request

port = os.environ["PORT"]
lengths = [int(x) for x in os.environ["LENGTHS"].split()]
url = "http://127.0.0.1:%s/v1/chat/completions" % port

# The filler tokenizes at about 0.86 tokens per whitespace word, so ask for more
# words than the target token count and let the tokenizer land near it. The exact
# count is read back from the usage block, which is what the table reports.
FILLER = "The quick brown fox jumps over the lazy dog while the engine hums. "
TOKENS_PER_WORD = 0.86

def make(tokens):
    words = int(tokens / TOKENS_PER_WORD) + 1
    reps = words // len(FILLER.split()) + 1
    return FILLER * reps

print("%-9s %9s %9s %10s %10s %s" % ("REQ_TOK", "P_TOK", "C_TOK", "PREFILL_s", "TOK/S", "RESULT"))
print("-" * 68)
bad = 0
for want in lengths:
    text = make(want) + "\n\nReply with the single word DONE."
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 8,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    ptok = ctok = 0
    err = None
    try:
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
    except Exception as e:
        err = "%s: %s" % (type(e).__name__, e)
    t_end = time.perf_counter()

    if err:
        print("%-9d %9s %9s %10s %10s %s" % (want, "-", "-", "-", "-", "FAIL " + err[:60]))
        bad += 1
        continue
    prefill = (t_first or t_end) - t0
    decode = max(t_end - (t_first or t0), 1e-9)
    rate = (ctok - 1) / decode if ctok > 1 else 0.0
    print("%-9d %9d %9d %10.2f %10.2f %s"
          % (want, ptok, ctok, prefill, rate, "OK" if ctok else "no tokens"))
    if not ctok:
        bad += 1

sys.exit(1 if bad else 0)
PY
