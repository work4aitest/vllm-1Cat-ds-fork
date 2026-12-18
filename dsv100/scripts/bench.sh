#!/usr/bin/env bash
# bench.sh: measure prefill latency and decode throughput of the local
# DeepSeek-V4.1-Flash service so tuning changes can be compared to a baseline.
#
# Usage: bench.sh [port] [tag]
#   port defaults to 18042; tag labels the row (e.g. baseline, mbt16384).
#   OUT overrides the TSV path.
#
# Requests stream, so time-to-first-token is the prefill cost and the remaining
# span is decode. Both come from the same request instead of being inferred from
# the OpenAI usage block, which cannot separate the two.
#
# Greedy decoding and thinking off keep every run on the same computation.
set -uo pipefail

PORT=${1:-18042}
TAG=${2:-run}
OUT=${OUT:-/opt/dsv100-engine/run-pp2/state/bench-${TAG}.tsv}
PY=${PY:-/opt/dsv100-engine/.venv-pp2/bin/python}
[ -x "$PY" ] || PY=python3
# Tokens to generate per request. The upstream tables use 1,024 out; a shorter
# budget makes the (tokens-1)/(last-first) arithmetic noisy and under-reports.
OUT_TOK=${OUT_TOK:-1024}

# /health answers 200 with an EMPTY body, so match the status code: a body
# sniff here rejected a live server. --max-time turns a hung socket into 000.
code=$(curl -sS --max-time 5 -o /dev/null -w '%{http_code}' \
  "http://127.0.0.1:$PORT/health" 2>/dev/null) || code=000
case "$code" in
  200) : ;;
  *) echo "bench: 127.0.0.1:$PORT is not serving (health=$code); start it first" >&2; exit 1 ;;
esac

[ -f "$OUT" ] || printf 'tag\tshape\tprompt_tok\tcompletion_tok\tttft_ms\tdecode_tok_s\n' > "$OUT"

printf '%-10s %-7s %9s %9s %9s %11s\n' TAG SHAPE P_TOK C_TOK TTFT_ms TOK/S
printf '%s\n' "---------------------------------------------------------------"

# One python process drives all three shapes: sequential requests, one connection
# reused, and the timing taken from the byte stream itself.
TAG="$TAG" PORT="$PORT" OUT="$OUT" OUT_TOK="$OUT_TOK" "$PY" - <<'PY'
import json, os, sys, time, urllib.request

port = os.environ["PORT"]
tag = os.environ["TAG"]
out = os.environ["OUT"]
OUT_TOK = int(os.environ.get("OUT_TOK") or 1024)
url = "http://127.0.0.1:%s/v1/chat/completions" % port

# The prompt shapes follow the upstream benchmark, which measures 1,024 tokens out
# per request and reports decode as (tokens-1)/(last-first). A shape that stops
# early (a short JSON object ends at 33 tokens) produces a sample too short for
# that arithmetic to mean anything, so each prompt asks for a body that cannot
# finish inside the budget, and stop is disabled by ignore_eos.
shapes = [
    ("code", "Write a complete Python module implementing a red-black tree with "
             "insert, delete, lookup and in-order traversal. Include type hints, "
             "docstrings, and a worked example at the end."),
    ("json", 'Return a JSON array of 200 objects, each with keys "id", "name", '
             '"tags", "score" and "readings" (three numeric values). Emit the '
             'entries as a single flat array, no prose, no wrapping object.'),
    ("prose", "Write a long essay on why memory bandwidth, not compute, limits "
              "decoding throughput on Volta-class GPUs. Discuss the roofline "
              "model, the sparse-attention index cost, and expert routing."),
]

rows = []
for shape, text in shapes:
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
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})

    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    ptok = ctok = 0
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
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
                    delta = ch.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        chunks += 1
                        if t_first is None:
                            t_first = time.perf_counter()
    except Exception as e:
        print("%-10s %-7s  request failed: %s: %s" % (tag, shape, type(e).__name__, e))
        rows.append((tag, shape, 0, 0, 0.0, 0.0))
        continue

    t_end = time.perf_counter()
    ttft_ms = ((t_first or t_end) - t0) * 1000.0
    decode_s = max(t_end - (t_first or t0), 1e-9)
    # The usage block is authoritative for counts; when it is absent fall back to
    # the number of content chunks, which equals one token per event here.
    n_out = ctok or chunks
    rate = (n_out - 1) / decode_s if n_out > 1 else 0.0
    rows.append((tag, shape, ptok or 0, n_out, ttft_ms, rate))
    print("%-10s %-7s %9d %9d %9.1f %11.2f"
          % (tag, shape, ptok or 0, n_out, ttft_ms, rate))

with open(out, "a") as f:
    for r in rows:
        f.write("%s\t%s\t%d\t%d\t%.1f\t%.2f\n" % r)

if any(r[3] == 0 for r in rows):
    print("\nbench: at least one request produced no tokens", file=sys.stderr)
    sys.exit(1)
print("\nrows appended to %s" % out)
PY
