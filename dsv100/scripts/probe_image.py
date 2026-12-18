"""Send one image request to the live server and report what comes back.

The server auto-discovers mmproj-*.gguf beside the first shard, so the vision
config is loaded whether or not we ask for it. What this probe establishes is
whether the *serving path* accepts image content parts end to end: the chat
completion route, the processor, and the multimodal budget.

A tiny PNG is generated in-process so the probe needs no asset on disk.
"""
import base64
import json
import struct
import sys
import urllib.error
import urllib.request
import zlib

BASE = "http://127.0.0.1:18042"


def make_png(width=64, height=64, rgb=(200, 30, 30)):
    """Minimal RGB PNG: no dependencies, deterministic bytes."""

    def chunk(tag, data):
        payload = tag + data
        return (struct.pack(">I", len(data)) + payload
                + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF))

    raw = b""
    for _ in range(height):
        raw += b"\x00" + bytes(rgb) * width
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def post(path, payload, timeout=300):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        return e.code, body
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def main():
    png = base64.b64encode(make_png()).decode()
    data_uri = f"data:image/png;base64,{png}"

    print("=== /v1/models ===")
    try:
        with urllib.request.urlopen(BASE + "/v1/models", timeout=30) as r:
            print(json.dumps(json.loads(r.read()), indent=2)[:600])
    except Exception as e:
        print(f"failed: {e}")

    print("\n=== image request (chat completions) ===")
    payload = {
        "model": "deepseek-v4.1-flash",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What colour is this image? One word."},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }],
        "max_tokens": 24,
        "temperature": 0,
    }
    status, body = post("/v1/chat/completions", payload)
    print(f"status={status}")
    if isinstance(body, dict):
        ch = body.get("choices", [{}])[0]
        msg = ch.get("message", {})
        print("content:", repr(msg.get("content"))[:300])
        print("usage:", body.get("usage"))
    else:
        print("error body:", str(body)[:1200])

    print("\n=== text-only control ===")
    payload2 = {
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 8,
        "temperature": 0,
    }
    status2, body2 = post("/v1/chat/completions", payload2)
    print(f"status={status2}")
    if isinstance(body2, dict):
        print("content:", repr(body2.get("choices", [{}])[0].get("message", {}).get("content"))[:200])
    else:
        print("error body:", str(body2)[:600])


main()
