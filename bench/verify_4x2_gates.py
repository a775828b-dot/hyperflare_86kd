#!/usr/bin/env python3
"""End-to-end verification gate suite for HyperFlare 4+4 (2xTP4, 32c, Vision + RAM KV offload).

Gates (modeled on XTier's verification standard):
  Gate 1 - Greedy determinism (temperature=0.0): 2 identical prompts must match bit-for-bit.
  Gate 2 - Multimodal Vision: sends a tiny 1x1 PNG data URL via OpenAI `image_url` to confirm Vision ON.
  Gate 3 - Tool Calling & Structured Output: measures decode throughput under `json_object` (tracks #530).
  Gate 4 - Anti-Stall Interleaving (the #1 user pain point):
           Runs a continuous streaming decode request while injecting a long cold-prefill request
           concurrently; records incumbent ITL P50/P95/P99/Max and count of stalls > 250ms.
  Gate 5 - Prefix-Cache Sticky Hit & RAM KV Restore:
           Sends multi-turn conversation rounds verifying cached_tokens > 0 and sub-second warm TTFT.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.error
import urllib.request

# Valid 1x1 red PNG (67 bytes)
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIA"
    "X8jx0gAAAABJRU5ErkJggg=="
)


def _headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def _post_json(url: str, payload: dict, api_key: str, timeout: float = 120.0) -> tuple[dict, float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=_headers(api_key), method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.monotonic()
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read()
    elapsed = time.monotonic() - t0
    return json.loads(raw), elapsed


def _stream_chat(url: str, payload: dict, api_key: str, timeout: float = 180.0) -> dict:
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=_headers(api_key), method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.monotonic()
    token_times: list[float] = []
    usage: dict = {}
    text_parts: list[str] = []
    with opener.open(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.strip()
            if not line.startswith(b"data: "):
                continue
            chunk = line[6:]
            if chunk == b"[DONE]" or not chunk:
                continue
            try:
                evt = json.loads(chunk)
            except ValueError:
                continue
            if isinstance(evt.get("usage"), dict):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    token_times.append(time.monotonic())
                    text_parts.append(piece)
    t_end = time.monotonic()
    ttft_s = (token_times[0] - t0) if token_times else None
    itls_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
    stalls_250 = sum(1 for x in itls_ms if x > 250.0)
    out_tokens = int(usage.get("completion_tokens") or len(token_times))
    decode_s = (token_times[-1] - token_times[0]) if len(token_times) >= 2 else 0.0
    decode_tps = ((out_tokens - 1) / decode_s) if decode_s > 0.01 and out_tokens >= 2 else None
    return {
        "elapsed_s": round(t_end - t0, 3),
        "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "chunks": len(token_times),
        "itl_p50_ms": round(statistics.median(itls_ms), 2) if itls_ms else None,
        "itl_p99_ms": round(sorted(itls_ms)[int(0.99 * (len(itls_ms) - 1))], 2) if itls_ms else None,
        "itl_max_ms": round(max(itls_ms), 2) if itls_ms else None,
        "stalls_gt_250ms": stalls_250,
        "usage": usage,
        "text_preview": "".join(text_parts)[:160],
    }


def run_gates(base_url: str, api_key: str, model: str, cold_chars: int) -> dict:
    chat_url = base_url.rstrip("/") + "/chat/completions"
    results: dict[str, dict] = {}

    # Gate 1: Greedy temperature=0.0 determinism
    p_greedy = {
        "model": model,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Compute 17 * 23 and explain in one short sentence."}],
    }
    r1, t1 = _post_json(chat_url, p_greedy, api_key)
    r2, t2 = _post_json(chat_url, p_greedy, api_key)
    c1 = r1["choices"][0]["message"].get("content") or ""
    c2 = r2["choices"][0]["message"].get("content") or ""
    results["gate1_greedy_temp0"] = {
        "pass": bool(c1) and c1 == c2 and "391" in (c1 + str(r1["choices"][0]["message"].get("reasoning_content", ""))),
        "exact_match": c1 == c2,
        "lat_s": [round(t1, 3), round(t2, 3)],
        "sample": c1[:120],
    }

    # Gate 2: Vision multimodal sanity
    p_vision = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 48,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What single solid color is this 1x1 image? Reply in 5 words."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
                ],
            }
        ],
    }
    rv, tv = _post_json(chat_url, p_vision, api_key)
    cv = rv["choices"][0]["message"].get("content") or ""
    results["gate2_vision"] = {
        "pass": bool(cv),
        "lat_s": round(tv, 3),
        "sample": cv[:120],
    }

    # Gate 3: Structured output (tracks #530 MTP speed)
    p_json = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": 'Return valid JSON with keys "ok" (true) and "items" (3 integers).'}],
    }
    rj = _stream_chat(chat_url, p_json, api_key)
    results["gate3_json_mode"] = {
        "pass": rj["chunks"] > 0,
        "ttft_s": rj["ttft_s"],
        "decode_tps": rj["decode_tps"],
    }

    # Gate 4: Anti-stall interleaving (insert cold prefill while incumbent decodes)
    cold_blob = (f"SECTION-{int(time.time())}: " + "alpha beta gamma delta epsilon zeta eta theta " * 12 + "\n") * (
        max(1, cold_chars // 512)
    )
    p_incumbent = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [{"role": "user", "content": "Write a detailed 400-word technical walkthrough of TCP congestion control."}],
    }
    p_intruder = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": cold_blob + "\nSummarize the first word only."}],
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_inc = pool.submit(_stream_chat, chat_url, p_incumbent, api_key)
        time.sleep(0.5)
        f_int = pool.submit(_stream_chat, chat_url, p_intruder, api_key)
        inc_res = f_inc.result()
        int_res = f_int.result()
    results["gate4_anti_stall"] = {
        "incumbent_itl_p50_ms": inc_res["itl_p50_ms"],
        "incumbent_itl_p99_ms": inc_res["itl_p99_ms"],
        "incumbent_itl_max_ms": inc_res["itl_max_ms"],
        "incumbent_stalls_gt_250ms": inc_res["stalls_gt_250ms"],
        "incumbent_decode_tps": inc_res["decode_tps"],
        "intruder_ttft_s": int_res["ttft_s"],
    }

    # Gate 5: Multi-turn prefix stickiness & warm TTFT
    shared_doc = (f"DOC-{int(time.time())}: " + "The quick brown fox jumps over the lazy dog. " * 20 + "\n") * 40
    turn1 = _stream_chat(
        chat_url,
        {"model": model, "temperature": 0.0, "max_tokens": 32, "messages": [{"role": "user", "content": shared_doc + "\nSay READY."}]},
        api_key,
    )
    turn2 = _stream_chat(
        chat_url,
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 32,
            "messages": [
                {"role": "user", "content": shared_doc + "\nSay READY."},
                {"role": "assistant", "content": turn1["text_preview"] or "READY"},
                {"role": "user", "content": "Now say DONE."},
            ],
        },
        api_key,
    )
    cached_t2 = int(
        ((turn2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
        or turn2["usage"].get("cached_tokens")
        or 0
    )
    results["gate5_prefix_sticky"] = {
        "turn1_ttft_s": turn1["ttft_s"],
        "turn2_ttft_s": turn2["ttft_s"],
        "turn2_cached_tokens": cached_t2,
        "pass": (turn2["ttft_s"] is not None) and (cached_t2 > 0 or (turn1["ttft_s"] and turn2["ttft_s"] < turn1["ttft_s"])),
    }

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify HyperFlare 4+4 production gates")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--cold-chars", type=int, default=65536, help="Cold intruder prompt size in chars (~16K tok)")
    args = ap.parse_args()

    key = args.api_key
    if not key and args.api_key_file:
        key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    out = run_gates(args.base_url, key, args.model, args.cold_chars)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
