#!/usr/bin/env python3
"""5-Dimensional Quality, Vision, Keep-Alive, Anti-Stall, and RAM ZKV1 Offload Verification for TP8."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.client
import io
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path


def _post_json(host: str, port: int, path: str, payload: dict, *, api_key: str = "", timeout: float = 600.0) -> tuple[int, dict, float]:
    raw = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        conn.request("POST", path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        dt = time.perf_counter() - t0
        try:
            data = json.loads(body)
        except Exception:
            data = {"raw": body[:500]}
        return resp.status, data, dt
    finally:
        conn.close()


def _stream_chat(host: str, port: int, payload: dict, *, api_key: str = "", timeout: float = 600.0) -> dict:
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    raw = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    t0 = time.perf_counter()
    first = None
    last = None
    itls: list[float] = []
    chunks: list[str] = []
    usage = {}
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        conn.request("POST", "/v1/chat/completions", body=raw, headers=hdrs)
        resp = conn.getresponse()
        if resp.status != 200:
            return {"ok": False, "status": resp.status, "error": resp.read(500).decode("utf-8", "replace")}
        prev = None
        while True:
            line_b = resp.readline()
            if not line_b:
                break
            line = line_b.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    if prev is not None:
                        itls.append((now - prev) * 1000.0)
                    prev = now
                    last = now
                    chunks.append(piece)
        fin = time.perf_counter()
        if first is None:
            first = fin
        if last is None:
            last = first
        out_toks = int(usage.get("completion_tokens") or 0)
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        cached_toks = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        tps = (out_toks - 1) / (last - first) if out_toks > 1 and last > first else 0.0
        return {
            "ok": True,
            "text": "".join(chunks),
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached_toks,
            "output_tokens": out_toks,
            "ttft_s": round(first - t0, 4),
            "total_s": round(fin - t0, 4),
            "tps": round(tps, 1),
            "itls_ms": itls,
        }
    finally:
        conn.close()


def _make_shapes_png_b64() -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (448, 448), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # 3 red circles
    for cx in (80, 224, 368):
        draw.ellipse((cx - 42, 70, cx + 42, 154), fill=(220, 30, 30), outline=(120, 0, 0), width=3)
    # 2 blue squares
    for cx in (140, 308):
        draw.rectangle((cx - 42, 260, cx + 42, 344), fill=(30, 80, 220), outline=(0, 30, 120), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_ocr_png_b64(label: str = "HF-TP8", expr: str = "19 + 23 = ?") -> str:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (512, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
    except Exception:
        font = ImageFont.load_default()
    draw.text((36, 48), label, fill=(10, 10, 10), font=font)
    draw.text((36, 136), expr, fill=(20, 40, 180), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_vision(host: str, port: int, model: str, api_key: str) -> dict:
    shapes_b64 = _make_shapes_png_b64()
    ocr_b64 = _make_ocr_png_b64()
    r1 = _stream_chat(
        host,
        port,
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{shapes_b64}"}},
                        {"type": "text", "text": "Count the exact number of red circles and blue squares. Answer concisely."},
                    ],
                }
            ],
        },
        api_key=api_key,
    )
    t1 = r1.get("text", "").lower()
    ok1 = r1.get("ok") and ("3" in t1 or "three" in t1) and ("2" in t1 or "two" in t1)

    r2 = _stream_chat(
        host,
        port,
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ocr_b64}"}},
                        {"type": "text", "text": "Read the exact text tag in the image and compute the math expression result."},
                    ],
                }
            ],
        },
        api_key=api_key,
    )
    t2 = r2.get("text", "")
    ok2 = r2.get("ok") and ("HF-TP8" in t2.upper()) and ("42" in t2)

    # 8-way concurrent Vision test (verifying --image-concurrency 8!)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [
            pool.submit(
                _stream_chat,
                host,
                port,
                {
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 64,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{shapes_b64}"}},
                                {"type": "text", "text": f"[img-slot-{i}] How many red circles and blue squares?"},
                            ],
                        }
                    ],
                },
                api_key=api_key,
            )
            for i in range(8)
        ]
        c8_res = [f.result() for f in futs]
    c8_wall = round(time.perf_counter() - t0, 3)
    c8_ok = sum(
        1 for r in c8_res if r.get("ok") and ("3" in r.get("text", "") or "three" in r.get("text", "").lower()) and ("2" in r.get("text", "") or "two" in r.get("text", "").lower())
    )

    return {
        "pass": bool(ok1 and ok2 and c8_ok == 8),
        "shapes": {"ok": ok1, "ttft_s": r1.get("ttft_s"), "text": r1.get("text", "")[:160]},
        "ocr_math": {"ok": ok2, "ttft_s": r2.get("ttft_s"), "text": r2.get("text", "")[:160]},
        "concurrent_8": {"ok_count": c8_ok, "total": 8, "wall_s": c8_wall},
    }


def test_accuracy_and_niah(
    host: str, port: int, model: str, api_key: str, tokenizer_path: str, corpus_path: Path
) -> dict:
    results = {}

    # 1. Exact math (347 * 829 = 287663, 2^20 mod 97 = 6, 1000000 mod 97 = 27)
    r_math = _stream_chat(
        host, port,
        {
            "model": model, "temperature": 0, "max_tokens": 1024,
            "messages": [{"role": "user", "content": "Compute exact integer answers for: (1) 347 * 829, (2) 2^20 mod 97, (3) 1000000 mod 97. Reply with the three integers."}],
        },
        api_key=api_key,
    )
    results["math"] = {
        "ok": r_math.get("ok") and "287663" in r_math.get("text", "").replace(",", "") and "6" in r_math.get("text", "") and "27" in r_math.get("text", ""),
        "tps": r_math.get("tps"),
        "text": r_math.get("text", "")[:180],
    }

    # 2. Combinatorics derangement D(5)=44
    r_comb = _stream_chat(
        host, port,
        {
            "model": model, "temperature": 0, "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "How many derangements D(5) exist for 5 distinct letters? Answer concisely with the exact integer."}],
        },
        api_key=api_key,
    )
    results["derangement"] = {
        "ok": r_comb.get("ok") and "44" in r_comb.get("text", ""),
        "tps": r_comb.get("tps"),
        "text": r_comb.get("text", "")[:160],
    }

    # 3. Executable Python code (merge_intervals)
    r_code = _stream_chat(
        host, port,
        {
            "model": model, "temperature": 0, "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Write ONLY a Python function `def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:` inside a ```python block that merges overlapping/touching intervals and returns them sorted. Handle empty input."}],
        },
        api_key=api_key,
    )
    code_ok = False
    code_txt = r_code.get("text", "")
    m = re.search(r"```python\s*(.*?)```", code_txt, re.S)
    if m:
        ns: dict = {}
        try:
            exec(m.group(1), ns)
            fn = ns["merge_intervals"]
            assert [tuple(x) for x in fn([])] == []
            assert [tuple(x) for x in fn([(1, 3), (2, 6), (8, 10), (10, 12)])] == [(1, 6), (8, 12)]
            assert [tuple(x) for x in fn([(5, 7), (1, 2), (2, 5)])] == [(1, 7)]
            code_ok = True
        except Exception:
            code_ok = False
    results["python_exec"] = {"ok": code_ok, "tps": r_code.get("tps")}

    # 4. JSON mode
    st_j, d_j, dt_j = _post_json(
        host, port, "/v1/chat/completions",
        {
            "model": model, "temperature": 0, "max_tokens": 128,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": 'Return valid JSON with keys "gpu" ("RTX PRO 5000") and "tp" (8).'}],
        },
        api_key=api_key,
    )
    json_ok = False
    if st_j == 200:
        try:
            parsed = json.loads(d_j["choices"][0]["message"]["content"])
            json_ok = parsed.get("tp") == 8 and "5000" in str(parsed.get("gpu", ""))
        except Exception:
            pass
    results["json_mode"] = {"ok": json_ok, "lat_s": round(dt_j, 3)}

    # 5. Tool calling
    st_t, d_t, dt_t = _post_json(
        host, port, "/v1/chat/completions",
        {
            "model": model, "temperature": 0, "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_gpu_temp",
                        "description": "Query temperature of a GPU index",
                        "parameters": {
                            "type": "object",
                            "properties": {"gpu_id": {"type": "integer"}},
                            "required": ["gpu_id"],
                        },
                    },
                }
            ],
            "messages": [{"role": "user", "content": "Check the temperature of GPU 3 using the tool."}],
        },
        api_key=api_key,
    )
    tool_ok = False
    if st_t == 200:
        tcs = d_t["choices"][0]["message"].get("tool_calls") or []
        if tcs and tcs[0]["function"]["name"] == "get_gpu_temp":
            args = json.loads(tcs[0]["function"]["arguments"])
            tool_ok = int(args.get("gpu_id", -1)) == 3
    results["tool_calling"] = {"ok": tool_ok, "lat_s": round(dt_t, 3)}

    # 6. Chinese quality
    r_zh = _stream_chat(
        host, port,
        {
            "model": model, "temperature": 0, "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "用两句话简洁解释为什么 PCIe 多卡张量并行中通信延迟很关键。"}],
        },
        api_key=api_key,
    )
    results["chinese"] = {
        "ok": r_zh.get("ok") and len(r_zh.get("text", "").strip()) >= 20,
        "tps": r_zh.get("tps"),
        "text": r_zh.get("text", "")[:140],
    }

    # 7. NIAH 64K / 128K / 1M (exact needle retrieval at 50% depth)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    ids = tok.encode(corpus_path.read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)
    while len(ids) < 1_060_000:
        ids = ids + ids

    for label, ctx_len in (("niah_64k", 65536), ("niah_128k", 131072), ("niah_1m", 1040000)):
        code = f"TP8-NEEDLE-{uuid.uuid4().hex[:8].upper()}"
        half = (ctx_len - 256) // 2
        part_a = tok.decode(ids[:half])
        part_b = tok.decode(ids[half : 2 * half])
        needle = f"\n\n[CONFIDENTIAL RECORD] The secret verification passcode for {label} is: {code}\n\n"
        prompt = (
            f"[Nonce {uuid.uuid4().hex[:6]}]\n"
            + part_a
            + needle
            + part_b
            + f"\n\nWhat is the exact secret verification passcode for {label} mentioned in the CONFIDENTIAL RECORD above? Reply with ONLY the passcode."
        )
        r_n = _stream_chat(
            host, port,
            {
                "model": model, "temperature": 0, "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": prompt}],
            },
            api_key=api_key,
            timeout=900.0,
        )
        results[label] = {
            "ok": r_n.get("ok") and code in r_n.get("text", ""),
            "prompt_tokens": r_n.get("prompt_tokens"),
            "ttft_s": r_n.get("ttft_s"),
            "text": r_n.get("text", "").strip()[:100],
        }

    results["pass"] = all(v["ok"] for v in results.values())
    return results


def test_keepalive_latency(host: str, port: int, model: str, api_key: str) -> dict:
    """Measure /v1/models and back-to-back streaming chat over HTTP/1.1 Keep-Alive vs Connection: close."""
    hdrs = {"Accept-Encoding": "identity"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"

    # Connection: close baseline /v1/models (5x) vs Persistent Keep-Alive /v1/models (5x)
    close_models_ms = []
    close_ports = set()
    close_hdrs = {**hdrs, "Connection": "close"}
    for _ in range(6):
        c_tmp = http.client.HTTPConnection(host, port, timeout=10)
        try:
            t0 = time.perf_counter()
            c_tmp.request("GET", "/v1/models", headers=close_hdrs)
            resp = c_tmp.getresponse()
            _ = resp.read()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if c_tmp.sock is not None:
                try:
                    close_ports.add(c_tmp.sock.getsockname()[1])
                except OSError:
                    pass
            close_models_ms.append(round(dt_ms, 3))
        finally:
            c_tmp.close()

    # Persistent Keep-Alive /v1/models (5x)
    conn = http.client.HTTPConnection(host, port, timeout=10)
    ka_models_ms = []
    ports_seen = set()
    try:
        for _ in range(6):
            t0 = time.perf_counter()
            conn.request("GET", "/v1/models", headers=hdrs)
            resp = conn.getresponse()
            _ = resp.read()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if conn.sock is not None:
                ports_seen.add(conn.sock.getsockname()[1])
            ka_models_ms.append(round(dt_ms, 3))
    finally:
        conn.close()

    # Persistent Keep-Alive streaming chat (5x)
    conn = http.client.HTTPConnection(host, port, timeout=60)
    ka_chat_hdr_ms = []
    ka_chat_tot_ms = []
    chat_ports = set()
    payload = json.dumps({
        "model": model, "temperature": 0, "max_tokens": 16, "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Reply with OK."}],
    }).encode("utf-8")
    chat_hdrs = {**hdrs, "Content-Type": "application/json", "Connection": "keep-alive"}
    try:
        for _ in range(6):
            t0 = time.perf_counter()
            conn.request("POST", "/v1/chat/completions", body=payload, headers=chat_hdrs)
            resp = conn.getresponse()
            t_hdr = (time.perf_counter() - t0) * 1000.0
            _ = resp.read()
            t_tot = (time.perf_counter() - t0) * 1000.0
            if conn.sock is not None:
                chat_ports.add(conn.sock.getsockname()[1])
            ka_chat_hdr_ms.append(round(t_hdr, 2))
            ka_chat_tot_ms.append(round(t_tot, 2))
    finally:
        conn.close()

    return {
        "pass": len(ports_seen) == 1 and len(chat_ports) == 1,
        "models_reused_single_socket": len(ports_seen) == 1,
        "models_keepalive_5x_ms": ka_models_ms[1:],
        "models_close_5x_ms": close_models_ms[1:],
        "chat_sse_reused_single_socket": len(chat_ports) == 1,
        "chat_sse_hdr_5x_ms": ka_chat_hdr_ms[1:],
        "chat_sse_total_5x_ms": ka_chat_tot_ms[1:],
    }


def test_anti_stall(host: str, port: int, model: str, api_key: str, tokenizer_path: str, corpus_path: Path) -> dict:
    """Measure active decoder ITL while injecting a cold 64K prefill on the same TP8 instance."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    ids = tok.encode(corpus_path.read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)
    while len(ids) < 70_000:
        ids = ids + ids
    p64 = f"[Inject-{uuid.uuid4().hex[:8]}]\n" + tok.decode(ids[:65200]) + "\nSummarize the module in one sentence."

    def run_decode():
        return _stream_chat(
            host, port,
            {
                "model": model, "temperature": 0, "max_tokens": 1024, "ignore_eos": True,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "Write a detailed step-by-step guide to distributed systems consensus algorithms including Paxos and Raft."}],
            },
            api_key=api_key,
        )

    def inject_64k():
        time.sleep(0.6)
        return _stream_chat(
            host, port,
            {
                "model": model, "temperature": 0, "max_tokens": 16,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": p64}],
            },
            api_key=api_key,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fd = pool.submit(run_decode)
        fp = pool.submit(inject_64k)
        rd = fd.result()
        rp = fp.result()

    itls = sorted(rd.get("itls_ms") or [])
    p50 = round(statistics.median(itls), 2) if itls else 0.0
    p99 = round(itls[int(0.99 * (len(itls) - 1))], 2) if itls else 0.0
    mx = round(max(itls), 2) if itls else 0.0
    over_250 = sum(1 for x in itls if x > 250.0)
    return {
        "pass": bool(rd.get("ok") and rp.get("ok")),
        "decode_tps": rd.get("tps"),
        "itl_p50_ms": p50,
        "itl_p99_ms": p99,
        "itl_max_ms": mx,
        "stalls_over_250ms": over_250,
        "injected_64k_ttft_s": rp.get("ttft_s"),
    }


def _swap_used_mib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("SwapTotal:"):
            st = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            sf = int(line.split()[1])
    return round((st - sf) / 1024.0, 2)


def test_ram_zkv1_offload(
    host: str, port: int, metrics_port: int, model: str, api_key: str, tokenizer_path: str, corpus_path: Path,
    evict_target_tokens: int,
) -> dict:
    """Prove 128K prompt cold -> GPU hot -> physical eviction -> DRAM ZKV1 restore with Swap Δ=0."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    ids = tok.encode(corpus_path.read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)
    while len(ids) < 270_000:
        ids = ids + ids

    swap_before = _swap_used_mib()
    secret = f"RAM-ZKV1-TP8-{uuid.uuid4().hex[:8].upper()}"
    body_128k = tok.decode(ids[:130_500])
    target_prompt = (
        f"[ZKV1-Target-{uuid.uuid4().hex[:6]}] Secret code: {secret}\n"
        + body_128k
        + "\nWhat is the exact Secret code at the top? Reply ONLY with the code."
    )

    # 1. Cold 128K
    r_cold = _stream_chat(
        host, port,
        {"model": model, "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
         "messages": [{"role": "user", "content": target_prompt}]},
        api_key=api_key,
    )
    # 2. Hot GPU hit
    r_hot = _stream_chat(
        host, port,
        {"model": model, "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
         "messages": [{"role": "user", "content": target_prompt}]},
        api_key=api_key,
    )

    # 3. Flush past GPU KV capacity using 256K unique chunks (concurrently in waves of 8 for speed)
    flush_body = tok.decode(ids[:261_000])
    n_flush = max(16, int(evict_target_tokens // 261_000) + 4)
    flushed_toks = 0
    for start in range(0, n_flush, 8):
        batch = range(start, min(n_flush, start + 8))
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(
                    _stream_chat, host, port,
                    {"model": model, "temperature": 0, "max_tokens": 1, "chat_template_kwargs": {"enable_thinking": False},
                     "messages": [{"role": "user", "content": f"[Evict-{uuid.uuid4().hex[:8]}-{i}]\n" + flush_body}]},
                    api_key=api_key,
                )
                for i in batch
            ]
            for f in futs:
                res = f.result()
                if res.get("ok"):
                    flushed_toks += res.get("prompt_tokens", 0)

    # Give background CopyEngine a moment to finish draining
    time.sleep(2.0)

    # 4. Restore from DRAM ZKV1!
    r_restore = _stream_chat(
        host, port,
        {"model": model, "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
         "messages": [{"role": "user", "content": target_prompt}]},
        api_key=api_key,
    )
    swap_after = _swap_used_mib()

    # Scrape ZKV1 compression metrics from /metrics
    zkv1_metrics = {}
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{host}:{metrics_port}/metrics", timeout=5) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
        for line in txt.splitlines():
            if any(k in line for k in ("prefix_cache", "zkv1", "compress", "offload", "restore", "engram", "kv_")):
                if not line.startswith("#"):
                    k, _, v = line.rpartition(" ")
                    zkv1_metrics[k] = v
    except Exception:
        pass

    speedup = round(r_cold["ttft_s"] / max(1e-4, r_restore["ttft_s"]), 2) if r_cold.get("ok") and r_restore.get("ok") else 0.0
    secret_ok = secret in r_restore.get("text", "")
    hit_ok = r_restore.get("cached_tokens", 0) > 100_000
    return {
        "pass": bool(secret_ok and hit_ok and speedup >= 3.0 and (swap_after - swap_before) <= 1.0),
        "cold_128k_ttft_s": r_cold.get("ttft_s"),
        "hot_gpu_ttft_s": r_hot.get("ttft_s"),
        "flushed_tokens": flushed_toks,
        "dram_restore_ttft_s": r_restore.get("ttft_s"),
        "dram_restore_speedup_x": speedup,
        "restore_cached_tokens": r_restore.get("cached_tokens"),
        "restore_prompt_tokens": r_restore.get("prompt_tokens"),
        "secret_verified": secret_ok,
        "swap_delta_mib": round(swap_after - swap_before, 2),
        "metrics_sample": dict(list(zkv1_metrics.items())[:25]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="5-Dim TP8 Verification Suite")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--metrics-port", type=int, default=30000)
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--tokenizer", default="/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--corpus", default="/data/bench/coding-corpus.txt")
    ap.add_argument("--api-key", default=os.environ.get("ROUTER_API_KEY", ""))
    ap.add_argument("--evict-tokens", type=int, default=30_000_000, help="Tokens to flush to force GPU KV eviction")
    ap.add_argument("--skip-ram-offload", action="store_true")
    ap.add_argument("--out", default="/data/hyperflare/logs/validation_tp8_results.json")
    args = ap.parse_args()

    out = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "port": args.port, "model": args.model}
    print("=== [1/5] HTTP/1.1 Keep-Alive Latency Proof ===", flush=True)
    out["keepalive"] = test_keepalive_latency(args.host, args.port, args.model, args.api_key)
    print(json.dumps(out["keepalive"], ensure_ascii=False), flush=True)

    print("=== [2/5] Vision (2/2 + 8-way concurrent) ===", flush=True)
    out["vision"] = test_vision(args.host, args.port, args.model, args.api_key)
    print(json.dumps(out["vision"], ensure_ascii=False), flush=True)

    print("=== [3/5] Accuracy + Tool + JSON + NIAH (64K/128K/1M) ===", flush=True)
    out["accuracy"] = test_accuracy_and_niah(
        args.host, args.port, args.model, args.api_key, args.tokenizer, Path(args.corpus)
    )
    print(json.dumps(out["accuracy"], ensure_ascii=False), flush=True)

    print("=== [4/5] Anti-Stall (64K cold prefill injection during active decode) ===", flush=True)
    out["anti_stall"] = test_anti_stall(
        args.host, args.port, args.model, args.api_key, args.tokenizer, Path(args.corpus)
    )
    print(json.dumps(out["anti_stall"], ensure_ascii=False), flush=True)

    if not args.skip_ram_offload:
        print(f"=== [5/5] RAM ZKV1 Offload Eviction & Restore Proof (flush ~{args.evict_tokens:,} tok) ===", flush=True)
        out["ram_offload"] = test_ram_zkv1_offload(
            args.host, args.port, args.metrics_port, args.model, args.api_key,
            args.tokenizer, Path(args.corpus), args.evict_tokens,
        )
        print(json.dumps(out["ram_offload"], ensure_ascii=False), flush=True)

    out["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["all_pass"] = all(
        out[k].get("pass", True) for k in ("keepalive", "vision", "accuracy", "anti_stall", "ram_offload") if k in out
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== VALIDATION COMPLETE (all_pass={out['all_pass']}) -> {args.out} ===", flush=True)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
