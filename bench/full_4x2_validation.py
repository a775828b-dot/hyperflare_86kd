#!/usr/bin/env python3
"""Comprehensive post-launch verification & benchmark suite for HyperFlare 4+4 on TF500.

Covers all 5 acceptance dimensions via `:8000/v1` (zero client changes):
  1. Speed matrix across concurrency 1..32 and context lengths (8K, 32K, 64K, 128K, 256K)
     matching `xtier_86kd` two-phase cold prefill + concurrent decode methodology.
  2. Real RAM KV offload verification (`--prefix-cache-memory 200G` x 2 + GPU rANS `GKV1`):
     cold prefill -> GPU warm hit -> >GPU-capacity eviction wave -> RAM restore TTFT + needle accuracy + Swap==0.
  3. Anti-stall interleaving gate (long cold prefill injected during active decode -> ITL P50/P99/Max).
  4. Accuracy / anti-degradation battery ("精度校验不降智"):
     greedy temperature=0.0 SHA-256 determinism, arithmetic/modular math, combinatorics,
     executable Python coding test, 64K/128K Needle-in-a-Haystack, Chinese quality, JSON mode, tool calling.
  5. Multimodal Vision verification ("视觉校验"):
     dynamically rendered PNG shapes/colors/count + OCR/visual math tested across both TP4 instances.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid


def _headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def _post_json(
    url: str, payload: dict, api_key: str, timeout: float = 300.0
) -> tuple[dict, dict[str, str], float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=_headers(api_key), method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout) as resp:
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        raw = resp.read()
    elapsed = time.perf_counter() - t0
    return json.loads(raw), hdrs, elapsed


def _stream_chat(
    url: str,
    payload: dict,
    api_key: str,
    timeout: float = 900.0,
) -> dict:
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=_headers(api_key), method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    token_times: list[float] = []
    usage: dict = {}
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    resp_headers: dict[str, str] = {}
    resp_model = ""
    try:
        with opener.open(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                chunk = line[6:]
                if not chunk or chunk == "[DONE]":
                    continue
                try:
                    evt = json.loads(chunk)
                except ValueError:
                    continue
                if not resp_model and isinstance(evt.get("model"), str):
                    resp_model = evt["model"]
                if isinstance(evt.get("usage"), dict):
                    usage = evt["usage"]
                choices = evt.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if c or r:
                        token_times.append(time.perf_counter())
                        if c:
                            content_parts.append(c)
                        if r:
                            reasoning_parts.append(r)
        t_end = time.perf_counter()
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        cached_tokens = int(
            ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
            or usage.get("cached_tokens")
            or 0
        )
        out_tokens = int(usage.get("completion_tokens") or len(token_times))
        first = token_times[0] if token_times else None
        last = token_times[-1] if token_times else None
        ttft_s = (first - t0) if first is not None else (t_end - t0)
        itls_ms = [
            (token_times[i] - token_times[i - 1]) * 1000.0
            for i in range(1, len(token_times))
        ]
        decode_s = (last - first) if (first is not None and last is not None and last > first) else 0.0
        decode_tps = ((out_tokens - 1) / decode_s) if (decode_s > 0.005 and out_tokens >= 2) else 0.0
        tpot_ms = (1000.0 * decode_s / (out_tokens - 1)) if (decode_s > 0.005 and out_tokens >= 2) else 0.0
        return {
            "ok": True,
            "started": t0,
            "first": first or t_end,
            "last": last or t_end,
            "finished": t_end,
            "elapsed_s": round(t_end - t0, 4),
            "ttft_s": round(ttft_s, 4),
            "tpot_ms": round(tpot_ms, 2),
            "decode_tps": round(decode_tps, 2),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "output_tokens": out_tokens,
            "chunks": len(token_times),
            "itl_p50_ms": round(statistics.median(itls_ms), 2) if itls_ms else None,
            "itl_p99_ms": round(_pct(itls_ms, 0.99), 2) if itls_ms else None,
            "itl_max_ms": round(max(itls_ms), 2) if itls_ms else None,
            "stalls_gt_250ms": sum(1 for x in itls_ms if x > 250.0),
            "backend_port": resp_headers.get("x-tf500-backend-port", ""),
            "dp_route": resp_headers.get("x-tf500-dp-route", ""),
            "resp_model": resp_model,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
        }
    except Exception as exc:
        return {
            "ok": False,
            "started": t0,
            "finished": time.perf_counter(),
            "error": str(exc)[:300],
        }


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


class CorpusBuilder:
    """Build exact-token prompts using the local DeepSeek-V4.1-Flash tokenizer."""

    def __init__(self, tokenizer_path: str, corpus_path: str):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        p = Path(corpus_path)
        if p.is_file() and p.stat().st_size > 100_000:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        else:
            raw = (
                "Distributed systems coordinate state machines across replicated shards using "
                "deterministic Raft logs, non-blocking DMA transfers, and radix prefix trees.\n"
            ) * 80_000
        # Encode up to ~320K tokens once so slicing any context length is instant
        ids = self.tokenizer.encode(raw[:3_000_000], add_special_tokens=False)
        while len(ids) < 300_000:
            ids = ids + ids
        self._ids = ids

    def slice_tokens(self, n_tokens: int, offset: int = 0) -> str:
        n = max(64, int(n_tokens))
        start = offset % max(1, len(self._ids) - n - 1)
        return self.tokenizer.decode(self._ids[start : start + n], skip_special_tokens=True)


def run_accuracy_suite(chat_url: str, api_key: str, model: str, corpus: CorpusBuilder) -> dict:
    """Run deterministic accuracy & anti-degradation checks ('精度校验不降智')."""
    out: dict[str, dict] = {}

    # 1. Greedy determinism (temperature=0.0) SHA-256 bit-for-bit match
    p_det = {
        "model": model,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": "Explain how consistent hashing minimizes key movement when adding a node. Give a concise 5-point technical summary.",
            }
        ],
    }
    r1 = _stream_chat(chat_url, p_det, api_key)
    r2 = _stream_chat(chat_url, p_det, api_key)
    h1 = hashlib.sha256((r1.get("content") or "").encode("utf-8")).hexdigest()[:16]
    h2 = hashlib.sha256((r2.get("content") or "").encode("utf-8")).hexdigest()[:16]
    out["greedy_temp0_determinism"] = {
        "pass": bool(r1.get("ok") and r2.get("ok") and r1.get("content") and r1["content"] == r2["content"]),
        "sha256_pair": [h1, h2],
        "resp_model": r1.get("resp_model"),
        "decode_tps": r1.get("decode_tps"),
        "output_tokens": r1.get("output_tokens"),
    }

    # 2. Exact arithmetic & modular math
    p_math = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Compute both values exactly and end your final line with `ANS: <v1>, <v2>`:\n"
                    "1) 347 * 829\n"
                    "2) 2^20 mod 97"
                ),
            }
        ],
    }
    rm = _stream_chat(chat_url, p_math, api_key)
    m_text = (rm.get("content") or "") + "\n" + (rm.get("reasoning") or "")
    # 347 * 829 = 287663; 2^20 = 1048576 = 10810 * 97 + 6 -> 2^20 mod 97 = 6
    out["math_exact"] = {
        "pass": bool("287663" in m_text and re.search(r"\b6\b", rm.get("content") or m_text)),
        "content_tail": (rm.get("content") or "")[-180:],
        "decode_tps": rm.get("decode_tps"),
    }

    # 3. Combinatorics / reasoning (derangements D(5) = 44)
    p_comb = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Five distinct letters are placed into five addressed envelopes at random. "
                    "How many permutations leave NO letter in its own addressed envelope (derangements D(5))? "
                    "Give the exact integer."
                ),
            }
        ],
    }
    rc = _stream_chat(chat_url, p_comb, api_key)
    c_body = rc.get("content") or ""
    out["combinatorics_derangement_d5"] = {
        "pass": bool(re.search(r"\b44\b", c_body)),
        "content_tail": c_body[-180:],
        "decode_tps": rc.get("decode_tps"),
    }

    # 4. Executable Python coding check (write merge_intervals and run real unit tests)
    p_code = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a Python function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` "
                    "that merges all overlapping intervals and returns them sorted by start. "
                    "Handle empty input, single interval, touching endpoints [1,2],[2,3] -> [1,3], and unsorted input. "
                    "Output ONLY a ```python ... ``` code block."
                ),
            }
        ],
    }
    rk = _stream_chat(chat_url, p_code, api_key)
    code_txt = rk.get("content") or ""
    m_block = re.search(r"```python\s*(.*?)```", code_txt, re.S)
    code_src = m_block.group(1) if m_block else code_txt
    exec_ok = False
    exec_err = ""
    try:
        ns: dict = {}
        exec(code_src, ns)
        fn = ns["merge_intervals"]
        assert fn([]) == []
        assert fn([[5, 7]]) == [[5, 7]]
        assert fn([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
        assert fn([[4, 5], [1, 4]]) == [[1, 5]]
        assert fn([[5, 6], [1, 2], [2, 3], [1, 4]]) == [[1, 4], [5, 6]]
        exec_ok = True
    except Exception as exc:
        exec_err = str(exc)
    out["python_code_exec_verify"] = {
        "pass": exec_ok,
        "error": exec_err,
        "decode_tps": rk.get("decode_tps"),
    }

    # 5. Long-context Needle-in-a-Haystack (64K and 128K)
    for ctx_k in (64, 128):
        needle = f"ORBIT-{ctx_k}K-{uuid.uuid4().hex[:8].upper()}"
        half = (ctx_k * 1024 - 256) // 2
        part_a = corpus.slice_tokens(half, offset=ctx_k * 137)
        part_b = corpus.slice_tokens(half, offset=ctx_k * 137 + half + 500)
        prompt = (
            f"{part_a}\n\n"
            f"[CRITICAL AUDIT RECORD]: The secret vault verification token is {needle}.\n\n"
            f"{part_b}\n\n"
            "Question: What is the exact secret vault verification token mentioned in the CRITICAL AUDIT RECORD above? "
            "Reply with ONLY the token."
        )
        rn = _stream_chat(
            chat_url,
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": prompt}],
            },
            api_key,
            timeout=300.0,
        )
        ans = (rn.get("content") or "") + " " + (rn.get("reasoning") or "")
        out[f"niah_{ctx_k}k"] = {
            "pass": needle in ans,
            "needle": needle,
            "prompt_tokens": rn.get("prompt_tokens"),
            "ttft_s": rn.get("ttft_s"),
            "sample": (rn.get("content") or "")[:120],
        }

    # 6. Chinese technical clarity & anti-repetition check
    p_zh = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": "用简洁准确的中文分 3 点说明双路服务器 NUMA 绑核对 2×TP4 PCIe 推理性能的意义。",
            }
        ],
    }
    rz = _stream_chat(chat_url, p_zh, api_key)
    zh_text = rz.get("content") or ""
    # Check non-empty, contains Chinese + key concepts, and no degenerate repetition loop
    has_zh = len(re.findall(r"[\u4e00-\u9fff]", zh_text)) >= 40
    has_terms = any(k in zh_text for k in ("NUMA", "UPI", "内存", "带宽", "延迟", "PCIe"))
    words = zh_text.split()
    no_loop = not (len(zh_text) > 100 and len(set(zh_text[i : i + 12] for i in range(0, len(zh_text) - 12, 12))) < 4)
    out["chinese_quality"] = {
        "pass": bool(rz.get("ok") and has_zh and has_terms and no_loop),
        "chars": len(zh_text),
        "decode_tps": rz.get("decode_tps"),
        "preview": zh_text[:140],
    }

    # 7. JSON structured output mode (tracks #530 speed & validity)
    p_json = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": 'Return a valid JSON object with keys "status" ("ok"), "count" (3), and "values" ([10, 20, 30]).',
            }
        ],
    }
    rj = _stream_chat(chat_url, p_json, api_key)
    json_ok = False
    try:
        parsed = json.loads(rj.get("content") or "")
        json_ok = parsed.get("status") == "ok" and parsed.get("count") == 3 and parsed.get("values") == [10, 20, 30]
    except Exception:
        json_ok = False
    out["json_mode"] = {
        "pass": json_ok,
        "ttft_s": rj.get("ttft_s"),
        "decode_tps": rj.get("decode_tps"),
        "sample": (rj.get("content") or "")[:140],
    }

    # 8. OpenAI tool calling check
    p_tool = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_gpu_temp",
                    "description": "Query GPU temperature in Celsius by index.",
                    "parameters": {
                        "type": "object",
                        "properties": {"gpu_id": {"type": "integer"}},
                        "required": ["gpu_id"],
                    },
                },
            }
        ],
        "messages": [{"role": "user", "content": "Check the temperature of GPU 3 using the tool."}],
    }
    try:
        rt_json, _, rt_lat = _post_json(chat_url, p_tool, api_key, timeout=90.0)
        msg = rt_json["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        tc_ok = False
        if tcs:
            fn = tcs[0].get("function") or {}
            args = json.loads(fn.get("arguments") or "{}")
            tc_ok = fn.get("name") == "get_gpu_temp" and int(args.get("gpu_id", -1)) == 3
        out["tool_calling"] = {
            "pass": tc_ok,
            "lat_s": round(rt_lat, 3),
            "tool_calls": tcs[:1],
        }
    except Exception as exc:
        out["tool_calling"] = {"pass": False, "error": str(exc)[:200]}

    return out


def _make_shapes_png_b64() -> str:
    """Render 640x360 crisp image: 3 red circles on the left, 2 blue squares on the right."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 360), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # 3 red circles on left
    for cy in (80, 180, 280):
        draw.ellipse((70, cy - 35, 140, cy + 35), fill=(220, 30, 30), outline=(120, 0, 0), width=3)
    # 2 blue squares on right
    for cy in (120, 240):
        draw.rectangle((450, cy - 40, 530, cy + 40), fill=(30, 80, 220), outline=(0, 30, 120), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_ocr_math_png_b64() -> str:
    """Render 640x240 high-contrast card with crisp text 'CODE: HF-86KD' and '17 + 25 = ?'."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (640, 240), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = None
    for fpath in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fpath).is_file():
            font = ImageFont.truetype(fpath, 52)
            break
    if font is None:
        font = ImageFont.load_default()
    draw.rectangle((12, 12, 628, 228), outline=(20, 20, 20), width=4)
    draw.text((40, 45), "CODE: HF-86KD", fill=(10, 10, 10), font=font)
    draw.text((40, 130), "17 + 25 = ?", fill=(10, 10, 180), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_vision_suite(chat_url: str, api_key: str, model: str) -> dict:
    """Verify real visual understanding (shapes/colors/counts + OCR/arithmetic) via :8000."""
    img1 = _make_shapes_png_b64()
    img2 = _make_ocr_math_png_b64()

    # Run both concurrently so 2xTP4 router dispatches across both instances!
    p1 = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Count the shapes in this image by color and shape. "
                            "Answer concisely in the format: `<N> red circles, <M> blue squares`."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img1}"}},
                ],
            }
        ],
    }
    p2 = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Read the exact CODE shown in this image and solve the addition problem shown below it.",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img2}"}},
                ],
            }
        ],
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_stream_chat, chat_url, p1, api_key, 120.0)
        f2 = pool.submit(_stream_chat, chat_url, p2, api_key, 120.0)
        r1 = f1.result()
        r2 = f2.result()

    t1 = ((r1.get("content") or "") + " " + (r1.get("reasoning") or "")).lower()
    t2 = (r2.get("content") or "") + " " + (r2.get("reasoning") or "")
    v1_ok = bool(
        r1.get("ok")
        and ("3" in t1 or "three" in t1)
        and "red" in t1
        and ("circle" in t1 or "round" in t1)
        and ("2" in t1 or "two" in t1)
        and "blue" in t1
        and ("square" in t1 or "rect" in t1)
    )
    v2_ok = bool(r2.get("ok") and "HF-86KD" in t2.upper() and "42" in t2)
    return {
        "shapes_color_count": {
            "pass": v1_ok,
            "backend_port": r1.get("backend_port"),
            "ttft_s": r1.get("ttft_s"),
            "sample": (r1.get("content") or "")[:160],
        },
        "ocr_and_math": {
            "pass": v2_ok,
            "backend_port": r2.get("backend_port"),
            "ttft_s": r2.get("ttft_s"),
            "sample": (r2.get("content") or "")[:160],
        },
    }


def run_anti_stall_gate(chat_url: str, api_key: str, model: str, corpus: CorpusBuilder) -> dict:
    """Measure incumbent decode ITL while a 64K cold prefill hits the same cluster."""
    cold_64k = f"INTRUDER-{uuid.uuid4().hex[:8]}: " + corpus.slice_tokens(65000, offset=12345)
    p_inc = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": "Write a detailed 450-word technical walkthrough of TCP BBR congestion control and pacing.",
            }
        ],
    }
    p_int = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": cold_64k + "\nSay OK."}],
    }
    # Test both via :8000 (2xTP4) AND directly on :30001 (same TP4 instance, hardest case!)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_inc = pool.submit(_stream_chat, chat_url, p_inc, api_key, 300.0)
        time.sleep(0.4)
        f_int = pool.submit(_stream_chat, chat_url, p_int, api_key, 300.0)
        inc_8000 = f_inc.result()
        int_8000 = f_int.result()

    # Same-instance direct test on :30001
    direct_url = "http://127.0.0.1:30001/v1/chat/completions"
    cold_64k_b = f"INTRUDER-SAME-{uuid.uuid4().hex[:8]}: " + corpus.slice_tokens(65000, offset=22345)
    p_int_b = dict(p_int, messages=[{"role": "user", "content": cold_64k_b + "\nSay OK."}])
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_inc2 = pool.submit(_stream_chat, direct_url, p_inc, "", 300.0)
        time.sleep(0.4)
        f_int2 = pool.submit(_stream_chat, direct_url, p_int_b, "", 300.0)
        inc_same = f_inc2.result()
        int_same = f_int2.result()

    return {
        "via_8000_cluster": {
            "inc_port": inc_8000.get("backend_port"),
            "int_port": int_8000.get("backend_port"),
            "inc_itl_p50_ms": inc_8000.get("itl_p50_ms"),
            "inc_itl_p99_ms": inc_8000.get("itl_p99_ms"),
            "inc_itl_max_ms": inc_8000.get("itl_max_ms"),
            "inc_stalls_gt_250ms": inc_8000.get("stalls_gt_250ms"),
            "inc_decode_tps": inc_8000.get("decode_tps"),
            "int_ttft_s": int_8000.get("ttft_s"),
        },
        "same_tp4_instance_30001": {
            "inc_itl_p50_ms": inc_same.get("itl_p50_ms"),
            "inc_itl_p99_ms": inc_same.get("itl_p99_ms"),
            "inc_itl_max_ms": inc_same.get("itl_max_ms"),
            "inc_stalls_gt_250ms": inc_same.get("stalls_gt_250ms"),
            "inc_decode_tps": inc_same.get("decode_tps"),
            "int_ttft_s": int_same.get("ttft_s"),
        },
    }


def _scrape_flare_metrics(port: int) -> dict[str, float]:
    """Read Prometheus /metrics from a Flare instance if available."""
    out: dict[str, float] = {}
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
        for line in txt.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    except Exception:
        pass
    return out


def _mem_snapshot() -> dict:
    """Capture Swap usage and flare process RSS in GiB."""
    snap: dict = {}
    try:
        free_out = subprocess.check_output(["free", "-b"], text=True)
        for line in free_out.splitlines():
            if line.startswith("Mem:"):
                parts = line.split()
                snap["mem_avail_gib"] = round(int(parts[6]) / (1024**3), 2)
            elif line.startswith("Swap:"):
                parts = line.split()
                snap["swap_used_mib"] = round(int(parts[2]) / (1024**2), 2)
        ps_out = subprocess.check_output(["ps", "-eo", "pid,rss,args"], text=True)
        flare_rss = []
        for line in ps_out.splitlines():
            if "/bin/flare" in line and "run" in line:
                parts = line.split(None, 2)
                flare_rss.append({"pid": int(parts[0]), "rss_gib": round(int(parts[1]) / (1024**2), 2)})
        snap["flare_procs"] = flare_rss
    except Exception as exc:
        snap["error"] = str(exc)
    return snap


def run_ram_kv_offload_proof(
    model: str,
    corpus: CorpusBuilder,
    target_port: int = 30001,
    gpu_kv_tokens_per_inst: int = 10_600_000,
    evict_multiplier: float = 1.25,
) -> dict:
    """Prove end-to-end VRAM -> RAM (200G MemoryStore + GPU rANS) -> VRAM restore.

    Sends a unique 128K target prompt P0 with an embedded secret needle directly to one
    instance (`:30001`), verifies cold TTFT and GPU-warm TTFT, then drives >1.25x GPU KV
    capacity of distinct filler prompts through the SAME instance to force physical eviction
    of P0 from GPU VRAM into the 200G RAM MemoryStore, and finally re-queries P0 to prove:
      1) RAM restore TTFT is dramatically faster than cold prefill,
      2) cached_tokens remains ~128K after full GPU pool turnover,
      3) lossless GKV1 decompression reproduces the exact hidden needle,
      4) Swap stays 0 MiB and RAM RSS reflects the offload store.
    """
    url = f"http://127.0.0.1:{target_port}/v1/chat/completions"
    run_tag = uuid.uuid4().hex[:8].upper()
    needle = f"RAM-KV-PROOF-{run_tag}"
    target_tokens = 128 * 1024 - 256
    half = target_tokens // 2
    p0_body = (
        f"TARGET-P0-{run_tag}:\n"
        + corpus.slice_tokens(half, offset=777)
        + f"\n\n[RAM OFFLOAD PROOF KEY]: {needle}\n\n"
        + corpus.slice_tokens(half, offset=777 + half + 1000)
    )

    m_before = _scrape_flare_metrics(target_port)
    mem_before = _mem_snapshot()

    # Step A: Cold prefill of Turn 1 (P0) — HyperFlare saves continuation-state + paged-latent checkpoint at turn end
    turn1_user = {"role": "user", "content": p0_body + "\nReply READY."}
    r_cold = _stream_chat(
        url,
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [turn1_user],
        },
        "",
        timeout=300.0,
    )
    turn1_asst = {"role": "assistant", "content": r_cold.get("content") or "READY."}

    # Step B: Immediate multi-turn GPU-warm hit of P0 (exact Turn-1 prefix preserved!)
    r_gpu_warm = _stream_chat(
        url,
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [turn1_user, turn1_asst, {"role": "user", "content": "Reply WARM."}],
        },
        "",
        timeout=300.0,
    )

    # Step C: Drive > evict_multiplier * gpu_kv_tokens_per_inst distinct filler tokens through target_port
    # Use 128K unique prompts in concurrent waves of 8 so eviction runs at full ~28-33K tok/s (~5-6 min)
    evict_target_tokens = int(gpu_kv_tokens_per_inst * evict_multiplier)
    chunk_tok = 128 * 1024 - 512
    n_fillers = max(4, math.ceil(evict_target_tokens / chunk_tok))
    filler_base = corpus.slice_tokens(chunk_tok, offset=50000)

    def _send_filler(idx: int) -> tuple[bool, int]:
        # Unique prefix at the VERY START ensures zero prefix-cache sharing across fillers
        content = f"EVICT-WAVE-{run_tag}-SLOT-{idx:04d}-{uuid.uuid4().hex}: " + filler_base + "\nSay X."
        res = _stream_chat(
            url,
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 1,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": content}],
            },
            "",
            timeout=600.0,
        )
        return bool(res.get("ok")), int(res.get("prompt_tokens") or 0)

    t_evict0 = time.perf_counter()
    evict_ok = 0
    evict_tokens_sent = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ok, ptoks in pool.map(_send_filler, range(n_fillers)):
            if ok:
                evict_ok += 1
                evict_tokens_sent += ptoks
    evict_s = time.perf_counter() - t_evict0

    # Step D: Multi-turn follow-up on P0 asking for the hidden needle (must restore Turn-1 checkpoint from 200G DRAM -> GPU!)
    r_ram_restore = _stream_chat(
        url,
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                turn1_user,
                turn1_asst,
                {
                    "role": "user",
                    "content": "What is the exact RAM OFFLOAD PROOF KEY above? Reply with ONLY the key.",
                },
            ],
        },
        "",
        timeout=300.0,
    )

    m_after = _scrape_flare_metrics(target_port)
    mem_after = _mem_snapshot()

    # Extract interesting prefix/cache/offload metric deltas
    metric_deltas = {}
    for k, v in m_after.items():
        if any(w in k.lower() for w in ("prefix", "cache", "kv", "offload", "memory", "compress", "evict", "restore")):
            bv = m_before.get(k, 0.0)
            if v != bv or v > 0:
                metric_deltas[k] = {"before": bv, "after": v, "delta": round(v - bv, 4)}

    needle_ok = needle in ((r_ram_restore.get("content") or "") + " " + (r_ram_restore.get("reasoning") or ""))
    cold_ttft = r_cold.get("ttft_s") or 0.0
    ram_ttft = r_ram_restore.get("ttft_s") or 0.0
    speedup = round(cold_ttft / ram_ttft, 2) if (cold_ttft > 0 and ram_ttft > 0) else 0.0
    ram_cached = int(r_ram_restore.get("cached_tokens") or 0)
    swap_delta_mib = round(
        mem_after.get("swap_used_mib", 0.0) - mem_before.get("swap_used_mib", 0.0), 2
    )
    dram_restores_delta = int(
        round(
            metric_deltas.get('flare_host_cache_restores_total{tier="dram"}', {}).get("delta", 0.0)
        )
    )
    dram_bytes_in_delta = int(
        round(metric_deltas.get("flare_host_cache_bytes_in_total", {}).get("delta", 0.0))
    )

    return {
        "target_port": target_port,
        "gpu_kv_capacity_assumed": gpu_kv_tokens_per_inst,
        "evict_tokens_sent": evict_tokens_sent,
        "evict_prompts_ok": f"{evict_ok}/{n_fillers}",
        "evict_wall_s": round(evict_s, 2),
        "cold_prefill": {
            "prompt_tokens": r_cold.get("prompt_tokens"),
            "cached_tokens": r_cold.get("cached_tokens"),
            "ttft_s": r_cold.get("ttft_s"),
        },
        "gpu_warm_hit": {
            "prompt_tokens": r_gpu_warm.get("prompt_tokens"),
            "cached_tokens": r_gpu_warm.get("cached_tokens"),
            "ttft_s": r_gpu_warm.get("ttft_s"),
        },
        "ram_restore_after_gpu_eviction": {
            "prompt_tokens": r_ram_restore.get("prompt_tokens"),
            "cached_tokens": ram_cached,
            "ttft_s": r_ram_restore.get("ttft_s"),
            "speedup_vs_cold": speedup,
            "needle_exact_match": needle_ok,
            "dram_restores_delta": dram_restores_delta,
            "dram_bytes_in_delta": dram_bytes_in_delta,
            "sample": (r_ram_restore.get("content") or "")[:120],
        },
        "swap_delta_mib": swap_delta_mib,
        "mem_before": mem_before,
        "mem_after": mem_after,
        "metric_deltas": metric_deltas,
        "pass": bool(
            evict_tokens_sent > gpu_kv_tokens_per_inst
            and needle_ok
            and (dram_restores_delta > 0 or ram_cached > 100_000 or speedup >= 2.0)
            and swap_delta_mib < 50.0
        ),
    }


def run_two_phase_cell(
    chat_url: str,
    api_key: str,
    model: str,
    corpus: CorpusBuilder,
    ctx_tokens: int,
    concurrency: int,
    output_tokens: int = 256,
) -> dict:
    """Two-phase benchmark cell matching `xtier_86kd` methodology via `:8000/v1`.

    Phase 1: `concurrency` unique prompts with `max_tokens=1` -> Cold Prefill total & per-stream tok/s.
    Phase 2: Exact same `concurrency` prompts (sticky-routed to their warmed instance!) with
             `max_tokens=output_tokens` -> Concurrent Decode total & per-stream tok/s + ITL/TPOT.
    """
    cell_id = uuid.uuid4().hex[:8]
    base_text = corpus.slice_tokens(max(128, ctx_tokens - 64), offset=(ctx_tokens * 3 + concurrency * 17))
    prompts = [
        f"CELL-{cell_id}-CTX{ctx_tokens}-C{concurrency}-SLOT{i:03d}: {base_text}\n"
        f"Write a long, continuous, numbered technical specification for subsystem {i} (at least 400 words)."
        for i in range(concurrency)
    ]

    def _call(idx: int, max_tok: int) -> dict:
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tok,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompts[idx]}],
        }
        return _stream_chat(chat_url, payload, api_key, timeout=900.0)

    # Phase 1: Cold Prefill
    t_p0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        p1 = list(pool.map(lambda i: _call(i, 1), range(concurrency)))
    p1_wall = time.perf_counter() - t_p0
    p1_ok = [r for r in p1 if r.get("ok")]

    p1_total_prompt = sum(r["prompt_tokens"] for r in p1_ok)
    p1_total_cached = sum(r["cached_tokens"] for r in p1_ok)
    p1_cold_tok = max(0, p1_total_prompt - p1_total_cached)
    prefill_total_tps = round(p1_total_prompt / p1_wall, 1) if p1_wall > 0 and p1_ok else 0.0
    prefill_per_stream_tps = round(
        statistics.mean(r["prompt_tokens"] / max(0.001, r["ttft_s"]) for r in p1_ok), 1
    ) if p1_ok else 0.0
    p1_ports = {}
    for r in p1_ok:
        bp = r.get("backend_port") or "unknown"
        p1_ports[bp] = p1_ports.get(bp, 0) + 1

    # Phase 2: Warm Concurrent Decode
    t_d0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        p2 = list(pool.map(lambda i: _call(i, output_tokens), range(concurrency)))
    p2_wall = time.perf_counter() - t_d0
    p2_ok = [r for r in p2 if r.get("ok")]

    p2_out_tokens = sum(r["output_tokens"] for r in p2_ok)
    p2_prompt_tokens = sum(r["prompt_tokens"] for r in p2_ok)
    p2_cached_tokens = sum(r["cached_tokens"] for r in p2_ok)
    # Concurrent decode window: earliest first-token to latest last-token (matches xtier_86kd)
    if p2_ok:
        win_start = min(r["first"] for r in p2_ok)
        win_end = max(r["last"] for r in p2_ok)
        win_s = max(0.01, win_end - win_start)
        decode_window_tps = round(p2_out_tokens / win_s, 1)
        # Overlap window (all streams decoding simultaneously)
        ov_start = max(r["first"] for r in p2_ok)
        ov_end = min(r["last"] for r in p2_ok)
        per_stream_tps = [r["decode_tps"] for r in p2_ok if r["decode_tps"] > 0]
        decode_single_med = round(statistics.median(per_stream_tps), 1) if per_stream_tps else 0.0
        decode_sum_single = round(sum(per_stream_tps), 1) if per_stream_tps else 0.0
        tpot_p50 = round(statistics.median(r["tpot_ms"] for r in p2_ok if r["tpot_ms"] > 0), 2) if per_stream_tps else 0.0
        ttft_p50 = round(statistics.median(r["ttft_s"] for r in p2_ok), 3)
        itl_p99s = [r["itl_p99_ms"] for r in p2_ok if r.get("itl_p99_ms") is not None]
        itl_p99_med = round(statistics.median(itl_p99s), 2) if itl_p99s else None
        p2_ports = {}
        for r in p2_ok:
            bp = r.get("backend_port") or "unknown"
            p2_ports[bp] = p2_ports.get(bp, 0) + 1
    else:
        decode_window_tps = decode_single_med = decode_sum_single = tpot_p50 = ttft_p50 = 0.0
        itl_p99_med = None
        ov_start = ov_end = 0.0
        p2_ports = {}

    return {
        "ctx_tokens": ctx_tokens,
        "concurrency": concurrency,
        "phase1_ok": f"{len(p1_ok)}/{concurrency}",
        "phase1_wall_s": round(p1_wall, 3),
        "phase1_prompt_tokens_avg": round(p1_total_prompt / len(p1_ok)) if p1_ok else 0,
        "phase1_cold_tokens": p1_cold_tok,
        "prefill_total_tps": prefill_total_tps,
        "prefill_single_tps": prefill_per_stream_tps,
        "phase1_ports": p1_ports,
        "phase2_ok": f"{len(p2_ok)}/{concurrency}",
        "phase2_wall_s": round(p2_wall, 3),
        "phase2_cache_hit_pct": round(100.0 * p2_cached_tokens / max(1, p2_prompt_tokens), 1),
        "phase2_out_tokens_avg": round(p2_out_tokens / len(p2_ok)) if p2_ok else 0,
        "decode_window_tps": decode_window_tps,
        "decode_sum_single_tps": decode_sum_single,
        "decode_single_med_tps": decode_single_med,
        "decode_tpot_p50_ms": tpot_p50,
        "decode_warm_ttft_p50_s": ttft_p50,
        "decode_itl_p99_med_ms": itl_p99_med,
        "phase2_overlap_s": round(max(0.0, ov_end - ov_start), 3),
        "phase2_ports": p2_ports,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Full HyperFlare 4+4 validation & benchmark suite")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key-file", default="/data/xtier-86kd-console/proxy-api-key")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--tokenizer", default="/data/models/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--corpus", default="/data/bench/sglang-corpus.txt")
    ap.add_argument("--gpu-kv-per-inst", type=int, default=10_600_000)
    ap.add_argument("--skip-ram-evict", action="store_true")
    ap.add_argument("--only-ram-evict", action="store_true")
    ap.add_argument("--skip-matrix", action="store_true")
    ap.add_argument("--matrix", default="8192:1,4,8,16,32;32768:1,4,8,16,32;65536:1,8,16,32;131072:1,8,16,32;262144:1,8,16,32")
    ap.add_argument("--output-tokens", type=int, default=256)
    ap.add_argument("--out", default="/data/hyperflare/logs/validation-4x2-results.json")
    args = ap.parse_args()

    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file else ""
    chat_url = args.base_url.rstrip("/") + "/chat/completions"

    print("[1/5] Loading tokenizer & corpus...", flush=True)
    corpus = CorpusBuilder(args.tokenizer, args.corpus)

    report: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": args.base_url,
        "model": args.model,
        "mem_start": _mem_snapshot(),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    def _save():
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.only_ram_evict:
        print("[2/5] Running Vision verification (shapes/colors/counts + OCR/math)...", flush=True)
        report["vision"] = run_vision_suite(chat_url, api_key, args.model)
        print(json.dumps(report["vision"], indent=2, ensure_ascii=False), flush=True)
        _save()

        print("[3/5] Running Accuracy / Anti-Degradation suite...", flush=True)
        report["accuracy"] = run_accuracy_suite(chat_url, api_key, args.model, corpus)
        print(json.dumps(report["accuracy"], indent=2, ensure_ascii=False), flush=True)
        _save()

        print("[4/5] Running Anti-Stall Interleaving gate (64K intruder)...", flush=True)
        report["anti_stall"] = run_anti_stall_gate(chat_url, api_key, args.model, corpus)
        print(json.dumps(report["anti_stall"], indent=2, ensure_ascii=False), flush=True)
        _save()

    if not args.skip_matrix and not args.only_ram_evict:
        print("[5a/5] Running Two-Phase Speed Matrix (1..32 x 8K..256K)...", flush=True)
        cells = []
        for spec in args.matrix.split(";"):
            spec = spec.strip()
            if not spec:
                continue
            ctx_s, cs_s = spec.split(":")
            ctx = int(ctx_s)
            for c in [int(x) for x in cs_s.split(",") if x.strip()]:
                print(f"  -> ctx={ctx} C={c} ...", flush=True)
                cell = run_two_phase_cell(
                    chat_url, api_key, args.model, corpus, ctx, c, output_tokens=args.output_tokens
                )
                cells.append(cell)
                report["speed_matrix"] = cells
                _save()
                print(
                    f"     P总={cell['prefill_total_tps']} P单={cell['prefill_single_tps']} | "
                    f"D窗={cell['decode_window_tps']} D单={cell['decode_single_med_tps']} "
                    f"hit={cell['phase2_cache_hit_pct']}% ports={cell['phase2_ports']}",
                    flush=True,
                )
        report["speed_matrix"] = cells
        _save()

    if not args.skip_ram_evict:
        print(
            f"[5b/5] Running Real RAM KV Offload Eviction->Restore Proof "
            f"(target :30001, gpu_kv={args.gpu_kv_per_inst})...",
            flush=True,
        )
        report["ram_kv_offload"] = run_ram_kv_offload_proof(
            args.model,
            corpus,
            target_port=30001,
            gpu_kv_tokens_per_inst=args.gpu_kv_per_inst,
        )
        print(json.dumps(report["ram_kv_offload"], indent=2, ensure_ascii=False), flush=True)

    report["mem_end"] = _mem_snapshot()
    _save()
    print(f"=== VALIDATION_SAVED: {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
