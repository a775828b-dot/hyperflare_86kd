#!/usr/bin/env python3
"""Fast 4-point TP8 runtime tuning probe (8Kx1, 32Kx8, 32Kx16, 32Kx32) + step-latency scraper."""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import re
import socket
import statistics
import time
import urllib.request
import uuid
from pathlib import Path

from transformers import AutoTokenizer

SUFFIX = (
    "\n\nBased on the codebase above, implement a complete production Python module "
    "with full classes, type annotations, docstrings, edge-case error handling, and "
    "an exhaustive unittest test suite without omitting any implementation details."
)


def scrape_metrics(host: str, port: int) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    rounds: dict[tuple[int, int], int] = {}
    emitted: dict[tuple[int, int], int] = {}
    step_sum: dict[str, float] = {}
    step_cnt: dict[str, int] = {}
    preemptions = 0
    try:
        with opener.open(f"http://{host}:{port}/metrics", timeout=5) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
        for line in txt.splitlines():
            m = re.match(
                r'^flare_speculative_(rounds|emitted_tokens)_total\{batch="(\d+)",width="(\d+)"\}\s+(\d+)',
                line,
            )
            if m:
                kind, b, w, val = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
                (rounds if kind == "rounds" else emitted)[(b, w)] = val
                continue
            pm = re.match(r'^flare_preemptions_total(?:\{[^}]*\})?\s+(\d+)', line)
            if pm:
                preemptions += int(pm.group(1))
                continue
            sm = re.match(r'^flare_step_duration_seconds_(sum|count)\{([^}]+)\}\s+([0-9eE.+-]+)', line)
            if sm:
                kind, lbl, val = sm.group(1), sm.group(2), float(sm.group(3))
                if kind == "sum":
                    step_sum[lbl] = val
                else:
                    step_cnt[lbl] = int(val)
    except Exception:
        pass
    return {
        "spec": {k: (rounds.get(k, 0), emitted.get(k, 0)) for k in set(rounds) | set(emitted)},
        "step_sum": step_sum,
        "step_cnt": step_cnt,
        "preemptions": preemptions,
    }


def stream_one(host: str, port: int, model: str, prompt: str, max_tokens: int) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    t0 = time.perf_counter()
    first = None
    last = None
    usage = {}
    conn = http.client.HTTPConnection(host, port, timeout=600)
    try:
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        conn.request("POST", "/v1/chat/completions", body=body, headers={
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
            "Connection": "keep-alive",
        })
        resp = conn.getresponse()
        if resp.status != 200:
            return {"ok": False, "error": f"HTTP {resp.status}: {resp.read(300).decode('utf-8', 'replace')}"}
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
        fin = time.perf_counter()
        first = first or fin
        last = last or first
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        ot = int(usage.get("completion_tokens") or 0)
        return {
            "ok": pt > 0,
            "prompt_tokens": pt,
            "cached_tokens": ct,
            "output_tokens": ot,
            "started": t0,
            "first": first,
            "last": last,
            "ttft_s": max(1e-6, first - t0),
            "decode_s": max(1e-6, last - first),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}
    finally:
        conn.close()


def run_probe(host: str, port: int, metrics_port: int, model: str, tok, ids: list[int], ctx_label: str, target_toks: int, conc: int, out_toks: int) -> dict:
    run_id = uuid.uuid4().hex[:8]
    body = tok.decode(ids[: max(64, target_toks - 120)])
    prompts = [f"[Tune {run_id} {ctx_label}x{conc} slot {s:02d}]\n{body}{SUFFIX}" for s in range(conc)]

    # Phase 1: Cold Prefill
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
        p1 = [f.result() for f in [pool.submit(stream_one, host, port, model, prompts[s], 1) for s in range(conc)]]
    p1_ok = [r for r in p1 if r["ok"]]
    if len(p1_ok) != conc:
        raise RuntimeError(f"P1 failed on {ctx_label}x{conc}: {[r.get('error') for r in p1 if not r['ok']][:2]}")
    p1_wall = max(r["first"] for r in p1_ok) - min(r["started"] for r in p1_ok)
    p1_tps = round(sum(r["prompt_tokens"] for r in p1_ok) / max(p1_wall, 1e-3), 1)

    # Phase 2: Sustained Decode
    m0 = scrape_metrics(host, metrics_port)
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
        p2 = [f.result() for f in [pool.submit(stream_one, host, port, model, prompts[s], out_toks) for s in range(conc)]]
    m1 = scrape_metrics(host, metrics_port)
    p2_ok = [r for r in p2 if r["ok"]]
    if len(p2_ok) != conc:
        raise RuntimeError(f"P2 failed on {ctx_label}x{conc}: {[r.get('error') for r in p2 if not r['ok']][:2]}")
    tot_out = sum(r["output_tokens"] for r in p2_ok)
    dec_win = max(1e-3, max(r["last"] for r in p2_ok) - min(r["first"] for r in p2_ok))
    d_tps = round(tot_out / dec_win, 1)
    d_single = round(statistics.median([(r["output_tokens"] - 1) / r["decode_s"] for r in p2_ok if r["output_tokens"] > 1]), 1)
    hit_pct = round(100.0 * sum(r["cached_tokens"] for r in p2_ok) / max(1, sum(r["prompt_tokens"] for r in p2_ok)), 2)

    tot_emit = 0
    tot_sr = 0
    for (b, w), (ra, ea) in m1["spec"].items():
        rb, eb = m0["spec"].get((b, w), (0, 0))
        if ra > rb and ea > eb:
            tot_emit += (ea - eb)
            tot_sr += (ra - rb) * b
    acc = round(tot_emit / tot_sr, 3) if tot_sr > 0 else None

    return {
        "cell": f"{ctx_label}x{conc}",
        "p_tps": p1_tps,
        "d_tps": d_tps,
        "d_single": d_single,
        "hit_pct": hit_pct,
        "acc": acc,
        "preemptions": max(0, m1["preemptions"] - m0["preemptions"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--metrics-port", type=int, default=30000)
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--tokenizer", default="/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--corpus", default="/data/bench/coding-corpus.txt")
    ap.add_argument("--out-tokens", type=int, default=512)
    ap.add_argument("--probes", default="8K:1,32K:8,32K:16,32K:32")
    ap.add_argument("--append-json", default="/data/hyperflare/logs/tuning_tp8_ablation.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    ids = tok.encode(Path(args.corpus).read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)
    while len(ids) < 200_000:
        ids = ids + ids

    ctx_sizes = {"8K": 8192, "16K": 16384, "32K": 32768, "64K": 65536, "128K": 131072}
    res = {"label": args.label, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cells": {}}
    for item in args.probes.split(","):
        ctx_l, c_s = item.strip().split(":")
        row = run_probe(args.host, args.port, args.metrics_port, args.model, tok, ids, ctx_l, ctx_sizes[ctx_l], int(c_s), args.out_tokens)
        res["cells"][row["cell"]] = row
        print(f"[{args.label}] {row['cell']:>7s} | P={row['p_tps']:>8,.1f} | D={row['d_tps']:>7,.1f} | D单={row['d_single']:>5.1f} | acc={row['acc']} | hit={row['hit_pct']}% | pre={row['preemptions']}", flush=True)

    p = Path(args.append_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []
    arr.append(res)
    p.write_text(json.dumps(arr, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
