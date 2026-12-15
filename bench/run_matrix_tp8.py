#!/usr/bin/env python3
"""HyperFlare Single-Instance TP8 Full 48-Cell Long-Context Matrix Benchmark (8K..1M x 1..32).

1:1 methodology port of `bench/run_matrix_hf4x2.py` (hyperflare_86kd / Wave 4 unified 2-phase):
  - Contexts     : 8K, 16K, 32K, 64K, 128K, 256K, 512K, 1M (1,043,456 tok)
  - Concurrencies: 1, 2, 4, 8, 16, 32 (48 cells total)
  - Corpus       : Real Python/Rust/CUDA source coding corpus + exact Wave 4 coding suffix
  - Output tokens: {1:1536, 2:1536, 4:1536, 8:1536, 16:1280, 32:1280} with ignore_eos=True,
                   temperature=0, enable_thinking=False
  - Phase 1      : Cold Prefill (max_tokens=1, unique per-slot nonce -> 0% cache hit)
  - Phase 2      : Sustained Simultaneous Decode (exact same prompts -> ~100% cache hit)
  - Target       : Unified `:8000` Keep-Alive router or direct `:30000` Rust `flare` TP8 instance
  - Resume-safe  : Atomically checkpoints after every completed cell to --out
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import re
import socket
import statistics
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path

DEFAULT_OUT = Path("/data/hyperflare/logs/matrix_tp8/results_live.json")
DEFAULT_CORPUS = Path("/data/bench/coding-corpus.txt")
DEFAULT_TOKENIZER = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214"
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214"

CONTEXTS = [
    ("8K", 8192),
    ("16K", 16384),
    ("32K", 32768),
    ("64K", 65536),
    ("128K", 131072),
    ("256K", 262144),
    ("512K", 524288),
    ("1M", 1043456),
]

CONCURRENCIES = [1, 2, 4, 8, 16, 32]

DECODE_TOKENS_BY_CONC = {
    1: 1536,
    2: 1536,
    4: 1536,
    8: 1536,
    16: 1280,
    32: 1280,
}

SUFFIX_INSTRUCTION = (
    "\n\nBased on the codebase above, implement a complete production Python module "
    "with full classes, type annotations, docstrings, edge-case error handling, and "
    "an exhaustive unittest test suite without omitting any implementation details."
)


class GpuMonitor:
    def __init__(self, log_file: Path) -> None:
        self.log_file = log_file
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.min_free_mib: float | None = None
        self.max_used_mib: float = 0.0
        self.max_power_w: float = 0.0
        self.max_temp_c: float = 0.0
        self.samples_count = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "global_min_free_mib": self.min_free_mib,
                "global_min_free_gib": round(self.min_free_mib / 1024.0, 4) if self.min_free_mib is not None else None,
                "global_max_used_mib": self.max_used_mib,
                "global_max_power_w": round(self.max_power_w, 1),
                "global_max_temp_c": round(self.max_temp_c, 1),
                "samples": self.samples_count,
            }

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                )
                rows = []
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 6:
                        rows.append({
                            "gpu": int(parts[0]),
                            "used_mib": float(parts[1]),
                            "free_mib": float(parts[2]),
                            "util_pct": float(parts[3]),
                            "power_w": float(parts[4]),
                            "temp_c": float(parts[5]),
                        })
                if rows:
                    min_f = min(r["free_mib"] for r in rows)
                    max_u = max(r["used_mib"] for r in rows)
                    tot_p = sum(r["power_w"] for r in rows)
                    max_t = max(r["temp_c"] for r in rows)
                    with self.lock:
                        if self.min_free_mib is None or min_f < self.min_free_mib:
                            self.min_free_mib = min_f
                        if max_u > self.max_used_mib:
                            self.max_used_mib = max_u
                        if tot_p > self.max_power_w:
                            self.max_power_w = tot_p
                        if max_t > self.max_temp_c:
                            self.max_temp_c = max_t
                        self.samples_count += 1
                    self.log_file.parent.mkdir(parents=True, exist_ok=True)
                    with self.log_file.open("a", encoding="utf-8") as gf:
                        gf.write(json.dumps({
                            "ts": round(time.time(), 2),
                            "min_free_mib": min_f,
                            "max_used_mib": max_u,
                            "power_w": round(tot_p, 1),
                            "max_temp_c": max_t,
                        }) + "\n")
            except Exception:
                pass
            self.stop_event.wait(3.0)


class TP8MatrixRunner:
    def __init__(
        self,
        *,
        out_file: Path,
        contexts: list[tuple[str, int]],
        concurrencies: list[int],
        host: str = "127.0.0.1",
        port: int = 8000,
        metrics_port: int = 30000,
        model_name: str = DEFAULT_MODEL,
        tokenizer_path: str = DEFAULT_TOKENIZER,
        corpus_path: Path = DEFAULT_CORPUS,
        api_key: str = "",
        multiwave_1m32: str = "2x16",
        version_tag: str = "hyperflare-tp8-rtx5000-2phase",
    ) -> None:
        self.out_file = out_file
        self.out_dir = out_file.parent
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.out_dir / "bench.log"
        self.gpu_mon = GpuMonitor(self.out_dir / "gpu_samples.jsonl")
        self.contexts = contexts
        self.concurrencies = concurrencies
        self.host = host
        self.port = port
        self.metrics_port = metrics_port
        self.model_name = model_name
        self.tokenizer_path = tokenizer_path
        self.corpus_path = corpus_path
        self.api_key = api_key
        self.multiwave_plans: dict[tuple[str, int], list[int]] = {}
        if multiwave_1m32 == "2x16":
            self.multiwave_plans[("1M", 32)] = [16, 16]
        self.run_tag = uuid.uuid4().hex[:8]
        self._body_cache: dict[int, str] = {}
        self._body_lock = threading.Lock()
        self.fixed_overhead_tokens = 80
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        if self.out_file.is_file():
            self.state = json.loads(self.out_file.read_text(encoding="utf-8"))
            self.log(f"Resuming matrix_tp8 with {len(self.state.get('cells', {}))} completed cells.")
        else:
            self.state = {
                "version": version_tag,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "contexts": [c[0] for c in contexts],
                "concurrencies": concurrencies,
                "port": port,
                "metrics_port": metrics_port,
                "model": model_name,
                "multiwave_1m32": multiwave_1m32,
                "cells": {},
                "status": "running",
            }
        prev_gpu = self.state.get("gpu_telemetry") or {}
        if prev_gpu.get("global_min_free_mib") is not None:
            self.gpu_mon.min_free_mib = float(prev_gpu["global_min_free_mib"])
            self.gpu_mon.max_used_mib = float(prev_gpu.get("global_max_used_mib") or 0.0)
            self.gpu_mon.max_power_w = float(prev_gpu.get("global_max_power_w") or 0.0)
            self.gpu_mon.max_temp_c = float(prev_gpu.get("global_max_temp_c") or 0.0)
            self.gpu_mon.samples_count = int(prev_gpu.get("samples") or 0)

    def log(self, msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save(self) -> None:
        self.state["gpu_telemetry"] = self.gpu_mon.snapshot()
        self.state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = self.out_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.out_file)

    def scrape_metrics(self) -> dict:
        """Scrape speculative totals and preemption counters from Rust flare /metrics."""
        rounds: dict[tuple[int, int], int] = {}
        emitted: dict[tuple[int, int], int] = {}
        preemptions = 0
        try:
            with self._opener.open(f"http://{self.host}:{self.metrics_port}/metrics", timeout=5) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
            for line in txt.splitlines():
                m = re.match(
                    r'^flare_speculative_(rounds|emitted_tokens)_total\{batch="(\d+)",width="(\d+)"\}\s+(\d+)',
                    line,
                )
                if m:
                    kind, b, w, val = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
                    key = (b, w)
                    if kind == "rounds":
                        rounds[key] = rounds.get(key, 0) + val
                    else:
                        emitted[key] = emitted.get(key, 0) + val
                    continue
                pm = re.match(r'^flare_preemptions_total(?:\{[^}]*\})?\s+(\d+)', line)
                if pm:
                    preemptions += int(pm.group(1))
        except Exception:
            pass
        return {
            "spec": {k: (rounds.get(k, 0), emitted.get(k, 0)) for k in set(rounds) | set(emitted)},
            "preemptions": preemptions,
        }

    @staticmethod
    def compute_accept_len(before: dict, after: dict) -> float | None:
        tot_emit = 0
        tot_slot_rounds = 0
        for (b, _w), (r_a, e_a) in after.items():
            r_b, e_b = before.get((b, _w), (0, 0))
            dr = r_a - r_b
            de = e_a - e_b
            if dr > 0 and de > 0:
                tot_emit += de
                tot_slot_rounds += dr * b
        return round(tot_emit / tot_slot_rounds, 3) if tot_slot_rounds > 0 else None

    def _slot_prefix(self, cell_key: str, slot_id: int) -> str:
        return f"[Run {self.run_tag} | Cell {cell_key:<10s} | Slot {slot_id:03d} | Nonce {100000 + slot_id}]\n"

    def load_tokenizer_and_corpus(self) -> None:
        self.log(f"Loading tokenizer ({self.tokenizer_path}) and corpus ({self.corpus_path})...")
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path, trust_remote_code=True)
        raw = self.corpus_path.read_text(encoding="utf-8", errors="ignore")
        ids = self.tokenizer.encode(raw, add_special_tokens=False)
        while len(ids) < 1_150_000:
            ids = ids + ids
        self.corpus_ids = ids[:1_150_000]
        self.log(f"Loaded {len(self.corpus_ids):,} corpus tokens.")

        hello = "calibration_probe_word " * 16
        hello_ids = self.tokenizer.encode(hello, add_special_tokens=False)
        cal = self.stream_chat_one(
            self._slot_prefix("CAL", 0) + hello + SUFFIX_INSTRUCTION,
            max_tokens=1,
        )
        if not cal["ok"]:
            raise RuntimeError(f"Calibration failed: {cal}")
        self.fixed_overhead_tokens = cal["prompt_tokens"] - len(hello_ids)
        self.log(f"Calibrated fixed overhead: {self.fixed_overhead_tokens} tokens")

    def get_prompt(self, cell_key: str, target_toks: int, slot: int) -> str:
        with self._body_lock:
            if target_toks not in self._body_cache:
                self._body_cache.clear()
                margin = 32 if target_toks >= 1_000_000 else 8
                budget = max(64, target_toks - self.fixed_overhead_tokens - margin)
                body = self.tokenizer.decode(self.corpus_ids[:budget])
                re_ids = self.tokenizer.encode(body, add_special_tokens=False)
                drift = len(re_ids) - budget
                if abs(drift) > 2:
                    budget = max(64, budget - drift)
                    body = self.tokenizer.decode(self.corpus_ids[:budget])
                self._body_cache[target_toks] = body
                self.log(f"Prepared body for {cell_key} (target={target_toks:,}, budget={budget:,})")
            body_str = self._body_cache[target_toks]
        return self._slot_prefix(cell_key, slot) + body_str + SUFFIX_INSTRUCTION

    def stream_chat_one(
        self,
        prompt: str,
        max_tokens: int,
        record_events: bool = False,
        timeout_s: float = 3600.0,
    ) -> dict:
        body = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        raw_body = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
            "Connection": "keep-alive",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        started = time.perf_counter()
        first = None
        last = None
        usage = {}
        events: list[tuple[float, str]] = []
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout_s)
        try:
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            conn.request("POST", "/v1/chat/completions", body=raw_body, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read(512).decode("utf-8", errors="replace")
                return {
                    "ok": False,
                    "started": started,
                    "finished": time.perf_counter(),
                    "error": f"HTTP {resp.status}: {err_body}",
                }
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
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
                        last = now
                        if record_events:
                            events.append((now, piece))
            finished = time.perf_counter()
            if first is None:
                first = finished
            if last is None:
                last = first
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            cached_tokens = int(
                ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
                or usage.get("cached_tokens")
                or 0
            )
            comp_tokens = int(usage.get("completion_tokens") or 0)
            if prompt_tokens <= 0:
                return {"ok": False, "started": started, "finished": finished, "error": "missing prompt_tokens"}
            return {
                "ok": True,
                "port": self.port,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "output_tokens": comp_tokens,
                "started": started,
                "first": first,
                "last": last,
                "finished": finished,
                "ttft_s": max(1e-6, first - started),
                "decode_s": max(0.0, last - first),
                "tpot_ms": (1000.0 * (last - first) / (comp_tokens - 1)) if comp_tokens > 1 and last > first else 0.0,
                "events": events,
            }
        except Exception as exc:
            return {"ok": False, "port": self.port, "started": started, "finished": time.perf_counter(), "error": str(exc)[:300]}
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def run_wave_two_phase(
        self,
        cell_key: str,
        target_toks: int,
        wave_conc: int,
        slot_offset: int,
        max_toks: int,
        wave_idx: int = 1,
    ) -> dict:
        wave_tag = f"{cell_key}-w{wave_idx}" if slot_offset > 0 or wave_idx > 1 else cell_key
        prompts = [self.get_prompt(wave_tag, target_toks, slot_offset + s) for s in range(wave_conc)]

        # Phase 1: Cold Prefill (max_tokens=1, 0 cache)
        timeout_p1 = max(600.0, target_toks * wave_conc / 10000.0 + 300.0)
        m_start = self.scrape_metrics()
        with concurrent.futures.ThreadPoolExecutor(max_workers=wave_conc) as pool:
            futs = [
                pool.submit(self.stream_chat_one, prompts[s], 1, False, timeout_p1)
                for s in range(wave_conc)
            ]
            p1_res = [f.result() for f in futs]

        p1_ok = [r for r in p1_res if r["ok"]]
        p1_errs = [r["error"] for r in p1_res if not r["ok"]]
        if not p1_ok:
            raise RuntimeError(f"Phase 1 failed for {wave_tag}: {p1_errs[:3]}")

        p1_wall_s = max(r["first"] for r in p1_ok) - min(r["started"] for r in p1_ok)
        tot_prompt = sum(r["prompt_tokens"] for r in p1_ok)
        tot_p1_cached = sum(r["cached_tokens"] for r in p1_ok)

        # Phase 2: Sustained Simultaneous Decode (exact same prompts -> ~100% cache hit)
        m_before = self.scrape_metrics()
        with concurrent.futures.ThreadPoolExecutor(max_workers=wave_conc) as pool:
            futs = [
                pool.submit(self.stream_chat_one, prompts[s], max_toks, True, 1800.0)
                for s in range(wave_conc)
            ]
            p2_res = [f.result() for f in futs]
        m_after = self.scrape_metrics()

        p2_ok = [r for r in p2_res if r["ok"]]
        p2_errs = [r["error"] for r in p2_res if not r["ok"]]
        if not p2_ok:
            raise RuntimeError(f"Phase 2 failed for {wave_tag}: {p2_errs[:3]}")

        tot_out = sum(r["output_tokens"] for r in p2_ok)
        tot_p2_in = sum(r["prompt_tokens"] for r in p2_ok)
        tot_p2_cached = sum(r["cached_tokens"] for r in p2_ok)

        dec_win_s = max(0.001, max(r["last"] for r in p2_ok) - min(r["first"] for r in p2_ok))
        ov_start = max(r["first"] for r in p2_ok)
        ov_end = min(r["last"] for r in p2_ok)
        ov_s = ov_end - ov_start
        if len(p2_ok) > 1 and ov_s >= 2.0:
            ov_toks = 0
            for r in p2_ok:
                txt = "".join(piece for ts, piece in r["events"] if ov_start < ts <= ov_end)
                if txt:
                    ov_toks += len(self.tokenizer.encode(txt, add_special_tokens=False))
            ov_tps = round(ov_toks / ov_s, 1)
        else:
            ov_tps = round(tot_out / dec_win_s, 1)

        per_req_rates = [
            (r["output_tokens"] - 1) / r["decode_s"]
            for r in p2_ok
            if r["output_tokens"] > 1 and r["decode_s"] > 0
        ]
        tpot_list = [r["tpot_ms"] for r in p2_ok if r["tpot_ms"] > 0]
        ttft_cold_list = [r["ttft_s"] for r in p1_ok]
        ttft_warm_list = [r["ttft_s"] * 1000.0 for r in p2_ok]
        prefill_single_list = [r["prompt_tokens"] / r["ttft_s"] for r in p1_ok]
        accept_len = self.compute_accept_len(m_before["spec"], m_after["spec"])
        preemptions_delta = max(0, m_after["preemptions"] - m_start["preemptions"])

        sample_head = "".join(p for _, p in p2_ok[0]["events"][:24])[:100] if p2_ok[0].get("events") else ""
        sample_tail = "".join(p for _, p in p2_ok[-1]["events"][:24])[:100] if p2_ok[-1].get("events") else ""

        return {
            "wave_idx": wave_idx,
            "wave_conc": wave_conc,
            "completed_p1": len(p1_ok),
            "completed_p2": len(p2_ok),
            "prompt_tokens": tot_prompt,
            "p1_cached_tokens": tot_p1_cached,
            "p1_wall_s": round(p1_wall_s, 3),
            "p1_tps": round(tot_prompt / max(p1_wall_s, 1e-3), 1),
            "output_tokens": tot_out,
            "p2_input_tokens": tot_p2_in,
            "p2_cached_tokens": tot_p2_cached,
            "cache_hit_pct": round(100.0 * tot_p2_cached / tot_p2_in, 2) if tot_p2_in else 0.0,
            "dec_win_s": round(dec_win_s, 3),
            "dec_tps": round(tot_out / dec_win_s, 1),
            "ov_tps": ov_tps,
            "per_req_rates": per_req_rates,
            "tpot_list": tpot_list,
            "ttft_cold_list": ttft_cold_list,
            "ttft_warm_list": ttft_warm_list,
            "prefill_single_list": prefill_single_list,
            "accept_len": accept_len,
            "preemptions": preemptions_delta,
            "sample_head": sample_head,
            "sample_tail": sample_tail,
            "errors": (p1_errs + p2_errs)[:3],
        }

    def run_cell(self, ctx_label: str, target_toks: int, conc: int) -> dict:
        cell_key = f"{ctx_label}x{conc}"
        max_toks = DECODE_TOKENS_BY_CONC[conc]
        waves = self.multiwave_plans.get((ctx_label, conc))

        if not waves:
            w = self.run_wave_two_phase(cell_key, target_toks, conc, 0, max_toks, wave_idx=1)
            prefill_total_tps = w["p1_tps"]
            prefill_per_stream_avg = round(prefill_total_tps / max(1, w["completed_p1"]), 1)
            prefill_per_stream_p50 = round(statistics.median(w["prefill_single_list"]), 1)
            decode_per_stream_p50 = round(statistics.median(w["per_req_rates"]), 1) if w["per_req_rates"] else 0.0
            tpot_p50_ms = round(statistics.median(w["tpot_list"]), 2) if w["tpot_list"] else 0.0
            row = {
                "context": ctx_label,
                "target_tokens": target_toks,
                "concurrency": conc,
                "mode": "two_phase",
                "status": "ok" if (w["completed_p1"] == conc and w["completed_p2"] == conc) else f"partial(p1={w['completed_p1']},p2={w['completed_p2']})",
                "prefill_total_tps": prefill_total_tps,
                "prefill_per_stream_avg_tps": prefill_per_stream_avg,
                "prefill_per_stream_p50_tps": prefill_per_stream_p50,
                "cold_ttft_p50_s": round(statistics.median(w["ttft_cold_list"]), 3),
                "cold_cached_tokens": w["p1_cached_tokens"],
                "decode_total_tps": w["dec_tps"],
                "decode_overlap_tps": w["ov_tps"],
                "decode_per_stream_tps": decode_per_stream_p50,
                "tpot_p50_ms": tpot_p50_ms,
                "warm_ttft_ms": round(statistics.median(w["ttft_warm_list"]), 1),
                "cache_hit_pct": w["cache_hit_pct"],
                "accept_len": w["accept_len"],
                "preemptions": w["preemptions"],
                "completed_p1": w["completed_p1"],
                "completed_p2": w["completed_p2"],
                "sample_head": w["sample_head"],
                "sample_tail": w["sample_tail"],
                "errors": w["errors"],
            }
        else:
            wave_rows = []
            slot_off = 0
            for wi, w_conc in enumerate(waves):
                wr = self.run_wave_two_phase(cell_key, target_toks, w_conc, slot_off, max_toks, wave_idx=wi + 1)
                self.log(
                    f"    [WAVE {cell_key}-w{wi+1}] conc={w_conc} | "
                    f"P={wr['p1_tps']:,.1f} ({wr['p1_wall_s']:.1f}s) | "
                    f"D={wr['dec_tps']:,.1f} (ov={wr['ov_tps']:,.1f}) D单={statistics.median(wr['per_req_rates']):.1f} "
                    f"(hit={wr['cache_hit_pct']:.1f}% acc={wr['accept_len']} pre={wr['preemptions']})"
                )
                wave_rows.append(wr)
                slot_off += w_conc

            tot_prompt = sum(w["prompt_tokens"] for w in wave_rows)
            tot_p1_wall = sum(w["p1_wall_s"] for w in wave_rows)
            tot_p1_cached = sum(w["p1_cached_tokens"] for w in wave_rows)
            tot_out = sum(w["output_tokens"] for w in wave_rows)
            tot_p2_in = sum(w["p2_input_tokens"] for w in wave_rows)
            tot_p2_cached = sum(w["p2_cached_tokens"] for w in wave_rows)
            tot_dec_win = sum(w["dec_win_s"] for w in wave_rows)

            all_rates = [x for w in wave_rows for x in w["per_req_rates"]]
            all_tpot = [x for w in wave_rows for x in w["tpot_list"]]
            all_cold = [x for w in wave_rows for x in w["ttft_cold_list"]]
            all_warm = [x for w in wave_rows for x in w["ttft_warm_list"]]
            accs = [w["accept_len"] for w in wave_rows if w["accept_len"] is not None]

            prefill_total_tps = round(tot_prompt / max(tot_p1_wall, 1e-3), 1)
            prefill_per_stream_avg = round(prefill_total_tps / conc, 1)
            decode_total_tps = round(tot_out / max(tot_dec_win, 1e-3), 1)
            decode_overlap_tps = round(sum(w["ov_tps"] * w["wave_conc"] for w in wave_rows) / conc, 1)
            decode_per_stream_p50 = round(statistics.median(all_rates), 1) if all_rates else 0.0
            tpot_p50_ms = round(statistics.median(all_tpot), 2) if all_tpot else 0.0
            comp_p1 = sum(w["completed_p1"] for w in wave_rows)
            comp_p2 = sum(w["completed_p2"] for w in wave_rows)

            row = {
                "context": ctx_label,
                "target_tokens": target_toks,
                "concurrency": conc,
                "mode": "two_phase_multiwave",
                "waves": waves,
                "status": "ok" if (comp_p1 == conc and comp_p2 == conc) else f"partial(p1={comp_p1},p2={comp_p2})",
                "prefill_total_tps": prefill_total_tps,
                "prefill_per_stream_avg_tps": prefill_per_stream_avg,
                "cold_ttft_p50_s": round(statistics.median(all_cold), 3),
                "cold_cached_tokens": tot_p1_cached,
                "decode_total_tps": decode_total_tps,
                "decode_overlap_tps": decode_overlap_tps,
                "decode_per_stream_tps": decode_per_stream_p50,
                "tpot_p50_ms": tpot_p50_ms,
                "warm_ttft_ms": round(statistics.median(all_warm), 1),
                "cache_hit_pct": round(100.0 * tot_p2_cached / tot_p2_in, 2) if tot_p2_in else 0.0,
                "accept_len": round(statistics.mean(accs), 3) if accs else None,
                "preemptions": sum(w["preemptions"] for w in wave_rows),
                "completed_p1": comp_p1,
                "completed_p2": comp_p2,
                "sample_head": wave_rows[0]["sample_head"],
                "sample_tail": wave_rows[-1]["sample_tail"],
                "wave_summaries": [
                    {
                        "wave": w["wave_idx"],
                        "conc": w["wave_conc"],
                        "p1_tps": w["p1_tps"],
                        "dec_tps": w["dec_tps"],
                        "ov_tps": w["ov_tps"],
                        "hit_pct": w["cache_hit_pct"],
                    }
                    for w in wave_rows
                ],
                "errors": [e for w in wave_rows for e in w["errors"]][:3],
            }

        self.log(
            f"  [CELL] {cell_key:>9s} | "
            f"P总={row['prefill_total_tps']:>8,.1f} P单={row['prefill_per_stream_avg_tps']:>7,.1f} (TTFT={row['cold_ttft_p50_s']:.2f}s) | "
            f"D总={row['decode_total_tps']:>7,.1f} (ov={row['decode_overlap_tps']:>7,.1f}) D单={row['decode_per_stream_tps']:>5.1f} "
            f"(TPOT={row['tpot_p50_ms']:.2f}ms acc={row['accept_len']} hit={row['cache_hit_pct']:.1f}% pre={row['preemptions']})"
        )
        return row

    def run_all(self) -> None:
        self.gpu_mon.start()
        try:
            self.load_tokenizer_and_corpus()
            total_cells = len(self.contexts) * len(self.concurrencies)
            done = 0
            for ctx_label, target_toks in self.contexts:
                for conc in self.concurrencies:
                    done += 1
                    cell_key = f"{ctx_label}x{conc}"
                    if cell_key in self.state["cells"] and self.state["cells"][cell_key].get("status") == "ok":
                        self.log(f"[{done:02d}/{total_cells}] SKIP DONE {cell_key}")
                        continue
                    self.log(f"[{done:02d}/{total_cells}] START {cell_key} (target={target_toks:,}, C={conc})...")
                    row = self.run_cell(ctx_label, target_toks, conc)
                    self.state["cells"][cell_key] = row
                    self.save()
            self.state["status"] = "completed"
            self.state["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.save()
            self.log(f"=== MATRIX COMPLETE ({total_cells} cells) -> {self.out_file} ===")
        finally:
            self.gpu_mon.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="HyperFlare TP8 48-cell matrix benchmark (8K..1M x 1..32)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000, help="Serving endpoint port (default 8000 router or 30000 direct)")
    ap.add_argument("--metrics-port", type=int, default=30000, help="Rust flare /metrics port")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--api-key", default=os.environ.get("ROUTER_API_KEY", ""))
    ap.add_argument("--contexts", default="8K,16K,32K,64K,128K,256K,512K,1M")
    ap.add_argument("--concurrencies", default="1,2,4,8,16,32")
    ap.add_argument("--multiwave-1m32", choices=("2x16", "none"), default="2x16",
                    help="Run 1M x 32 as 2x16 waves (1:1 vs 4+4/W4) or single 32-way wave (when >=34M KV)")
    ap.add_argument("--version-tag", default="hyperflare-tp8-rtx5000-2phase")
    args = ap.parse_args()

    ctx_map = dict(CONTEXTS)
    sel_ctx = [(c.strip(), ctx_map[c.strip()]) for c in args.contexts.split(",") if c.strip()]
    sel_conc = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]

    runner = TP8MatrixRunner(
        out_file=Path(args.out),
        contexts=sel_ctx,
        concurrencies=sel_conc,
        host=args.host,
        port=args.port,
        metrics_port=args.metrics_port,
        model_name=args.model,
        tokenizer_path=args.tokenizer,
        corpus_path=Path(args.corpus),
        api_key=args.api_key,
        multiwave_1m32=args.multiwave_1m32,
        version_tag=args.version_tag,
    )
    runner.run_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
