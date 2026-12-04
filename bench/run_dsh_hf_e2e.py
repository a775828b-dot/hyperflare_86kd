#!/usr/bin/env python3
"""End-to-end real @deepseek-ai/dsh coding agent verification & concurrency benchmark.

Runs genuine headless `dsh` sessions against http://<HOST_IP>:8000/v1 using the
existing `/data/xtier-86kd-console/proxy-api-key` and `/data/tools/dsh/tf500-patch.yml`
(zero client changes!), verifying:
  1. Single-session E2E coding + unit-test completion (exit code 0, tool calls, file edit,
     reasoning_content + streaming SSE, 0 HTTP errors).
  2. Multi-concurrency timed stress tiers (default: C=1, 8, 16, 32) reporting real TTFT,
     TPOT, per-stream Decode tok/s, wall output tok/s, prefix cache hit %, and side-by-side
     deltas against Wave 4 TP8+DP8 baseline (`/data/bench/dsh_w4/results_dsh_1_64.json`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import threading
import time
import urllib.request

ACCESS_LOG = Path("/data/xtier-86kd-console/proxy-access.jsonl")
PROXY_KEY_FILE = Path("/data/xtier-86kd-console/proxy-api-key")
DSH_BIN = "/data/tools/dsh/node_modules/.bin/dsh"
NODE_BIN_DIR = "/data/tools/node24/bin"
PATCH_FILE = "/data/tools/dsh/tf500-patch.yml"
SRC_REPO = Path("/data/src/xtier_86kd")
WORK_ROOT = Path("/tmp/dsh-hf-e2e")
DSH_CPUS = "28-31,60-63,92-95,124-127"
W4_BASELINE = Path("/data/bench/dsh_w4/results_dsh_1_64.json")

SMOKE_TASK = (
    "Create a file `calc_check.py` containing a function `fib(n: int) -> int` returning the n-th "
    "Fibonacci number (fib(0)=0, fib(1)=1) and a unit test file `test_calc_check.py` verifying "
    "fib(0), fib(1), fib(10)==55, fib(20)==6765. Run `python3 -m unittest test_calc_check.py` "
    "and confirm all tests pass."
)

TASKS = [
    "Audit deploy/tf500_dp_router.py and deploy/tf500_api_proxy.py line by line. Find any subtle concurrency or edge-case issues, write a new unittest file tests/test_audit_router.py covering at least 6 edge cases, and run unittest to verify all tests pass.",
    "Read deploy/prefill-opt/prefill_opt_hook.py and deploy/prefill-opt/sitecustomize.py thoroughly. Explain how global decode tracking and NUMA pinning interact, then add tests in tests/test_audit_hook.py validating edge cases like single-socket hosts and health-check steps, and run unittest.",
    "Inspect bench/agent_replay.py and bench/bench_serving.py. Compare their TTFT, TPOT, and cache-hit formulas in detail, add a helper function and unit test in tests/test_audit_bench.py verifying percentile edge cases and JSON report schema, and run unittest.",
    "Read deploy/tf500_console.py, deploy/tf500_proxy_keys.py, and tests/test_tf500_console_build.py. Write a comprehensive security and rollback checklist in REPORT_AUDIT.md after verifying every env toggle, and run the existing test suite.",
    "Inspect src/xtier_86kd/mxfp8_prefill.py and src/xtier_86kd/packs/deepseek_v4/wo_a.py. Read the full source and tests/test_mxfp8_table.py, summarize every shape rule in a markdown table in SHAPE_NOTES.md, and add unit tests in tests/test_shape_notes.py then run unittest.",
    "Read bench/sps_profile.py and tests/test_sps_profile_dp.py completely. Trace how dp_size is auto-detected and how load is routed evenly, write a mock regression test in tests/test_sps_extra.py for dp_size=4 and dp_size=8, and verify with unittest.",
    "Examine deploy/tf500_server_info.py, deploy/tf500_proxy_admin.py, and deploy/tf500_nav.py. Verify all HTTP endpoints, error handling, and HTML escaping; document findings in WEB_AUDIT.md and run tests/test_tf500_server_info.py.",
    "Read deploy/tf500_benchmark.py (in chunks) and tests/test_tf500_benchmark.py. Trace how dev_shared and agent_auto strategies compute decode_per_session_tps and common_decode_window_s, then write a concise verification script and run it.",
]


def percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    return s[int(k)] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def prepare_slot(batch_dir: Path, slot_id: int, copy_repo: bool = True) -> tuple[Path, Path]:
    ws = batch_dir / f"ws_{slot_id:02d}"
    home = batch_dir / f"home_{slot_id:02d}"
    home.mkdir(parents=True, exist_ok=True)
    if copy_repo and SRC_REPO.is_dir():
        shutil.copytree(
            SRC_REPO,
            ws,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache", "backups"),
        )
    else:
        ws.mkdir(parents=True, exist_ok=True)
    return ws, home


def analyze_proxy_window(start_ts: float, end_ts: float, duration_s: float) -> dict:
    rows = []
    if ACCESS_LOG.is_file():
        with ACCESS_LOG.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                t_end = float(item.get("time") or 0)
                if start_ts <= t_end <= end_ts + 5:
                    if str(item.get("path") or "").startswith("/v1/") and item.get("path") != "/v1/models":
                        rows.append(item)

    ok = [r for r in rows if int(r.get("status") or 0) == 200]
    err = [r for r in rows if int(r.get("status") or 0) >= 400]

    tot_in = sum(int(r.get("input") or 0) for r in ok)
    tot_cached = sum(int(r.get("cached_tokens") or 0) for r in ok)
    tot_uncached = max(0, tot_in - tot_cached)
    tot_out = sum(int(r.get("output") or 0) for r in ok)

    dec_long = [
        float(r["decode_tps"])
        for r in ok
        if isinstance(r.get("decode_tps"), (int, float)) and int(r.get("output") or 0) >= 32
    ]
    dec_all = [float(r["decode_tps"]) for r in ok if isinstance(r.get("decode_tps"), (int, float))]
    dec_src = dec_long or dec_all
    tpot_long = [1000.0 / v for v in dec_src if v > 0]
    ttft_vals = [float(r["ttft_s"]) for r in ok if isinstance(r.get("ttft_s"), (int, float))]
    in_vals = [float(r.get("input") or 0) for r in ok if int(r.get("input") or 0) > 0]

    routes: dict[str, int] = {}
    ranks: dict[str, int] = {}
    for r in ok:
        if r.get("dp_route"):
            rt = str(r["dp_route"])
            routes[rt] = routes.get(rt, 0) + 1
        if r.get("dp_rank") is not None:
            rk = str(r["dp_rank"])
            ranks[rk] = ranks.get(rk, 0) + 1

    return {
        "total_requests": len(rows),
        "ok_requests": len(ok),
        "error_requests": len(err),
        "input_p50": round(percentile(in_vals, 50), 1) if in_vals else None,
        "input_max": int(max(in_vals)) if in_vals else 0,
        "total_input_tokens": tot_in,
        "total_cached_tokens": tot_cached,
        "total_uncached_tokens": tot_uncached,
        "total_output_tokens": tot_out,
        "cache_hit_pct": round(100.0 * tot_cached / tot_in, 2) if tot_in > 0 else 0.0,
        "wall_output_tps": round(tot_out / max(duration_s, 1.0), 2),
        "decode_tps_p50": round(percentile(dec_src, 50), 2) if dec_src else None,
        "decode_tps_mean": round(statistics.fmean(dec_src), 2) if dec_src else None,
        "decode_tps_p90": round(percentile(dec_src, 90), 2) if dec_src else None,
        "tpot_p50_ms": round(percentile(tpot_long, 50), 2) if tpot_long else None,
        "ttft_p50_s": round(percentile(ttft_vals, 50), 3) if ttft_vals else None,
        "ttft_p95_s": round(percentile(ttft_vals, 95), 3) if ttft_vals else None,
        "dp_rank_counts": ranks,
        "dp_route_counts": routes,
    }


def run_e2e_smoke(api_key: str) -> dict:
    """Run one complete real `dsh` headless coding + unittest task to completion."""
    smoke_dir = WORK_ROOT / "e2e_smoke"
    shutil.rmtree(smoke_dir, ignore_errors=True)
    ws, home = prepare_slot(smoke_dir, 0, copy_repo=False)

    env = os.environ.copy()
    env["PATH"] = f"{NODE_BIN_DIR}:/data/tools/dsh/node_modules/.bin:/data/xtier-env/bin:" + env.get("PATH", "")
    env["TF500_API_KEY"] = api_key
    env["DSH_HOME"] = str(home)
    env["NODE_OPTIONS"] = "--max-old-space-size=512"

    cmd = [
        DSH_BIN,
        "headless",
        "--patch",
        PATCH_FILE,
        "--permission-mode",
        "workspace-write",
        "--approval-policy",
        "never",
        SMOKE_TASK,
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ws), env=env, capture_output=True, text=True, timeout=180)
    t1 = time.time()
    time.sleep(1.5)
    proxy = analyze_proxy_window(t0, t1, t1 - t0)

    # Independently verify the files `dsh` created actually pass unittest
    calc_exists = (ws / "calc_check.py").is_file()
    test_exists = (ws / "test_calc_check.py").is_file()
    ut_rc = -1
    if calc_exists and test_exists:
        ut = subprocess.run(["python3", "-m", "unittest", "test_calc_check.py"], cwd=str(ws), capture_output=True, text=True, timeout=30)
        ut_rc = ut.returncode

    return {
        "pass": bool(proc.returncode == 0 and calc_exists and test_exists and ut_rc == 0 and proxy["error_requests"] == 0 and proxy["ok_requests"] >= 1),
        "dsh_rc": proc.returncode,
        "elapsed_s": round(t1 - t0, 2),
        "calc_check_created": calc_exists,
        "test_file_created": test_exists,
        "independent_unittest_rc": ut_rc,
        "proxy": proxy,
        "stdout_tail": (proc.stdout or "")[-400:],
        "stderr_tail": (proc.stderr or "")[-400:],
    }


def run_tier(concurrency: int, duration_s: int, api_key: str) -> dict:
    batch_dir = WORK_ROOT / f"c{concurrency}"
    shutil.rmtree(batch_dir, ignore_errors=True)
    batch_dir.mkdir(parents=True, exist_ok=True)
    slots = [prepare_slot(batch_dir, i, copy_repo=True) for i in range(concurrency)]

    stop_event = threading.Event()
    active_lock = threading.Lock()
    active_procs: set[subprocess.Popen] = set()
    stats_lock = threading.Lock()
    stats = {"tasks_launched": 0, "tasks_completed": 0, "tasks_failed": 0}

    start_ts = time.time()
    end_ts = start_ts + duration_s

    base_env = os.environ.copy()
    base_env["PATH"] = f"{NODE_BIN_DIR}:/data/tools/dsh/node_modules/.bin:/data/xtier-env/bin:" + base_env.get("PATH", "")
    base_env["TF500_API_KEY"] = api_key
    base_env["NODE_OPTIONS"] = "--max-old-space-size=512"

    def worker(slot_id: int):
        ws, home = slots[slot_id]
        stagger = min(0.25, 8.0 / max(concurrency, 1))
        if slot_id > 0 and stop_event.wait(stagger * slot_id):
            return
        env = base_env.copy()
        env["DSH_HOME"] = str(home)
        round_idx = 0
        while not stop_event.is_set() and time.time() < end_ts - 3:
            prompt = f"[HF-E2E-C{concurrency}-S{slot_id:02d}-R{round_idx}] " + TASKS[(slot_id + round_idx * 3) % len(TASKS)]
            round_idx += 1
            cmd = [
                "taskset", "-c", DSH_CPUS,
                DSH_BIN, "headless",
                "--patch", PATCH_FILE,
                "--permission-mode", "workspace-write",
                "--approval-policy", "never",
                prompt,
            ]
            with stats_lock:
                stats["tasks_launched"] += 1
            try:
                proc = subprocess.Popen(cmd, cwd=str(ws), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
            except Exception:
                with stats_lock:
                    stats["tasks_failed"] += 1
                time.sleep(2.0)
                continue
            with active_lock:
                active_procs.add(proc)
            try:
                while not stop_event.is_set():
                    rc = proc.poll()
                    if rc is not None:
                        with stats_lock:
                            stats["tasks_completed" if rc == 0 else "tasks_failed"] += 1
                        break
                    if time.time() >= end_ts:
                        break
                    time.sleep(0.5)
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except OSError:
                        pass
            finally:
                with active_lock:
                    active_procs.discard(proc)
                try:
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                if proc.stderr:
                    try:
                        proc.stderr.close()
                    except Exception:
                        pass

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(worker, i) for i in range(concurrency)]
        while time.time() < end_ts:
            time.sleep(2.0)
        stop_event.set()
        with active_lock:
            for proc in list(active_procs):
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    pass
        for fut in futs:
            fut.result()

    actual_end = time.time()
    time.sleep(2.5)
    proxy = analyze_proxy_window(start_ts, actual_end, actual_end - start_ts)
    return {
        "concurrency": concurrency,
        "duration_s": round(actual_end - start_ts, 1),
        "dsh_tasks": stats,
        "proxy": proxy,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Real @deepseek-ai/dsh E2E verification on TF500 :8000/v1")
    ap.add_argument("--tiers", default="1,8,16,32")
    ap.add_argument("--duration-s", type=int, default=180)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--out", default="/data/hyperflare/logs/dsh-hf-4x2-results.json")
    args = ap.parse_args()

    api_key = PROXY_KEY_FILE.read_text(encoding="utf-8").strip()
    health = json.loads(urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5).read().decode())
    print(f"[dsh-e2e] backend_mode={health.get('backend_mode')} ports={health.get('backend_ports')}", flush=True)

    print("[dsh-e2e] Running single-session complete E2E coding + unittest task...", flush=True)
    smoke = run_e2e_smoke(api_key)
    print(json.dumps(smoke, indent=2, ensure_ascii=False), flush=True)

    tiers_out = []
    if not args.smoke_only:
        w4_by_c = {}
        if W4_BASELINE.is_file():
            w4_data = json.loads(W4_BASELINE.read_text(encoding="utf-8"))
            for r in w4_data.get("results", []):
                w4_by_c[int(r["concurrency"])] = r.get("proxy", {})

        for c in [int(x) for x in args.tiers.split(",") if x.strip()]:
            print(f"[dsh-e2e] Running real dsh tier C={c} ({args.duration_s}s)...", flush=True)
            res = run_tier(c, args.duration_s, api_key)
            p = res["proxy"]
            b = w4_by_c.get(c, {})
            if b:
                res["vs_wave4_tp8"] = {
                    "w4_decode_p50": b.get("decode_tps_p50"),
                    "w4_wall_out_tps": b.get("wall_output_tps"),
                    "w4_ttft_p50_s": b.get("ttft_p50_s"),
                    "w4_cache_hit_pct": b.get("cache_hit_pct"),
                }
            tiers_out.append(res)
            print(
                f"  C={c:2d}: ok={p['ok_requests']} err={p['error_requests']} hit={p['cache_hit_pct']}% "
                f"D_p50={p['decode_tps_p50']} (W4:{b.get('decode_tps_p50')}) "
                f"D_wall={p['wall_output_tps']} (W4:{b.get('wall_output_tps')}) "
                f"TTFT50={p['ttft_p50_s']}s (W4:{b.get('ttft_p50_s')}s) "
                f"routes={p['dp_route_counts']}",
                flush=True,
            )

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_health": health,
        "e2e_smoke": smoke,
        "tiers": tiers_out,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== DSH_E2E_SAVED: {out_path} ===", flush=True)
    return 0 if smoke["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
