#!/usr/bin/env python3
"""Generate publication-grade PNG dashboards and exact 48-cell Markdown tables for TP8."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CONTEXTS = ["8K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"]
CONCURRENCIES = [1, 2, 4, 8, 16, 32]


def parse_w4_from_report(report_md: Path) -> dict[str, dict[str, float]]:
    """Extract Wave 4 (TP8+DP8) reference P总, D总, D单 from report 02."""
    w4: dict[str, dict[str, float]] = {}
    if not report_md.is_file():
        return w4
    for line in report_md.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 13:
            continue
        spec = parts[0].split()[0]  # e.g. "1Mx32" from "1Mx32 (2×16)"
        if "x" not in spec:
            continue
        try:
            w4[spec] = {
                "p_tot": float(parts[3]),
                "d_tot": float(parts[7]),
                "d_single": float(parts[12]),
            }
        except ValueError:
            continue
    return w4


def format_compact_48_table(cells: dict[str, dict]) -> str:
    """Format the exact GitHub 48-cell compact matrix (P 总/单 + D 总/单)."""
    lines = [
        "| 上&#8288;下&#8288;文 | 1&nbsp;并&#8288;发 | 2&nbsp;并&#8288;发 | 4&nbsp;并&#8288;发 | 8&nbsp;并&#8288;发 | 16&nbsp;并&#8288;发 | 32&nbsp;并&#8288;发 |",
        "|:---|:---|:---|:---|:---|:---|:---|",
    ]
    for ctx in CONTEXTS:
        row_cells = [f"<b>{ctx}</b>"]
        for c in CONCURRENCIES:
            k = f"{ctx}x{c}"
            r = cells.get(k)
            if not r:
                row_cells.append("—")
                continue
            p_tot = f"{round(r['prefill_total_tps']):,}"
            p_s = f"{round(r['prefill_per_stream_avg_tps']):,}"
            d_tot = f"{round(r['decode_total_tps']):,}"
            d_s = f"{r['decode_per_stream_tps']:.1f}"
            suffix = ""
            if r.get("mode") == "two_phase_multiwave" and r.get("waves"):
                w_cnt = len(r["waves"])
                w_sz = r["waves"][0]
                suffix = f"&nbsp;(&#8288;{w_cnt}&#8288;×&#8288;{w_sz}&#8288;)"
            cell_str = (
                f"P&nbsp;总&#8288;<b>{p_tot}</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;{p_s}<br>"
                f"D&nbsp;总&#8288;<b>{d_tot}</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;{d_s}{suffix}"
            )
            row_cells.append(cell_str)
        lines.append("| " + " | ".join(row_cells) + " |")
    return "\n".join(lines)


def format_raw_48_table(
    tp8_cells: dict[str, dict],
    v3_cells: dict[str, dict],
    w4_cells: dict[str, dict[str, float]],
) -> str:
    """Format full 48-row raw breakdown comparing TP8 (RTX PRO 5000) vs 4+4 V3 (6000D) vs Wave 4."""
    lines = [
        "| 规格 | TP8 P总 | 4+4 V3 P总 | W4 P总 | P比(TP8/V3) | TP8 D总 | 4+4 V3 D总 | W4 D总 | TP8 D重叠 | TP8 D单 | V3 D单 | W4 D单 | TP8 TPOT(ms) | TP8 冷TTFT(s) | acc |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ctx in CONTEXTS:
        for c in CONCURRENCIES:
            k = f"{ctx}x{c}"
            r = tp8_cells.get(k)
            if not r:
                continue
            v3 = v3_cells.get(k) or {}
            w4 = w4_cells.get(k) or {}
            p_tp8 = r["prefill_total_tps"]
            p_v3 = v3.get("prefill_total_tps")
            p_w4 = w4.get("p_tot")
            p_ratio = f"{(p_tp8 / p_v3 - 1.0) * 100:+.1f}%" if p_v3 else "—"
            d_tp8 = r["decode_total_tps"]
            d_v3 = v3.get("decode_total_tps")
            d_w4 = w4.get("d_tot")
            ov_tp8 = r["decode_overlap_tps"]
            ds_tp8 = r["decode_per_stream_tps"]
            ds_v3 = v3.get("decode_per_stream_tps")
            ds_w4 = w4.get("d_single")
            tpot = r["tpot_p50_ms"]
            ttft = r["cold_ttft_p50_s"]
            acc = r.get("accept_len")
            spec = k
            if r.get("mode") == "two_phase_multiwave" and r.get("waves"):
                spec = f"{k} ({len(r['waves'])}×{r['waves'][0]})"
            lines.append(
                f"| {spec} | {p_tp8:.1f} | {f'{p_v3:.1f}' if p_v3 else '—'} | {f'{p_w4:.1f}' if p_w4 else '—'} | {p_ratio} "
                f"| {d_tp8:.1f} | {f'{d_v3:.1f}' if d_v3 else '—'} | {f'{d_w4:.1f}' if d_w4 else '—'} "
                f"| {ov_tp8:.1f} | {ds_tp8:.1f} | {f'{ds_v3:.1f}' if ds_v3 else '—'} | {f'{ds_w4:.1f}' if ds_w4 else '—'} "
                f"| {tpot:.2f} | {ttft:.2f} | {f'{acc:.2f}' if acc is not None else '—'} |"
            )
    return "\n".join(lines)


def render_charts(
    tp8_data: dict,
    v3_data: dict | None,
    w4_cells: dict[str, dict[str, float]],
    out_dir: Path,
) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#f1f5f9",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "grid.alpha": 0.45,
        "font.size": 10,
    })

    cells = tp8_data["cells"]
    p_mat = np.zeros((len(CONTEXTS), len(CONCURRENCIES)))
    d_mat = np.zeros((len(CONTEXTS), len(CONCURRENCIES)))
    ds_mat = np.zeros((len(CONTEXTS), len(CONCURRENCIES)))
    for i, ctx in enumerate(CONTEXTS):
        for j, c in enumerate(CONCURRENCIES):
            r = cells.get(f"{ctx}x{c}")
            if r:
                p_mat[i, j] = r["prefill_total_tps"]
                d_mat[i, j] = r["decode_total_tps"]
                ds_mat[i, j] = r["decode_per_stream_tps"]

    # Chart 1: 4-panel TP8 RTX PRO 5000 Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=160)
    fig.suptitle(
        "HyperFlare Single-Instance TP8 (8x RTX PRO 5000 72GB) - 48-Cell Long-Context Dashboard",
        fontsize=15, fontweight="bold", color="#f8fafc", y=0.98,
    )

    # Panel A: Cold Prefill Heatmap
    ax = axes[0, 0]
    im1 = ax.imshow(p_mat / 1000.0, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(CONCURRENCIES)))
    ax.set_xticklabels([f"C={c}" for c in CONCURRENCIES])
    ax.set_yticks(range(len(CONTEXTS)))
    ax.set_yticklabels(CONTEXTS)
    ax.set_title("Cold Prefill Aggregate Throughput (k tok/s, 0% cache)", fontsize=11, fontweight="bold")
    p_lo, p_hi = float(p_mat.min()), float(p_mat.max())
    for i in range(len(CONTEXTS)):
        for j in range(len(CONCURRENCIES)):
            val = p_mat[i, j]
            if val > 0:
                norm_v = (val - p_lo) / max(1e-6, p_hi - p_lo)
                ax.text(j, i, f"{val/1000:.1f}k", ha="center", va="center",
                        color="#0f172a" if norm_v > 0.58 else "#f8fafc", fontsize=8.5, fontweight="bold")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: Aggregate Decode Heatmap
    ax = axes[0, 1]
    im2 = ax.imshow(d_mat, aspect="auto", cmap="magma")
    ax.set_xticks(range(len(CONCURRENCIES)))
    ax.set_xticklabels([f"C={c}" for c in CONCURRENCIES])
    ax.set_yticks(range(len(CONTEXTS)))
    ax.set_yticklabels(CONTEXTS)
    ax.set_title("Sustained Decode Aggregate Throughput (tok/s)", fontsize=11, fontweight="bold")
    d_lo, d_hi = float(d_mat.min()), float(d_mat.max())
    for i in range(len(CONTEXTS)):
        for j in range(len(CONCURRENCIES)):
            val = d_mat[i, j]
            if val > 0:
                norm_v = (val - d_lo) / max(1e-6, d_hi - d_lo)
                ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                        color="#0f172a" if norm_v > 0.58 else "#f8fafc", fontsize=8.5, fontweight="bold")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    # Panel C: Per-Stream Decode Speed vs Context Length
    ax = axes[1, 0]
    colors = ["#38bdf8", "#34d399", "#fbbf24", "#fb923c", "#f472b6", "#c084fc"]
    x = np.arange(len(CONTEXTS))
    for j, c in enumerate(CONCURRENCIES):
        ax.plot(x, ds_mat[:, j], marker="o", linewidth=2.2, label=f"C={c}", color=colors[j])
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylabel("Per-Stream Decode (tok/s)")
    ax.set_xlabel("Context Length")
    ax.set_title("Per-Stream Decode Speed Across 8K -> 1M Context", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(ncol=3, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # Panel D: Cold Prefill Single vs Peak vs Context Length
    ax = axes[1, 1]
    ax.plot(x, p_mat[:, 0] / 1000.0, marker="s", linewidth=2.4, color="#38bdf8", label="Single-Stream (C=1)")
    ax.plot(x, p_mat[:, 3] / 1000.0, marker="^", linewidth=2.4, color="#34d399", label="Mid Concurrency (C=8)")
    ax.plot(x, p_mat[:, 5] / 1000.0, marker="o", linewidth=2.4, color="#fbbf24", label="Full Concurrency (C=32)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylabel("Aggregate Cold Prefill (k tok/s)")
    ax.set_xlabel("Context Length")
    ax.set_title("Cold Prefill Scaling (Single-Stream vs C=8 vs C=32)", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    dash_path = out_dir / "tp8-rtx5000-dashboard.png"
    fig.savefig(dash_path, dpi=160)
    plt.close(fig)

    # Chart 2: Comparison TP8 (8x RTX PRO 5000 72GB) vs 4+4 V3 (8x 6000D 84GB) vs Wave 4
    v3_cells = (v3_data or {}).get("cells") or {}
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=160)
    fig.suptitle(
        "TP8 (8x RTX PRO 5000 72GB) vs HyperFlare 4+4 V3 (8x RTX PRO 6000D) vs SGLang Wave 4",
        fontsize=14.5, fontweight="bold", color="#f8fafc", y=0.98,
    )

    # 2A: C=1 Cold Prefill across contexts (TP8 8-GPU single-stream advantage!)
    ax = axes[0, 0]
    w = 0.26
    tp8_p1 = [cells.get(f"{ctx}x1", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    v3_p1 = [v3_cells.get(f"{ctx}x1", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    w4_p1 = [w4_cells.get(f"{ctx}x1", {}).get("p_tot", 0) / 1000.0 for ctx in CONTEXTS]
    ax.bar(x - w, tp8_p1, width=w, color="#38bdf8", label="TP8 (8x RTX 5000)")
    ax.bar(x, v3_p1, width=w, color="#a78bfa", label="4+4 V3 (8x 6000D)")
    ax.bar(x + w, w4_p1, width=w, color="#64748b", label="Wave 4 (8x 6000D)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(0, 94)
    ax.set_ylabel("Prefill (k tok/s)")
    ax.set_title("Single-Stream Cold Prefill (C=1) - 8-GPU Latency Advantage", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=3, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # 2B: C=16 Aggregate Cold Prefill
    ax = axes[0, 1]
    tp8_p16 = [cells.get(f"{ctx}x16", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    v3_p16 = [v3_cells.get(f"{ctx}x16", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    w4_p16 = [w4_cells.get(f"{ctx}x16", {}).get("p_tot", 0) / 1000.0 for ctx in CONTEXTS]
    ax.bar(x - w, tp8_p16, width=w, color="#38bdf8", label="TP8 (8x RTX 5000)")
    ax.bar(x, v3_p16, width=w, color="#a78bfa", label="4+4 V3 (8x 6000D)")
    ax.bar(x + w, w4_p16, width=w, color="#64748b", label="Wave 4 (8x 6000D)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(0, 94)
    ax.set_ylabel("Aggregate Prefill (k tok/s)")
    ax.set_title("High-Concurrency Cold Prefill (C=16)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=3, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # 2C: C=1 Single-Stream Decode across contexts
    ax = axes[1, 0]
    tp8_d1 = [cells.get(f"{ctx}x1", {}).get("decode_per_stream_tps", 0) for ctx in CONTEXTS]
    v3_d1 = [v3_cells.get(f"{ctx}x1", {}).get("decode_per_stream_tps", 0) for ctx in CONTEXTS]
    w4_d1 = [w4_cells.get(f"{ctx}x1", {}).get("d_single", 0) for ctx in CONTEXTS]
    ax.plot(x, tp8_d1, marker="o", linewidth=2.5, color="#38bdf8", label="TP8 (8x RTX 5000)")
    ax.plot(x, v3_d1, marker="s", linewidth=2.2, color="#a78bfa", label="4+4 V3 (8x 6000D)")
    ax.plot(x, w4_d1, marker="^", linewidth=2.0, linestyle="--", color="#94a3b8", label="Wave 4 (8x 6000D)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylabel("Decode (tok/s)")
    ax.set_title("Single-Stream Decode Speed (C=1)", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # 2D: C=32 Aggregate Decode across contexts
    ax = axes[1, 1]
    tp8_d32 = [cells.get(f"{ctx}x32", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    v3_d32 = [v3_cells.get(f"{ctx}x32", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    w4_d32 = [w4_cells.get(f"{ctx}x32", {}).get("d_tot", 0) for ctx in CONTEXTS]
    ax.plot(x, tp8_d32, marker="o", linewidth=2.5, color="#34d399", label="TP8 (8x RTX 5000)")
    ax.plot(x, v3_d32, marker="s", linewidth=2.2, color="#a78bfa", label="4+4 V3 (8x 6000D)")
    ax.plot(x, w4_d32, marker="^", linewidth=2.0, linestyle="--", color="#94a3b8", label="Wave 4 (8x 6000D)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylabel("Aggregate Decode (tok/s)")
    ax.set_title("Full-Concurrency Decode Aggregate (C=32)", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    cmp_path = out_dir / "tp8-vs-4x2v3-vs-w4-comparison.png"
    fig.savefig(cmp_path, dpi=160)
    plt.close(fig)

    # Chart 3: Dedicated Head-to-Head RTX PRO 6000D (84GB, 4+4 V3) vs RTX PRO 5000 (72GB, TP8)
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), dpi=160)
    fig.suptitle(
        "Head-to-Head: 8x RTX PRO 5000 72GB (Single-Instance TP8) vs 8x RTX PRO 6000D 84GB (4+4 V3)",
        fontsize=15, fontweight="bold", color="#f8fafc", y=0.975,
    )
    fig.text(
        0.5, 0.942,
        "DeepSeek-V4.1-Flash · Unified 48-Cell Long-Context Methodology (8K -> 1M x C=1..32, 0% Cold Prefill / 100% Warm Decode)",
        ha="center", fontsize=10.5, color="#94a3b8",
    )

    c_5000 = "#06b6d4"   # vivid cyan for RTX PRO 5000 TP8
    c_5000_alt = "#38bdf8"
    c_6000d = "#a855f7"  # rich purple for RTX PRO 6000D 4+4 V3
    c_6000d_alt = "#c084fc"

    # Panel 1: Cold Prefill (C=1 Single-Stream & C=16 High-Concurrency)
    ax = axes[0, 0]
    tp8_p1 = [cells.get(f"{ctx}x1", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    v3_p1 = [v3_cells.get(f"{ctx}x1", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    tp8_p16 = [cells.get(f"{ctx}x16", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    v3_p16 = [v3_cells.get(f"{ctx}x16", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]

    ax.plot(x, tp8_p16, marker="o", linewidth=2.8, color=c_5000, label="PRO 5000 TP8 · C=16 (Peak 78.8k)")
    ax.plot(x, tp8_p1, marker="s", linewidth=2.4, linestyle="--", color=c_5000_alt, label="PRO 5000 TP8 · C=1 (68.8k @ 1M)")
    ax.plot(x, v3_p16, marker="^", linewidth=2.6, color=c_6000d, label="PRO 6000D 4+4 V3 · C=16 (Peak 68.1k)")
    ax.plot(x, v3_p1, marker="v", linewidth=2.2, linestyle="--", color=c_6000d_alt, label="PRO 6000D 4+4 V3 · C=1 (24.6k @ 1M)")
    ax.fill_between(x, v3_p1, tp8_p1, color=c_5000, alpha=0.10)
    ax.annotate(
        "+180% @ 1M C=1\n(15.2s vs 42.5s)",
        xy=(7, tp8_p1[7]), xytext=(4.55, 51.0),
        arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.6),
        fontsize=9, fontweight="bold", color="#e0f2fe",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.92),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(18, 95)
    ax.set_ylabel("Cold Prefill Throughput (k tok/s)")
    ax.set_title("Cold Prefill: 46/48 Cells Won by PRO 5000 TP8 (Mean +39.1%)", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # Panel 2: Single-Stream & Low-Concurrency Decode (C=1 & C=2 Aggregate)
    ax = axes[0, 1]
    tp8_d1 = [cells.get(f"{ctx}x1", {}).get("decode_per_stream_tps", 0) for ctx in CONTEXTS]
    v3_d1 = [v3_cells.get(f"{ctx}x1", {}).get("decode_per_stream_tps", 0) for ctx in CONTEXTS]
    tp8_d2 = [cells.get(f"{ctx}x2", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    v3_d2 = [v3_cells.get(f"{ctx}x2", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]

    ax.plot(x, tp8_d2, marker="o", linewidth=2.6, color="#34d399", label="PRO 5000 TP8 · C=2 Total (Peak 983)")
    ax.plot(x, v3_d2, marker="^", linewidth=2.2, color="#f472b6", label="PRO 6000D 4+4 V3 · C=2 Total (Peak 829)")
    ax.plot(x, tp8_d1, marker="s", linewidth=2.8, color=c_5000, label="PRO 5000 TP8 · C=1 (Peak 744.0)")
    ax.plot(x, v3_d1, marker="v", linewidth=2.4, color=c_6000d, label="PRO 6000D 4+4 V3 · C=1 (Peak 429.6)")
    ax.fill_between(x, v3_d1, tp8_d1, color=c_5000, alpha=0.14)
    ax.annotate(
        "512K C=1: 744.0 tok/s\n(+106% vs 6000D 361.2)",
        xy=(6, tp8_d1[6]), xytext=(3.1, 805),
        arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.6),
        fontsize=8.8, fontweight="bold", color="#e0f2fe",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.92),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(250, 1150)
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("Low-Concurrency Decode (C=1 & C=2): C=1 Mean +66.9%", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # Panel 3: Mid & Full Concurrency Decode (C=8, C=16, C=32 Aggregate)
    ax = axes[1, 0]
    tp8_d8 = [cells.get(f"{ctx}x8", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    v3_d8 = [v3_cells.get(f"{ctx}x8", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    tp8_d16 = [cells.get(f"{ctx}x16", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    v3_d16 = [v3_cells.get(f"{ctx}x16", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    tp8_d32 = [cells.get(f"{ctx}x32", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    v3_d32 = [v3_cells.get(f"{ctx}x32", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]

    ax.plot(x, tp8_d32, marker="o", linewidth=2.6, color=c_5000, label="PRO 5000 TP8 · C=32 (Peak 3,168 / 3,487 ov)")
    ax.plot(x, v3_d32, marker="o", linewidth=2.4, linestyle="--", color=c_6000d, label="PRO 6000D 4+4 V3 · C=32 (Peak 3,383)")
    ax.plot(x, tp8_d16, marker="s", linewidth=2.3, color="#34d399", label="PRO 5000 TP8 · C=16 (Peak 2,484)")
    ax.plot(x, v3_d16, marker="s", linewidth=2.1, linestyle="--", color="#f472b6", label="PRO 6000D 4+4 V3 · C=16 (Peak 2,362)")
    ax.plot(x, tp8_d8, marker="^", linewidth=2.2, color="#fbbf24", label="PRO 5000 TP8 · C=8 (Peak 1,804)")
    ax.plot(x, v3_d8, marker="^", linewidth=2.0, linestyle="--", color="#fb923c", label="PRO 6000D 4+4 V3 · C=8 (Peak 1,684)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(1000, 4100)
    ax.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax.set_xlabel("Context Length")
    ax.set_title("Mid & Full Concurrency Decode (C=8 / 16 / 32)", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # Panel 4: System, Latency, Memory & Power Scorecard (PRO 5000 TP8 Relative to 6000D 4+4 V3 = 1.0x)
    ax = axes[1, 1]
    metrics = [
        ("128K DRAM ZKV1 Restore Speed", 322.3 / 68.7, "68.7ms vs 322.3ms (4.69x)"),
        ("1M C=1 Cold Prefill Speed", 42.45 / 15.17, "15.17s vs 42.45s (2.80x)"),
        ("ZKV1 Lossless Compression Ratio", 9.94 / 4.95, "9.94x vs 4.95x (2.01x)"),
        ("Vision Single-Img TTFT Speed", 118.0 / 60.5, "60.5ms vs 118ms (1.95x)"),
        ("C=1 Avg Decode Speed (8K..1M)", 1.669, "+66.9% mean (1.67x)"),
        ("b1/w8 Hardware Step Speed", 9.83 / 6.44, "6.44ms vs 9.83ms (1.53x)"),
        ("Pure-VRAM FP4 KV Pool Size", 27.25 / 21.93, "27.25M vs 21.93M (+24.3%)"),
        ("48-Cell Matrix Total Speed", 47.0 / 36.43, "36.4m vs 47.0m (1.29x)"),
        ("Peak Power Efficiency (1/W)", 3177.1 / 2800.5, "2,801W vs 3,177W (-377W)"),
    ]
    y_pos = np.arange(len(metrics))
    vals = [m[1] for m in metrics]
    bar_colors = ["#06b6d4" if v >= 1.5 else "#34d399" for v in vals]
    bars = ax.barh(y_pos, vals, color=bar_colors, height=0.62, edgecolor="#0f172a")
    ax.axvline(1.0, color="#a855f7", linestyle="--", linewidth=1.8, label="RTX PRO 6000D 4+4 V3 Baseline (1.0x)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([m[0] for m in metrics], fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 6.8)
    ax.set_xlabel("Relative Advantage of 8x RTX PRO 5000 TP8 (Higher = Better, >1.0x Beats 6000D 4+4)")
    ax.set_title("System, Latency, KV Capacity & Power Scorecard (PRO 5000 vs 6000D)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x")
    for bar, (_, v, lbl) in zip(bars, metrics):
        ax.text(v + 0.08, bar.get_y() + bar.get_height() / 2, lbl,
                va="center", ha="left", fontsize=8.6, fontweight="bold", color="#f8fafc")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.925])
    h2h_path = out_dir / "rtx6000d-4x2-vs-rtx5000-tp8-comparison.png"
    fig.savefig(h2h_path, dpi=160)
    plt.close(fig)
    return dash_path, cmp_path, h2h_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Render TP8 charts and exact 48-cell Markdown tables")
    ap.add_argument("--tp8-json", required=True)
    ap.add_argument("--v3-json", default="D:/project/hyperflare_86kd/bench/reports/matrix-hf4x2-v3-48of48.json")
    ap.add_argument("--report02-md", default="D:/project/hyperflare_86kd/bench/reports/02-tf500-hyperflare-4x2-同口径长上下文测速矩阵.md")
    ap.add_argument("--out-dir", default="D:/project/hyperflare_86kd/bench/reports")
    ap.add_argument("--tables-out", default="")
    args = ap.parse_args()

    tp8_data = json.loads(Path(args.tp8_json).read_text(encoding="utf-8"))
    v3_path = Path(args.v3_json)
    v3_data = json.loads(v3_path.read_text(encoding="utf-8")) if v3_path.is_file() else None
    w4_cells = parse_w4_from_report(Path(args.report02_md))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dash, cmp_png, h2h_png = render_charts(tp8_data, v3_data, w4_cells, out_dir)
    print(f"Rendered charts: {dash} , {cmp_png} , {h2h_png}")

    compact_md = format_compact_48_table(tp8_data["cells"])
    raw_md = format_raw_48_table(tp8_data["cells"], (v3_data or {}).get("cells") or {}, w4_cells)
    if args.tables_out:
        Path(args.tables_out).write_text(
            "## COMPACT_48\n\n" + compact_md + "\n\n## RAW_48\n\n" + raw_md + "\n",
            encoding="utf-8",
        )
        print(f"Wrote tables to {args.tables_out}")
    else:
        print(compact_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
