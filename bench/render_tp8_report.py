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
        "font.sans-serif": [
            "Microsoft YaHei",
            "PingFang SC",
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
            "SimHei",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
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

    # Chart 1: 4-panel TP8 RTX PRO 5000 Dashboard (Chinese)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=160)
    fig.suptitle(
        "HyperFlare 单实例 TP8 (8×RTX PRO 5000 72GB) — 48 格长上下文实测看板",
        fontsize=15.5, fontweight="bold", color="#f8fafc", y=0.98,
    )

    # Panel A: Cold Prefill Heatmap
    ax = axes[0, 0]
    im1 = ax.imshow(p_mat / 1000.0, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(CONCURRENCIES)))
    ax.set_xticklabels([f"{c}并发" for c in CONCURRENCIES])
    ax.set_yticks(range(len(CONTEXTS)))
    ax.set_yticklabels(CONTEXTS)
    ax.set_title("冷 Prefill 整机总吞吐（k tok/s，0% 缓存命中）", fontsize=11.5, fontweight="bold")
    p_lo, p_hi = float(p_mat.min()), float(p_mat.max())
    for i in range(len(CONTEXTS)):
        for j in range(len(CONCURRENCIES)):
            val = p_mat[i, j]
            if val > 0:
                norm_v = (val - p_lo) / max(1e-6, p_hi - p_lo)
                ax.text(j, i, f"{val/1000:.1f}k", ha="center", va="center",
                        color="#0f172a" if norm_v > 0.58 else "#f8fafc", fontsize=8.8, fontweight="bold")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: Aggregate Decode Heatmap
    ax = axes[0, 1]
    im2 = ax.imshow(d_mat, aspect="auto", cmap="magma")
    ax.set_xticks(range(len(CONCURRENCIES)))
    ax.set_xticklabels([f"{c}并发" for c in CONCURRENCIES])
    ax.set_yticks(range(len(CONTEXTS)))
    ax.set_yticklabels(CONTEXTS)
    ax.set_title("稳态并发 Decode 窗口总吞吐（tok/s，100% 命中）", fontsize=11.5, fontweight="bold")
    d_lo, d_hi = float(d_mat.min()), float(d_mat.max())
    for i in range(len(CONTEXTS)):
        for j in range(len(CONCURRENCIES)):
            val = d_mat[i, j]
            if val > 0:
                norm_v = (val - d_lo) / max(1e-6, d_hi - d_lo)
                ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                        color="#0f172a" if norm_v > 0.58 else "#f8fafc", fontsize=8.8, fontweight="bold")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    # Panel C: Per-Stream Decode Speed vs Context Length
    ax = axes[1, 0]
    colors = ["#38bdf8", "#34d399", "#fbbf24", "#fb923c", "#f472b6", "#c084fc"]
    x = np.arange(len(CONTEXTS))
    for j, c in enumerate(CONCURRENCIES):
        ax.plot(x, ds_mat[:, j], marker="o", linewidth=2.2, label=f"{c}并发", color=colors[j])
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylabel("单流解码速度（tok/s）")
    ax.set_xlabel("上下文长度")
    ax.set_title("8K → 1M 长上下文单流 Decode 速度曲线", fontsize=11.5, fontweight="bold")
    ax.grid(True)
    ax.legend(ncol=3, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # Panel D: Cold Prefill Single vs Peak vs Context Length
    ax = axes[1, 1]
    ax.plot(x, p_mat[:, 0] / 1000.0, marker="s", linewidth=2.4, color="#38bdf8", label="单流（1并发）")
    ax.plot(x, p_mat[:, 3] / 1000.0, marker="^", linewidth=2.4, color="#34d399", label="中并发（8并发）")
    ax.plot(x, p_mat[:, 5] / 1000.0, marker="o", linewidth=2.4, color="#fbbf24", label="满并发（32并发）")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylabel("冷 Prefill 整机总吞吐（k tok/s）")
    ax.set_xlabel("上下文长度")
    ax.set_title("冷 Prefill 扩展趋势（单流 vs 8 并发 vs 32 并发）", fontsize=11.5, fontweight="bold")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    dash_path = out_dir / "tp8-rtx5000-dashboard.png"
    fig.savefig(dash_path, dpi=160)
    plt.close(fig)

    # Chart 2: Comparison TP8 (8x RTX PRO 5000 72GB) vs 4+4 V3 (8x 6000D 84GB) vs Wave 4 (Chinese)
    v3_cells = (v3_data or {}).get("cells") or {}
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=160)
    fig.suptitle(
        "TP8 (8×RTX PRO 5000 72GB) vs HyperFlare 4+4 V3 (8×RTX PRO 6000D) vs SGLang Wave 4 三方对比",
        fontsize=14.5, fontweight="bold", color="#f8fafc", y=0.98,
    )

    # 2A: C=1 Cold Prefill across contexts
    ax = axes[0, 0]
    w = 0.26
    tp8_p1 = [cells.get(f"{ctx}x1", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    v3_p1 = [v3_cells.get(f"{ctx}x1", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    w4_p1 = [w4_cells.get(f"{ctx}x1", {}).get("p_tot", 0) / 1000.0 for ctx in CONTEXTS]
    ax.bar(x - w, tp8_p1, width=w, color="#38bdf8", label="TP8 (8×PRO 5000)")
    ax.bar(x, v3_p1, width=w, color="#a78bfa", label="4+4 V3 (8×6000D)")
    ax.bar(x + w, w4_p1, width=w, color="#64748b", label="Wave 4 (8×6000D)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(0, 94)
    ax.set_ylabel("冷 Prefill 吞吐（k tok/s）")
    ax.set_title("单流冷 Prefill（1 并发）— 8 卡聚合首字延迟优势", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=3, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # 2B: C=16 Aggregate Cold Prefill
    ax = axes[0, 1]
    tp8_p16 = [cells.get(f"{ctx}x16", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    v3_p16 = [v3_cells.get(f"{ctx}x16", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    w4_p16 = [w4_cells.get(f"{ctx}x16", {}).get("p_tot", 0) / 1000.0 for ctx in CONTEXTS]
    ax.bar(x - w, tp8_p16, width=w, color="#38bdf8", label="TP8 (8×PRO 5000)")
    ax.bar(x, v3_p16, width=w, color="#a78bfa", label="4+4 V3 (8×6000D)")
    ax.bar(x + w, w4_p16, width=w, color="#64748b", label="Wave 4 (8×6000D)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(0, 94)
    ax.set_ylabel("冷 Prefill 整机总吞吐（k tok/s）")
    ax.set_title("高并发冷 Prefill（16 并发）", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", ncol=3, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # 2C: C=1 Single-Stream Decode across contexts
    ax = axes[1, 0]
    tp8_d1 = [cells.get(f"{ctx}x1", {}).get("decode_per_stream_tps", 0) for ctx in CONTEXTS]
    v3_d1 = [v3_cells.get(f"{ctx}x1", {}).get("decode_per_stream_tps", 0) for ctx in CONTEXTS]
    w4_d1 = [w4_cells.get(f"{ctx}x1", {}).get("d_single", 0) for ctx in CONTEXTS]
    ax.plot(x, tp8_d1, marker="o", linewidth=2.5, color="#38bdf8", label="TP8 (8×PRO 5000)")
    ax.plot(x, v3_d1, marker="s", linewidth=2.2, color="#a78bfa", label="4+4 V3 (8×6000D)")
    ax.plot(x, w4_d1, marker="^", linewidth=2.0, linestyle="--", color="#94a3b8", label="Wave 4 (8×6000D)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylabel("单流 Decode 速度（tok/s）")
    ax.set_xlabel("上下文长度")
    ax.set_title("单流解码速度对比（1 并发）", fontsize=11.5, fontweight="bold")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # 2D: C=32 Aggregate Decode across contexts
    ax = axes[1, 1]
    tp8_d32 = [cells.get(f"{ctx}x32", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    v3_d32 = [v3_cells.get(f"{ctx}x32", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    w4_d32 = [w4_cells.get(f"{ctx}x32", {}).get("d_tot", 0) for ctx in CONTEXTS]
    ax.plot(x, tp8_d32, marker="o", linewidth=2.5, color="#34d399", label="TP8 (8×PRO 5000)")
    ax.plot(x, v3_d32, marker="s", linewidth=2.2, color="#a78bfa", label="4+4 V3 (8×6000D)")
    ax.plot(x, w4_d32, marker="^", linewidth=2.0, linestyle="--", color="#94a3b8", label="Wave 4 (8×6000D)")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylabel("满并发 Decode 整机总吞吐（tok/s）")
    ax.set_xlabel("上下文长度")
    ax.set_title("满并发解码总吞吐对比（32 并发）", fontsize=11.5, fontweight="bold")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    cmp_path = out_dir / "tp8-vs-4x2v3-vs-w4-comparison.png"
    fig.savefig(cmp_path, dpi=160)
    plt.close(fig)

    # Chart 3: Dedicated Head-to-Head RTX PRO 6000D (84GB, 4+4 V3) vs RTX PRO 5000 (72GB, TP8) (Chinese)
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.4), dpi=160)
    fig.suptitle(
        "正面实测对比：8×RTX PRO 5000 72GB（单实例 TP8）vs 8×RTX PRO 6000D 84GB（4+4 V3）",
        fontsize=15.5, fontweight="bold", color="#f8fafc", y=0.975,
    )
    fig.text(
        0.5, 0.940,
        "DeepSeek-V4.1-Flash · 同口径 48 格长上下文实测（8K → 1M × 1–32 并发，0% 冷 Prefill / 100% 命中稳态 Decode）",
        ha="center", fontsize=10.8, color="#94a3b8",
    )

    c_5000 = "#06b6d4"
    c_5000_alt = "#38bdf8"
    c_6000d = "#a855f7"
    c_6000d_alt = "#c084fc"

    # Panel 1: Cold Prefill (C=1 Single-Stream & C=16 High-Concurrency)
    ax = axes[0, 0]
    tp8_p1 = [cells.get(f"{ctx}x1", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    v3_p1 = [v3_cells.get(f"{ctx}x1", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    tp8_p16 = [cells.get(f"{ctx}x16", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]
    v3_p16 = [v3_cells.get(f"{ctx}x16", {}).get("prefill_total_tps", 0) / 1000.0 for ctx in CONTEXTS]

    ax.plot(x, tp8_p16, marker="o", linewidth=2.8, color=c_5000, label="PRO 5000 TP8 · 16并发（峰值 78.8k）")
    ax.plot(x, tp8_p1, marker="s", linewidth=2.4, linestyle="--", color=c_5000_alt, label="PRO 5000 TP8 · 单流（1M 达 68.8k）")
    ax.plot(x, v3_p16, marker="^", linewidth=2.6, color=c_6000d, label="6000D 4+4 V3 · 16并发（峰值 68.1k）")
    ax.plot(x, v3_p1, marker="v", linewidth=2.2, linestyle="--", color=c_6000d_alt, label="6000D 4+4 V3 · 单流（1M 为 24.6k）")
    ax.fill_between(x, v3_p1, tp8_p1, color=c_5000, alpha=0.10)
    ax.annotate(
        "1M 单流 +180%\n（15.2s vs 42.5s）",
        xy=(7, tp8_p1[7]), xytext=(4.35, 50.0),
        arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.6),
        fontsize=9.2, fontweight="bold", color="#e0f2fe",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.92),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(18, 97)
    ax.set_ylabel("冷 Prefill 吞吐（k tok/s）")
    ax.set_title("冷 Prefill 对比：PRO 5000 TP8 46/48 格胜出（均值 +39.1%）", fontsize=11.3, fontweight="bold")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, fontsize=8.4, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # Panel 2: Single-Stream & Low-Concurrency Decode (C=1 & C=2 Aggregate)
    ax = axes[0, 1]
    tp8_d1 = [cells.get(f"{ctx}x1", {}).get("decode_per_stream_tps", 0) for ctx in CONTEXTS]
    v3_d1 = [v3_cells.get(f"{ctx}x1", {}).get("decode_per_stream_tps", 0) for ctx in CONTEXTS]
    tp8_d2 = [cells.get(f"{ctx}x2", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]
    v3_d2 = [v3_cells.get(f"{ctx}x2", {}).get("decode_total_tps", 0) for ctx in CONTEXTS]

    ax.plot(x, tp8_d2, marker="o", linewidth=2.6, color="#34d399", label="PRO 5000 TP8 · 2并发总吞吐（峰 983）")
    ax.plot(x, v3_d2, marker="^", linewidth=2.2, color="#f472b6", label="6000D 4+4 V3 · 2并发总吞吐（峰 829）")
    ax.plot(x, tp8_d1, marker="s", linewidth=2.8, color=c_5000, label="PRO 5000 TP8 · 单流（峰值 744.0）")
    ax.plot(x, v3_d1, marker="v", linewidth=2.4, color=c_6000d, label="6000D 4+4 V3 · 单流（峰值 429.6）")
    ax.fill_between(x, v3_d1, tp8_d1, color=c_5000, alpha=0.14)
    ax.annotate(
        "512K 单流 744.0 tok/s\n（较 6000D +106%）",
        xy=(6, tp8_d1[6]), xytext=(3.05, 808),
        arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.6),
        fontsize=9.0, fontweight="bold", color="#e0f2fe",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.92),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(250, 1170)
    ax.set_ylabel("Decode 吞吐（tok/s）")
    ax.set_title("单流与低并发 Decode（1/2 并发）：单流均值领先 +66.9%", fontsize=11.3, fontweight="bold")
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

    ax.plot(x, tp8_d32, marker="o", linewidth=2.6, color=c_5000, label="PRO 5000 TP8 · 32并发（峰 3,168 / 重叠 3,487）")
    ax.plot(x, v3_d32, marker="o", linewidth=2.4, linestyle="--", color=c_6000d, label="6000D 4+4 V3 · 32并发（峰 3,383）")
    ax.plot(x, tp8_d16, marker="s", linewidth=2.3, color="#34d399", label="PRO 5000 TP8 · 16并发（峰 2,484）")
    ax.plot(x, v3_d16, marker="s", linewidth=2.1, linestyle="--", color="#f472b6", label="6000D 4+4 V3 · 16并发（峰 2,362）")
    ax.plot(x, tp8_d8, marker="^", linewidth=2.2, color="#fbbf24", label="PRO 5000 TP8 · 8并发（峰 1,804）")
    ax.plot(x, v3_d8, marker="^", linewidth=2.0, linestyle="--", color="#fb923c", label="6000D 4+4 V3 · 8并发（峰 1,684）")
    ax.set_xticks(x)
    ax.set_xticklabels(CONTEXTS)
    ax.set_ylim(1000, 4200)
    ax.set_ylabel("整机总 Decode 吞吐（tok/s）")
    ax.set_xlabel("上下文长度")
    ax.set_title("中高并发 Decode 对比（8 / 16 / 32 并发）", fontsize=11.3, fontweight="bold")
    ax.grid(True)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # Panel 4: System, Latency, Memory & Power Scorecard
    ax = axes[1, 1]
    metrics = [
        ("128K DRAM ZKV1 恢复速度", 322.3 / 68.7, "68.7ms vs 322.3ms (4.69×)"),
        ("1M 单流冷 Prefill 速度", 42.45 / 15.17, "15.17s vs 42.45s (2.80×)"),
        ("CPU ZKV1 无损压缩比", 9.94 / 4.95, "9.94× vs 4.95× (2.01×)"),
        ("Vision 单图首字响应速度", 118.0 / 60.5, "60.5ms vs 118ms (1.95×)"),
        ("单流 Decode 8K–1M 均速", 1.669, "+66.9% 均值 (1.67×)"),
        ("b1/w8 硬件单步执行速度", 9.83 / 6.44, "6.44ms vs 9.83ms (1.53×)"),
        ("纯显存 FP4 KV 统一池容量", 27.25 / 21.93, "27.25M vs 21.93M (+24.3%)"),
        ("48 格全矩阵完赛速度", 47.0 / 36.43, "36.4分 vs 47.0分 (1.29×)"),
        ("整机峰值能效（低功耗优势）", 3177.1 / 2800.5, "2,801W vs 3,177W (-377W)"),
    ]
    y_pos = np.arange(len(metrics))
    vals = [m[1] for m in metrics]
    bar_colors = ["#06b6d4" if v >= 1.5 else "#34d399" for v in vals]
    bars = ax.barh(y_pos, vals, color=bar_colors, height=0.62, edgecolor="#0f172a")
    ax.axvline(1.0, color="#a855f7", linestyle="--", linewidth=1.8, label="RTX PRO 6000D 4+4 V3 基线（1.0×）")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([m[0] for m in metrics], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 6.9)
    ax.set_xlabel("8×RTX PRO 5000 TP8 相对优势倍数（越高越强，>1.0× 即领先 6000D 4+4）")
    ax.set_title("综合维度评分卡：延迟、KV 容量、压缩与能效（PRO 5000 vs 6000D）", fontsize=11.3, fontweight="bold")
    ax.grid(True, axis="x")
    for bar, (_, v, lbl) in zip(bars, metrics):
        ax.text(v + 0.08, bar.get_y() + bar.get_height() / 2, lbl,
                va="center", ha="left", fontsize=8.8, fontweight="bold", color="#f8fafc")
    ax.legend(loc="lower right", fontsize=8.6, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.922])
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
