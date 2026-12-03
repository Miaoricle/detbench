"""Collect per-model result files into a markdown table and a speed/accuracy plot.

A result file (results/<run>.json) looks like:
  {"model": "YOLO11n", "params_m": 2.6, "epochs": 100, "imgsz": 640,
   "metrics": {...output of evaluate()...},
   "errors": {...output of errors.analyse()...},
   "latency": {"gpu": {...measure()...}, "cpu": {...}}}
"""

from __future__ import annotations

import json
from pathlib import Path


def load_results(results_dir: str | Path) -> list[dict]:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*.json"))]
    return sorted(runs, key=lambda r: -(r["metrics"].get("map") or 0))


def _fmt(x, digits=3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def summary_table(runs: list[dict]) -> str:
    head = "| Model | Params (M) | mAP50-95 | mAP50 | GPU p50 (ms) | CPU p50 (ms) |\n|---|---:|---:|---:|---:|---:|"
    rows = []
    for r in runs:
        m, lat = r["metrics"], r.get("latency", {})
        rows.append(
            f"| {r['model']} | {_fmt(r.get('params_m'), 1)} | {_fmt(m.get('map'))} | {_fmt(m.get('map50'))} "
            f"| {_fmt(lat.get('gpu', {}).get('p50_ms'), 1)} | {_fmt(lat.get('cpu', {}).get('p50_ms'), 1)} |"
        )
    return "\n".join([head, *rows])


def per_class_table(runs: list[dict]) -> str:
    if not runs:
        return ""
    classes = list(runs[0]["metrics"]["per_class"])
    head = "| Model | " + " | ".join(classes) + " |\n|---|" + "---:|" * len(classes)
    rows = [
        f"| {r['model']} | " + " | ".join(_fmt(r["metrics"]["per_class"][c]["ap50"]) for c in classes) + " |"
        for r in runs
    ]
    return "\n".join([head, *rows])


def plot_speed_accuracy(runs: list[dict], out_path: str | Path, device: str = "gpu") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = [
        (r["latency"][device]["p50_ms"], r["metrics"]["map"], r["model"])
        for r in runs
        if device in r.get("latency", {})
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for x, y, name in pts:
        ax.scatter(x, y, s=36, color="#1f4e79", zorder=3)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel(f"{device.upper()} latency, batch 1, p50 (ms)  — lower is better")
    ax.set_ylabel("mAP50-95 on test split  — higher is better")
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def deploy_table(rows: list[dict]) -> str:
    """Markdown table for exported variants of one model.

    Each row: {"variant", "device" ("gpu"|"cpu"), "size_mb", "map", "map50", "p50_ms"}.
    The first row per device is the baseline for the speed-up and mAP change columns.
    """
    base = {}
    for r in rows:
        base.setdefault(r["device"], r)
    lines = [
        "| Variant | Device | File (MB) | mAP50-95 | Δ mAP50-95 | mAP50 | p50 (ms) | Speed-up |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        b = base[r["device"]]
        d = round(r["map"] - b["map"], 3)
        delta = "–" if r is b else "0.000" if d == 0 else f"{d:+.3f}"
        speed = f"{b['p50_ms'] / r['p50_ms']:.1f}x" if r is not b else "1.0x"
        lines.append(
            f"| {r['variant']} | {r['device'].upper()} | {r['size_mb']:.1f} | {r['map']:.3f} | {delta} "
            f"| {r['map50']:.3f} | {r['p50_ms']:.1f} | {speed} |"
        )
    return "\n".join(lines)
