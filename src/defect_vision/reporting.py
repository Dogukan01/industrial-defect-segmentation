"""Thesis-ready CSV/JSON tables and 300-DPI comparison charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_reports(eval_results: dict[str, Any], exp_dir: Path) -> Path:
    """Export CSV/JSON summaries and 300-DPI thesis charts under exp_dir/reports."""
    reports_dir = (Path(exp_dir) / "reports").resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)

    models = eval_results.get("models", [])
    opt_split = eval_results.get("threshold_optimization_split", "val")

    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    for m in models:
        name = m["name"]
        lat = m.get("latency", {})
        for split, sdata in m.get("splits", {}).items():
            obj = sdata["object_metrics"]
            part = sdata["part_level"]

            # On non-optimization splits (e.g. test), report the threshold chosen on val to avoid leakage
            if split == opt_split:
                part_row = part["best_f1"]
            else:
                part_row = part.get("fixed_threshold_result") or part["best_f1"]

            summary_rows.append(
                {
                    "model": name,
                    "arch": m["arch"],
                    "task": m["task"],
                    "imgsz": m["imgsz"],
                    "split": split,
                    "precision": obj.get("precision"),
                    "recall": obj.get("recall"),
                    "f1": obj.get("f1"),
                    "map50": obj.get("map50"),
                    "map50_95": obj.get("map50_95"),
                    "seg_map50": obj.get("seg_map50"),
                    "seg_map50_95": obj.get("seg_map50_95"),
                    "part_threshold": part_row.get("threshold"),
                    "part_f1": part_row.get("f1"),
                    "part_precision": part_row.get("precision"),
                    "part_recall": part_row.get("recall"),
                    "part_fpr": part_row.get("fpr"),
                    "part_fnr": part_row.get("fnr"),
                    "low_fnr_threshold": part["low_fnr"].get("threshold"),
                    "low_fnr_fpr": part["low_fnr"].get("fpr"),
                    "low_fnr_fnr": part["low_fnr"].get("fnr"),
                    "latency_mean_ms": lat.get("latency_mean_ms"),
                    "latency_p95_ms": lat.get("latency_p95_ms"),
                    "fps": lat.get("fps"),
                    "train_time_sec": m.get("train_time_sec"),
                }
            )

            for c in sdata.get("per_class", []):
                per_class_rows.append(
                    {
                        "model": name,
                        "task": m["task"],
                        "split": split,
                        "class_id": c["class_id"],
                        "class_name": c["class_name"],
                        "present_in_split": c["present_in_split"],
                        "precision": c["precision"],
                        "recall": c["recall"],
                        "f1": c["f1"],
                        "ap50": c["ap50"],
                        "ap50_95": c["ap50_95"],
                    }
                )

            curve_df = pd.DataFrame(part.get("curve", []))
            if not curve_df.empty:
                curve_df.to_csv(reports_dir / f"thresholds_{name}_{split}.csv", index=False)

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.DataFrame(per_class_rows)

    summary_df.to_csv(reports_dir / "comparison_summary.csv", index=False)
    (reports_dir / "comparison_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    per_class_df.to_csv(reports_dir / "per_class_metrics.csv", index=False)

    if not summary_df.empty:
        _plot_model_comparison(summary_df, reports_dir / "model_comparison.png")
    if not per_class_df.empty:
        _plot_per_class_ap50(per_class_df, reports_dir / "per_class_ap50.png")
    if models:
        _plot_threshold_tradeoff(models, opt_split, reports_dir / "threshold_tradeoff.png")

    return reports_dir


def _plot_model_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    target_split = "test" if "test" in set(summary_df["split"]) else summary_df["split"].iloc[0]
    df = summary_df[summary_df["split"] == target_split].copy()
    if df.empty:
        return

    models = df["model"].tolist()
    x = np.arange(len(models))
    metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("map50", "mAP@50"),
    ]
    width = 0.18

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2.2, 1.0]})

    for i, (col, label) in enumerate(metrics):
        vals = [0.0 if pd.isna(v) else float(v) for v in df[col]]
        bars = ax1.bar(x + (i - 1.5) * width, vals, width, label=label)
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15, ha="right")
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Skor")
    ax1.set_title(f"Model Performans Karsilastirmasi ({target_split.upper()})")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", ncol=2, fontsize=8)

    lat_vals = [0.0 if pd.isna(v) else float(v) for v in df["latency_mean_ms"]]
    lat_bars = ax2.bar(x, lat_vals, width=0.5, color="#3b82f6")
    for bar, val in zip(lat_bars, lat_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(lat_vals + [1.0]) * 0.02,
            f"{val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=15, ha="right")
    ax2.set_ylabel("Ortalama Cikarim Suresi (ms)")
    ax2.set_title("GPU Cikarim Hizi")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_per_class_ap50(per_class_df: pd.DataFrame, out_path: Path) -> None:
    target_split = "val" if "val" in set(per_class_df["split"]) else per_class_df["split"].iloc[0]
    df = per_class_df[per_class_df["split"] == target_split].copy()
    if df.empty:
        return

    pivot = df.pivot(index="class_name", columns="model", values="ap50")
    fig, ax = plt.subplots(figsize=(max(7, len(pivot.columns) * 2.1), 4.8))
    data = pivot.fillna(0.0).values
    im = ax.imshow(data, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title(f"Sinif Bazli AP@50 ({target_split.upper()})")

    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            raw_val = pivot.iloc[r, c]
            txt = "-" if pd.isna(raw_val) else f"{float(raw_val):.3f}"
            color = "white" if (not pd.isna(raw_val) and float(raw_val) > 0.55) else "black"
            ax.text(c, r, txt, ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, label="AP@50")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_threshold_tradeoff(models: list[dict[str, Any]], split: str, out_path: Path) -> None:
    n = len(models)
    cols = min(2, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.2 * rows), squeeze=False)

    for idx, m in enumerate(models):
        ax = axes[idx // cols][idx % cols]
        sdata = m.get("splits", {}).get(split)
        if not sdata:
            ax.set_visible(False)
            continue
        curve = sdata["part_level"].get("curve", [])
        if not curve:
            ax.set_visible(False)
            continue

        ts = [r["threshold"] for r in curve]
        f1s = [r["f1"] for r in curve]
        fprs = [r["fpr"] for r in curve]
        fnrs = [r["fnr"] for r in curve]

        ax.plot(ts, f1s, marker="o", markersize=3, label="Part F1", color="#16a34a")
        ax.plot(ts, fprs, marker="s", markersize=3, label="FPR (Yanlis Alarm)", color="#ea580c")
        ax.plot(ts, fnrs, marker="^", markersize=3, label="FNR (Kacirilan Kusur)", color="#dc2626")

        best_t = sdata["part_level"]["best_f1"]["threshold"]
        ax.axvline(best_t, linestyle="--", color="#334155", alpha=0.7, label=f"Best F1 t={best_t:.2f}")

        ax.set_title(f"{m['name']} ({split.upper()})")
        ax.set_xlabel("Guven Esigi (Confidence)")
        ax.set_ylabel("Oran")
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.5, loc="best")

    for j in range(n, rows * cols):
        axes[j // cols][j % cols].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
