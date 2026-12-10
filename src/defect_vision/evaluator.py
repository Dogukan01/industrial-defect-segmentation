"""Evaluation suite: object metrics, part-level threshold optimization, and GPU latency."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

from defect_vision.config import BenchmarkConfig
from defect_vision.dataset_tools import IMAGE_EXTENSIONS
from defect_vision.trainer import cleanup_cuda, load_ultralytics_model


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return None if math.isnan(fval) or math.isinf(fval) else round(fval, 6)


def _compute_f1(p: float | None, r: float | None) -> float | None:
    if p is None or r is None:
        return None
    if p + r <= 0.0:
        return 0.0
    return round(2.0 * p * r / (p + r), 6)


def _resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path, list[str]]:
    with data_yaml.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    base = Path(data.get("path", data_yaml.parent))
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()

    split_key = "val" if split in {"val", "valid"} else split
    rel_img = data.get(split_key)
    if rel_img is None:
        raise ValueError(f"Split '{split_key}' not defined in {data_yaml}")

    img_dir = Path(rel_img)
    if not img_dir.is_absolute():
        img_dir = (base / img_dir).resolve()

    lbl_dir = img_dir.parent / "labels"
    names = data.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names.keys())]
    return img_dir, lbl_dir, [str(n) for n in names]


def evaluate_object_metrics(
    model: Any,
    data_yaml: Path,
    split: str,
    imgsz: int,
    device: Any,
    eval_project_dir: Path,
    run_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Ultralytics val() on a split and safely extract overall & per-class metrics."""
    val_split = "val" if split in {"val", "valid"} else split
    metrics = model.val(
        data=str(data_yaml.resolve()),
        split=val_split,
        imgsz=imgsz,
        device=device,
        batch=4,
        workers=2,
        verbose=False,
        plots=True,
        project=str(eval_project_dir.resolve()),
        name=f"{run_name}_{val_split}",
        exist_ok=True,
    )

    _, _, class_names = _resolve_split_dirs(data_yaml, val_split)

    box = metrics.box
    box_p = _safe_float(getattr(box, "mp", None))
    box_r = _safe_float(getattr(box, "mr", None))
    overall: dict[str, Any] = {
        "precision": box_p,
        "recall": box_r,
        "f1": _compute_f1(box_p, box_r),
        "map50": _safe_float(getattr(box, "map50", None)),
        "map50_95": _safe_float(getattr(box, "map", None)),
        "seg_precision": None,
        "seg_recall": None,
        "seg_f1": None,
        "seg_map50": None,
        "seg_map50_95": None,
    }

    seg = getattr(metrics, "seg", None)
    if seg is not None:
        seg_p = _safe_float(getattr(seg, "mp", None))
        seg_r = _safe_float(getattr(seg, "mr", None))
        overall.update(
            {
                "seg_precision": seg_p,
                "seg_recall": seg_r,
                "seg_f1": _compute_f1(seg_p, seg_r),
                "seg_map50": _safe_float(getattr(seg, "map50", None)),
                "seg_map50_95": _safe_float(getattr(seg, "map", None)),
            }
        )

    ap_indices_raw = getattr(metrics, "ap_class_index", None)
    if ap_indices_raw is None:
        ap_indices_raw = getattr(box, "ap_class_index", [])
    ap_indices = [int(x) for x in ap_indices_raw] if ap_indices_raw is not None else []
    idx_to_pos = {cls_id: pos for pos, cls_id in enumerate(ap_indices)}

    per_class: list[dict[str, Any]] = []
    for cid, cname in enumerate(class_names):
        if cid not in idx_to_pos:
            per_class.append(
                {
                    "class_id": cid,
                    "class_name": cname,
                    "present_in_split": False,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "ap50": None,
                    "ap50_95": None,
                }
            )
            continue

        pos = idx_to_pos[cid]
        p_c, r_c, ap50_c, ap_c = box.class_result(pos)
        p_val = _safe_float(p_c)
        r_val = _safe_float(r_c)
        per_class.append(
            {
                "class_id": cid,
                "class_name": cname,
                "present_in_split": True,
                "precision": p_val,
                "recall": r_val,
                "f1": _compute_f1(p_val, r_val),
                "ap50": _safe_float(ap50_c),
                "ap50_95": _safe_float(ap_c),
            }
        )

    return overall, per_class


def _compute_part_metrics_at_threshold(
    gt_flags: list[bool], max_confs: list[float], threshold: float
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for gt_nok, conf in zip(gt_flags, max_confs):
        pred_nok = conf >= threshold
        if gt_nok and pred_nok:
            tp += 1
        elif (not gt_nok) and pred_nok:
            fp += 1
        elif (not gt_nok) and (not pred_nok):
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    acc = (tp + tn) / len(gt_flags) if gt_flags else 0.0
    return {
        "threshold": round(threshold, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "accuracy": round(acc, 6),
    }


def sweep_part_thresholds(
    model: Any,
    data_yaml: Path,
    split: str,
    imgsz: int,
    device: Any,
    conf_grid: list[float],
    max_fnr_target: float,
    fixed_threshold: float | None = None,
) -> dict[str, Any]:
    """Compute part-level OK/NOK metrics across confidence thresholds."""
    img_dir, lbl_dir, _ = _resolve_split_dirs(data_yaml, split)
    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    gt_flags: list[bool] = []
    for img_path in images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        is_nok = False
        if lbl_path.exists():
            is_nok = any(ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines())
        gt_flags.append(is_nok)

    min_conf = max(0.005, min(0.01, min(conf_grid) if conf_grid else 0.01))
    max_confs: list[float] = []
    results = model.predict(
        source=[str(p) for p in images],
        imgsz=imgsz,
        conf=min_conf,
        device=device,
        verbose=False,
        stream=True,
    )
    for res in results:
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            max_confs.append(float(boxes.conf.max().item()))
        else:
            max_confs.append(0.0)

    curve = [_compute_part_metrics_at_threshold(gt_flags, max_confs, t) for t in conf_grid]

    best_f1_row = max(
        curve,
        key=lambda row: (row["f1"], -row["fnr"], row["threshold"]),
    )

    compliant = [row for row in curve if row["fnr"] <= max_fnr_target + 1e-9]
    if compliant:
        low_fnr_row = min(
            compliant,
            key=lambda row: (row["fpr"], -row["threshold"], -row["f1"]),
        )
        low_fnr_met = True
    else:
        low_fnr_row = min(
            curve,
            key=lambda row: (row["fnr"], row["fpr"], -row["f1"]),
        )
        low_fnr_met = False

    fixed_row = (
        _compute_part_metrics_at_threshold(gt_flags, max_confs, fixed_threshold)
        if fixed_threshold is not None
        else None
    )

    return {
        "num_images": len(images),
        "num_ok": sum(1 for g in gt_flags if not g),
        "num_nok": sum(1 for g in gt_flags if g),
        "curve": curve,
        "best_f1": best_f1_row,
        "low_fnr": low_fnr_row,
        "low_fnr_target_met": low_fnr_met,
        "fixed_threshold_result": fixed_row,
    }


def benchmark_latency(
    model: Any,
    image_paths: list[Path],
    imgsz: int,
    device: Any,
    warmup: int = 10,
    runs: int = 50,
) -> dict[str, float]:
    """Measure pure in-memory inference latency (excluding disk I/O) on GPU/CPU."""
    frames: list[np.ndarray] = []
    for p in image_paths[:10]:
        img = cv2.imread(str(p))
        if img is not None:
            frames.append(img)
    if not frames:
        raise ValueError("No readable images found for latency benchmark.")

    use_cuda = torch.cuda.is_available() and str(device).lower() != "cpu"

    for i in range(warmup):
        model.predict(source=frames[i % len(frames)], imgsz=imgsz, device=device, verbose=False)
    if use_cuda:
        torch.cuda.synchronize()

    timings_ms: list[float] = []
    for i in range(runs):
        frame = frames[i % len(frames)]
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(source=frame, imgsz=imgsz, device=device, verbose=False)
        if use_cuda:
            torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(timings_ms))
    p95_ms = float(np.percentile(timings_ms, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "latency_mean_ms": round(mean_ms, 3),
        "latency_p95_ms": round(p95_ms, 3),
        "fps": round(fps, 2),
    }


def evaluate_suite(config: BenchmarkConfig, manifest: dict[str, Any], exp_dir: Path) -> dict[str, Any]:
    """Evaluate all completed models in a run manifest across val/test splits + latency."""
    exp_dir = Path(exp_dir).resolve()
    eval_project_dir = exp_dir / "eval_runs"
    eval_project_dir.mkdir(parents=True, exist_ok=True)

    device = config.hardware.get("device", 0)
    conf_grid = config.evaluation.build_conf_grid()
    opt_split = config.evaluation.threshold_optimization_split

    evaluated_models: list[dict[str, Any]] = []
    for run in manifest.get("runs", []):
        if run.get("status") != "completed" or not run.get("best_weights"):
            continue

        run_name = run["name"]
        arch = run["arch"]
        task = run["task"]
        imgsz = int(run["imgsz"])
        data_yaml = Path(run["data_yaml"])
        weights_path = Path(run["best_weights"])

        print(f"\nEvaluating {run_name} ({weights_path.name})...")
        model = load_ultralytics_model(weights_path, arch=arch)
        try:
            split_results: dict[str, Any] = {}

            # Ensure threshold optimization split is evaluated first so its chosen threshold can be applied to test
            ordered_splits = [opt_split] + [s for s in config.evaluation.splits if s != opt_split]
            chosen_conf: float | None = None

            for split in ordered_splits:
                obj_metrics, per_class = evaluate_object_metrics(
                    model=model,
                    data_yaml=data_yaml,
                    split=split,
                    imgsz=imgsz,
                    device=device,
                    eval_project_dir=eval_project_dir,
                    run_name=run_name,
                )
                fixed_t = None if split == opt_split else chosen_conf
                part_res = sweep_part_thresholds(
                    model=model,
                    data_yaml=data_yaml,
                    split=split,
                    imgsz=imgsz,
                    device=device,
                    conf_grid=conf_grid,
                    max_fnr_target=config.evaluation.max_fnr_target,
                    fixed_threshold=fixed_t,
                )
                if split == opt_split:
                    chosen_conf = part_res["best_f1"]["threshold"]

                split_results[split] = {
                    "object_metrics": obj_metrics,
                    "per_class": per_class,
                    "part_level": part_res,
                }

            test_img_dir, _, _ = _resolve_split_dirs(data_yaml, "test")
            lat_images = sorted(
                p for p in test_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            latency = benchmark_latency(
                model=model,
                image_paths=lat_images,
                imgsz=imgsz,
                device=device,
                warmup=config.evaluation.latency_warmup,
                runs=config.evaluation.latency_runs,
            )

            evaluated_models.append(
                {
                    "name": run_name,
                    "arch": arch,
                    "task": task,
                    "imgsz": imgsz,
                    "best_weights": str(weights_path),
                    "train_time_sec": run.get("train_time_sec"),
                    "val_selected_threshold": chosen_conf,
                    "latency": latency,
                    "splits": split_results,
                }
            )
        finally:
            del model
            cleanup_cuda()

    eval_payload = {
        "experiment_name": manifest.get("experiment_name", exp_dir.name),
        "threshold_optimization_split": opt_split,
        "max_fnr_target": config.evaluation.max_fnr_target,
        "models": evaluated_models,
    }
    (exp_dir / "evaluation_results.json").write_text(
        json.dumps(eval_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return eval_payload
