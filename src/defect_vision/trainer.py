"""Model training orchestration with CUDA cleanup and per-run manifest persistence."""

from __future__ import annotations

import gc
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torchvision.ops
import torchvision.ops.boxes
from ultralytics import RTDETR, YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

from defect_vision.config import BenchmarkConfig, ModelSpec

_CUDA_NMS_CHECKED = False


def ensure_cuda_nms_compatible() -> None:
    """Ensure torchvision.ops.nms works on CUDA, falling back to CPU NMS if needed."""
    global _CUDA_NMS_CHECKED
    if _CUDA_NMS_CHECKED:
        return
    _CUDA_NMS_CHECKED = True

    if not torch.cuda.is_available():
        return

    try:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], device="cuda")
        scores = torch.tensor([0.9, 0.8], device="cuda")
        torchvision.ops.nms(boxes, scores, 0.5)
        return
    except NotImplementedError:
        print(
            "[UYARI] torchvision CUDA NMS desteklemiyor (CPU derlemesi kurulu). "
            "Cokmesini onlemek icin CPU NMS yedegi etkinlestirildi. Tam hiz icin CUDA uyumlu torchvision kurun:\n"
            "  pip install --force-reinstall --no-deps torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132"
        )
        orig_nms = torchvision.ops.nms

        def _cpu_fallback_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
            if boxes.is_cuda or scores.is_cuda:
                keep = orig_nms(boxes.detach().cpu(), scores.detach().cpu(), iou_threshold)
                return keep.to(boxes.device)
            return orig_nms(boxes, scores, iou_threshold)

        torchvision.ops.nms = _cpu_fallback_nms
        torchvision.ops.boxes.nms = _cpu_fallback_nms


def cleanup_cuda() -> None:
    """Release Python references and reclaim CUDA cached memory between model runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass


def load_ultralytics_model(weights: str | Path, arch: str) -> YOLO | RTDETR:
    """Instantiate YOLO or RTDETR model cleanly."""
    ensure_cuda_nms_compatible()
    if arch.lower() == "rtdetr":
        return RTDETR(str(weights))
    return YOLO(str(weights))


def _filter_ultralytics_args(raw_args: dict[str, Any]) -> dict[str, Any]:
    valid_keys = set(DEFAULT_CFG_DICT.keys())
    return {k: v for k, v in raw_args.items() if k in valid_keys and v is not None}


def train_single_model(
    model_spec: ModelSpec,
    data_yaml: Path,
    config: BenchmarkConfig,
    exp_dir: Path,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a single model specification and return structured run metadata."""
    overrides = overrides or {}
    runs_root = (exp_dir / "runs").resolve()
    logs_dir = (exp_dir / "logs").resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    aug_profile = overrides.get("aug_profile")
    aug_args = config.get_augmentation_args(aug_profile)

    train_args: dict[str, Any] = {
        "data": str(data_yaml.resolve()),
        "epochs": int(overrides.get("epochs") or config.training_defaults.get("epochs", 100)),
        "patience": int(config.training_defaults.get("patience", 25)),
        "cos_lr": bool(config.training_defaults.get("cos_lr", True)),
        "optimizer": str(config.training_defaults.get("optimizer", "auto")),
        "close_mosaic": int(config.training_defaults.get("close_mosaic", 10)),
        "imgsz": int(overrides.get("imgsz") or model_spec.imgsz),
        "batch": int(overrides.get("batch") or model_spec.batch),
        "device": config.hardware.get("device", 0),
        "workers": int(config.hardware.get("workers", 2)),
        "amp": bool(config.hardware.get("amp", True)),
        "cache": bool(config.hardware.get("cache", False)),
        "deterministic": bool(config.hardware.get("deterministic", True)),
        "seed": int(config.seed),
        "project": str(runs_root),
        "name": model_spec.name,
        "exist_ok": True,
        "plots": True,
        "verbose": True,
    }
    train_args.update(aug_args)
    train_args.update(model_spec.extra_args)

    # RT-DETR uses its own trainer; disable mosaic/copy_paste/close_mosaic noise cleanly
    if model_spec.arch == "rtdetr":
        train_args["mosaic"] = 0.0
        train_args["mixup"] = 0.0
        train_args["copy_paste"] = 0.0
        train_args["close_mosaic"] = 0

    filtered_args = _filter_ultralytics_args(train_args)

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    model = None
    try:
        model = load_ultralytics_model(model_spec.weights, model_spec.arch)
        model.train(**filtered_args)

        save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", runs_root / model_spec.name)).resolve()
        best_pt = save_dir / "weights" / "best.pt"
        last_pt = save_dir / "weights" / "last.pt"
        selected_pt = best_pt if best_pt.exists() else last_pt
        if not selected_pt.exists():
            raise FileNotFoundError(f"Neither best.pt nor last.pt found in {save_dir / 'weights'}")

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "name": model_spec.name,
            "arch": model_spec.arch,
            "task": model_spec.task,
            "weights_init": model_spec.weights,
            "data_yaml": str(data_yaml.resolve()),
            "imgsz": filtered_args["imgsz"],
            "batch": filtered_args["batch"],
            "epochs": filtered_args["epochs"],
            "status": "completed",
            "started_at": started_at,
            "train_time_sec": elapsed,
            "save_dir": str(save_dir),
            "best_weights": str(selected_pt),
            "last_weights": str(last_pt) if last_pt.exists() else None,
            "error": None,
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        tb = traceback.format_exc()
        err_log = logs_dir / f"{model_spec.name}.error.log"
        err_log.write_text(tb, encoding="utf-8")
        return {
            "name": model_spec.name,
            "arch": model_spec.arch,
            "task": model_spec.task,
            "weights_init": model_spec.weights,
            "data_yaml": str(data_yaml.resolve()),
            "imgsz": filtered_args.get("imgsz", model_spec.imgsz),
            "batch": filtered_args.get("batch", model_spec.batch),
            "epochs": filtered_args.get("epochs", 0),
            "status": "failed",
            "started_at": started_at,
            "train_time_sec": elapsed,
            "save_dir": str(runs_root / model_spec.name),
            "best_weights": None,
            "last_weights": None,
            "error": f"{type(exc).__name__}: {exc} (see {err_log})",
        }
    finally:
        if model is not None:
            del model
        cleanup_cuda()


def save_manifest(manifest: dict[str, Any], manifest_path: Path) -> None:
    """Persist run manifest JSON atomically."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def run_training_suite(
    config: BenchmarkConfig,
    dataset_yamls: dict[str, Path],
    exp_dir: Path,
    selected_models: list[str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train all enabled (or explicitly selected) models and save run_manifest.json incrementally."""
    exp_dir = Path(exp_dir).resolve()
    exp_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = exp_dir / "run_manifest.json"

    if selected_models:
        wanted = set(selected_models)
        specs = [m for m in config.models if m.name in wanted]
        missing = sorted(wanted - {m.name for m in specs})
        if missing:
            raise ValueError(f"Unknown model name(s): {', '.join(missing)}")
    else:
        specs = [m for m in config.models if m.enabled]

    if not specs:
        raise ValueError("No models selected or enabled for training.")

    manifest: dict[str, Any] = {
        "experiment_name": exp_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_yamls": {k: str(v.resolve()) for k, v in dataset_yamls.items()},
        "augmentation_profile": (overrides or {}).get("aug_profile") or config.augmentation_profile,
        "runs": [],
    }
    save_manifest(manifest, manifest_path)

    for idx, spec in enumerate(specs, start=1):
        print(f"\n[{idx}/{len(specs)}] Training {spec.name} ({spec.arch}/{spec.task}, imgsz={spec.imgsz}, batch={spec.batch})...")
        data_yaml = dataset_yamls[spec.task]
        run_info = train_single_model(spec, data_yaml=data_yaml, config=config, exp_dir=exp_dir, overrides=overrides)
        manifest["runs"].append(run_info)
        save_manifest(manifest, manifest_path)
        print(f"[{idx}/{len(specs)}] {spec.name} -> {run_info['status']} ({run_info['train_time_sec']}s)")

    return manifest
