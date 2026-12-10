"""Configuration dataclasses and YAML loader for defect benchmark experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelSpec:
    """Single model experiment specification."""

    name: str
    arch: str  # "yolo" | "rtdetr"
    task: str  # "detect" | "segment"
    weights: str
    imgsz: int = 640
    batch: int = 8
    enabled: bool = True
    extra_args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation, threshold sweep, and latency benchmarking settings."""

    splits: list[str]
    threshold_optimization_split: str
    conf_start: float
    conf_stop: float
    conf_step: float
    max_fnr_target: float
    latency_warmup: int
    latency_runs: int

    def build_conf_grid(self) -> list[float]:
        """Return rounded confidence threshold grid from start to stop inclusive."""
        grid: list[float] = []
        val = self.conf_start
        while val <= self.conf_stop + 1e-9:
            grid.append(round(val, 4))
            val += self.conf_step
        return grid


@dataclass(frozen=True)
class BenchmarkConfig:
    """Full resolved benchmark configuration."""

    repo_root: Path
    experiment_name: str
    raw_dataset_dir: Path
    prepared_dir: Path
    output_dir: Path
    seed: int
    hardware: dict[str, Any]
    training_defaults: dict[str, Any]
    augmentation_profile: str
    augmentation_profiles: dict[str, dict[str, Any]]
    evaluation: EvalConfig
    models: list[ModelSpec]

    def get_augmentation_args(self, profile_override: str | None = None) -> dict[str, Any]:
        """Return augmentation hyperparameters for the active or overridden profile."""
        profile_name = profile_override or self.augmentation_profile
        if profile_name not in self.augmentation_profiles:
            available = ", ".join(sorted(self.augmentation_profiles.keys()))
            raise ValueError(f"Unknown augmentation profile '{profile_name}'. Available: {available}")
        return dict(self.augmentation_profiles[profile_name])


def _resolve_path(raw_path: str, base_dir: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_config(config_path: str | Path, repo_root: str | Path | None = None) -> BenchmarkConfig:
    """Load and validate benchmark configuration from YAML."""
    cfg_path = Path(config_path).resolve()
    root = Path(repo_root).resolve() if repo_root else cfg_path.parent.parent.resolve()

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    project = raw.get("project", {})
    eval_raw = raw.get("evaluation", {})
    conf_grid = eval_raw.get("conf_grid", {})

    eval_cfg = EvalConfig(
        splits=list(eval_raw.get("splits", ["val", "test"])),
        threshold_optimization_split=str(eval_raw.get("threshold_optimization_split", "val")),
        conf_start=float(conf_grid.get("start", 0.05)),
        conf_stop=float(conf_grid.get("stop", 0.90)),
        conf_step=float(conf_grid.get("step", 0.05)),
        max_fnr_target=float(eval_raw.get("max_fnr_target", 0.05)),
        latency_warmup=int(eval_raw.get("latency_warmup", 10)),
        latency_runs=int(eval_raw.get("latency_runs", 50)),
    )

    models: list[ModelSpec] = []
    for item in raw.get("models", []):
        arch = str(item["arch"]).lower()
        task = str(item.get("task", "detect")).lower()
        if arch not in {"yolo", "rtdetr"}:
            raise ValueError(f"Unsupported arch '{arch}' in model '{item.get('name')}'")
        if task not in {"detect", "segment"}:
            raise ValueError(f"Unsupported task '{task}' in model '{item.get('name')}'")
        models.append(
            ModelSpec(
                name=str(item["name"]),
                arch=arch,
                task=task,
                weights=str(item["weights"]),
                imgsz=int(item.get("imgsz", 640)),
                batch=int(item.get("batch", 8)),
                enabled=bool(item.get("enabled", True)),
                extra_args=dict(item.get("extra_args", {})),
            )
        )

    return BenchmarkConfig(
        repo_root=root,
        experiment_name=str(project.get("experiment_name", "bitirme_benchmark")),
        raw_dataset_dir=_resolve_path(str(project.get("raw_dataset_dir", "dataset")), root),
        prepared_dir=_resolve_path(str(project.get("prepared_dir", "prepared_datasets")), root),
        output_dir=_resolve_path(str(project.get("output_dir", "experiments")), root),
        seed=int(project.get("seed", 42)),
        hardware=dict(raw.get("hardware", {})),
        training_defaults=dict(raw.get("training_defaults", {})),
        augmentation_profile=str(raw.get("augmentation_profile", "roboflow_preaugmented")),
        augmentation_profiles={k: dict(v) for k, v in raw.get("augmentation_profiles", {}).items()},
        evaluation=eval_cfg,
        models=models,
    )
