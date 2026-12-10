"""Dataset auditing, detect/segment view preparation, and leakage-free grouped splitting."""

from __future__ import annotations

import collections
import json
import os
import re
import shutil
import statistics
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PART_ID_RE = re.compile(r"^(\d+)")


def _load_data_yaml(dataset_dir: Path) -> tuple[list[str], dict[str, Any]]:
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found at {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    names = data.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names.keys())]
    return [str(n) for n in names], data


def _extract_part_prefix(filename: str) -> str:
    stem = Path(filename).stem
    if "_png.rf." in stem:
        return stem.split("_png.rf.", 1)[0]
    if ".rf." in stem:
        return stem.split(".rf.", 1)[0]
    return stem


def _extract_numeric_part_id(prefix: str) -> str:
    match = PART_ID_RE.match(prefix)
    if match:
        return match.group(1)
    digits = "".join(ch for ch in prefix if ch.isdigit())
    return digits or prefix


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, val))


def _parse_label_line(
    line: str,
) -> tuple[str, int, tuple[float, float, float, float], list[tuple[float, float]]] | tuple[str, None, None, None]:
    parts = line.strip().split()
    if not parts:
        return "empty", None, None, None
    try:
        cls_id = int(float(parts[0]))
    except ValueError:
        return "malformed", None, None, None

    coords = parts[1:]
    if len(coords) == 4:
        try:
            cx, cy, w, h = (float(v) for v in coords)
        except ValueError:
            return "malformed", None, None, None
        x1 = _clamp01(cx - w / 2.0)
        y1 = _clamp01(cy - h / 2.0)
        x2 = _clamp01(cx + w / 2.0)
        y2 = _clamp01(cy + h / 2.0)
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if bw <= 0.0 or bh <= 0.0:
            return "malformed", None, None, None
        bcx = _clamp01((x1 + x2) / 2.0)
        bcy = _clamp01((y1 + y2) / 2.0)
        poly = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        return "bbox", cls_id, (bcx, bcy, bw, bh), poly

    if len(coords) >= 6 and len(coords) % 2 == 0:
        try:
            vals = [_clamp01(float(v)) for v in coords]
        except ValueError:
            return "malformed", None, None, None
        pts = [(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if bw <= 0.0 or bh <= 0.0:
            return "malformed", None, None, None
        bcx = _clamp01((x1 + x2) / 2.0)
        bcy = _clamp01((y1 + y2) / 2.0)
        return "polygon", cls_id, (bcx, bcy, bw, bh), pts

    return "malformed", None, None, None


def _list_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def audit_dataset(raw_dataset_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Audit raw Roboflow dataset for formats, class balance, sizes, and split leakage."""
    raw_dir = Path(raw_dataset_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    names, raw_yaml = _load_data_yaml(raw_dir)
    num_classes = len(names)

    splits_summary: dict[str, Any] = {}
    split_part_ids: dict[str, set[str]] = {}
    split_prefixes: dict[str, set[str]] = {}

    for split in ("train", "valid", "test"):
        img_dir = raw_dir / split / "images"
        lbl_dir = raw_dir / split / "labels"
        images = _list_images(img_dir)
        img_stems = {p.stem: p for p in images}
        lbl_files = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        lbl_stems = {p.stem: p for p in lbl_files}

        missing_labels = sorted(set(img_stems.keys()) - set(lbl_stems.keys()))
        orphan_labels = sorted(set(lbl_stems.keys()) - set(img_stems.keys()))

        resolutions: collections.Counter[str] = collections.Counter()
        img_dims: dict[str, tuple[int, int]] = {}
        for img_path in images:
            with Image.open(img_path) as im:
                w, h = im.size
            resolutions[f"{w}x{h}"] += 1
            img_dims[img_path.stem] = (w, h)

        empty_count = 0
        non_empty_count = 0
        format_counts: collections.Counter[str] = collections.Counter()
        mixed_bbox_files: list[str] = []
        malformed_files: list[str] = []
        class_instances: collections.Counter[int] = collections.Counter()
        class_images: collections.Counter[int] = collections.Counter()
        per_class_widths: dict[int, list[float]] = collections.defaultdict(list)
        per_class_heights: dict[int, list[float]] = collections.defaultdict(list)
        prefixes: set[str] = set()
        part_ids: set[str] = set()

        for stem, img_path in img_stems.items():
            prefix = _extract_part_prefix(img_path.name)
            prefixes.add(prefix)
            part_ids.add(_extract_numeric_part_id(prefix))

            lbl_path = lbl_stems.get(stem)
            if lbl_path is None:
                continue
            raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not raw_lines:
                empty_count += 1
                continue

            non_empty_count += 1
            img_w, img_h = img_dims[stem]
            seen_classes: set[int] = set()
            for ln in raw_lines:
                kind, cls_id, bbox, _ = _parse_label_line(ln)
                format_counts[kind] += 1
                if kind == "malformed" or cls_id is None or bbox is None:
                    malformed_files.append(lbl_path.name)
                    continue
                if kind == "bbox":
                    mixed_bbox_files.append(lbl_path.name)
                class_instances[cls_id] += 1
                seen_classes.add(cls_id)
                per_class_widths[cls_id].append(bbox[2] * img_w)
                per_class_heights[cls_id].append(bbox[3] * img_h)
            for cls_id in seen_classes:
                class_images[cls_id] += 1

        split_prefixes[split] = prefixes
        split_part_ids[split] = part_ids

        per_class_stats: list[dict[str, Any]] = []
        for cid in range(num_classes):
            ws = per_class_widths.get(cid, [])
            hs = per_class_heights.get(cid, [])
            per_class_stats.append(
                {
                    "class_id": cid,
                    "class_name": names[cid],
                    "instances": int(class_instances[cid]),
                    "images": int(class_images[cid]),
                    "width_px": {
                        "min": round(min(ws), 2) if ws else None,
                        "median": round(statistics.median(ws), 2) if ws else None,
                        "max": round(max(ws), 2) if ws else None,
                    },
                    "height_px": {
                        "min": round(min(hs), 2) if hs else None,
                        "median": round(statistics.median(hs), 2) if hs else None,
                        "max": round(max(hs), 2) if hs else None,
                    },
                }
            )

        splits_summary[split] = {
            "images": len(images),
            "labels": len(lbl_files),
            "ok_empty_images": empty_count,
            "nok_images": non_empty_count,
            "missing_labels": missing_labels,
            "orphan_labels": orphan_labels,
            "resolutions": dict(resolutions),
            "label_formats": dict(format_counts),
            "bbox_files": sorted(set(mixed_bbox_files)),
            "malformed_files": sorted(set(malformed_files)),
            "unique_prefixes": len(prefixes),
            "unique_numeric_part_ids": len(part_ids),
            "per_class": per_class_stats,
        }

    overlap: dict[str, Any] = {}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        shared_ids = sorted(
            split_part_ids[a] & split_part_ids[b],
            key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
        )
        overlap[f"{a}_vs_{b}"] = {
            "prefix_overlap": len(split_prefixes[a] & split_prefixes[b]),
            "numeric_part_id_overlap_count": len(shared_ids),
            "shared_numeric_part_ids": shared_ids,
        }

    warnings: list[str] = []
    if raw_yaml.get("train", "").startswith(".."):
        warnings.append(
            "Ham data.yaml icindeki 'path' ile goreli '../train/images' yollari tutarsiz; prepared_datasets altinda duzeltilmelidir."
        )

    for split, info in splits_summary.items():
        fmt = info["label_formats"]
        if fmt.get("bbox", 0) > 0 and fmt.get("polygon", 0) > 0:
            warnings.append(
                f"{split} kumesinde karisik etiket formati tespit edildi "
                f"(polygon={fmt.get('polygon', 0)}, bbox={fmt.get('bbox', 0)}): {info['bbox_files']}."
            )
        if info["malformed_files"]:
            warnings.append(f"{split} kumesinde hatali etiket satirlari var: {info['malformed_files']}.")
        for cls_info in info["per_class"]:
            if cls_info["instances"] == 0:
                warnings.append(
                    f"{split} kumesinde '{cls_info['class_name']}' (sinif {cls_info['class_id']}) icin 0 ornek bulunuyor."
                )
            elif cls_info["width_px"]["median"] is not None and (
                cls_info["width_px"]["median"] < 16 or cls_info["height_px"]["median"] < 16
            ):
                warnings.append(
                    f"{split} kumesinde '{cls_info['class_name']}' cok kucuk piksel boyutunda "
                    f"(medyan {cls_info['width_px']['median']}x{cls_info['height_px']['median']} px); "
                    "random erasing kapatilmali ve v2 veride daha yuksek cozunurluk tercih edilmelidir."
                )

    for pair_name, ov in overlap.items():
        if ov["numeric_part_id_overlap_count"] > 0:
            warnings.append(
                f"{pair_name} arasinda {ov['numeric_part_id_overlap_count']} ortak parca numarasi (ornegin 10a/10b/10c) "
                "bulundu; cekim/parca bazli veri sizintisi riski vardir."
            )

    report = {
        "raw_dataset_dir": str(raw_dir),
        "num_classes": num_classes,
        "class_names": names,
        "splits": splits_summary,
        "leakage_overlap": overlap,
        "warnings": warnings,
    }

    (out_dir / "dataset_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_audit_markdown(report, out_dir / "dataset_audit.md")
    return report


def _write_audit_markdown(report: dict[str, Any], md_path: Path) -> None:
    lines = [
        "# Veri Kumesi Denetim Raporu",
        "",
        f"- **Kaynak Dizin:** `{report['raw_dataset_dir']}`",
        f"- **Sinif Sayisi:** {report['num_classes']}",
        f"- **Siniflar:** {', '.join(report['class_names'])}",
        "",
        "## Bolum Ozeti",
        "",
        "| Bolum | Gorsel | OK (Bos) | NOK (Kusurlu) | Polygon | BBox | Benzersiz Parca ID | Cozunurluk |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for split, info in report["splits"].items():
        fmt = info["label_formats"]
        res_str = ", ".join(f"{k} ({v})" for k, v in info["resolutions"].items())
        lines.append(
            f"| {split} | {info['images']} | {info['ok_empty_images']} | {info['nok_images']} | "
            f"{fmt.get('polygon', 0)} | {fmt.get('bbox', 0)} | {info['unique_numeric_part_ids']} | {res_str} |"
        )

    lines.extend(["", "## Sinif Bazli Dagilim ve Piksel Boyutlari", ""])
    for split, info in report["splits"].items():
        lines.append(f"### {split.upper()}")
        lines.append("")
        lines.append("| ID | Sinif | Ornek | Gorsel | Genislik px (min/med/max) | Yukseklik px (min/med/max) |")
        lines.append("|---:|---|---:|---:|---|---|")
        for c in info["per_class"]:
            w, h = c["width_px"], c["height_px"]
            w_str = f"{w['min']}/{w['median']}/{w['max']}" if w["min"] is not None else "-"
            h_str = f"{h['min']}/{h['median']}/{h['max']}" if h["min"] is not None else "-"
            lines.append(f"| {c['class_id']} | {c['class_name']} | {c['instances']} | {c['images']} | {w_str} | {h_str} |")
        lines.append("")

    lines.extend(["## Uyarilar ve Bulgular", ""])
    for w in report["warnings"]:
        lines.append(f"- {w}")
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _format_bbox_line(cls_id: int, bbox: tuple[float, float, float, float]) -> str:
    cx, cy, w, h = bbox
    return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _format_poly_line(cls_id: int, poly: list[tuple[float, float]]) -> str:
    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in poly)
    return f"{cls_id} {coords}"


def prepare_datasets(raw_dataset_dir: Path, prepared_dir: Path) -> dict[str, Path]:
    """Create clean detect (bbox) and segment (polygon) views without mutating raw dataset."""
    raw_dir = Path(raw_dataset_dir).resolve()
    prep_root = Path(prepared_dir).resolve()
    names, _ = _load_data_yaml(raw_dir)

    # Clear stale Ultralytics cache files so regenerated labels are always read fresh
    if prep_root.exists():
        for cache_file in prep_root.rglob("*.cache"):
            cache_file.unlink()

    outputs: dict[str, Path] = {}
    for task_mode in ("detect", "segment"):
        task_root = prep_root / task_mode
        for split in ("train", "valid", "test"):
            src_img_dir = raw_dir / split / "images"
            src_lbl_dir = raw_dir / split / "labels"
            dst_img_dir = task_root / split / "images"
            dst_lbl_dir = task_root / split / "labels"
            dst_img_dir.mkdir(parents=True, exist_ok=True)
            dst_lbl_dir.mkdir(parents=True, exist_ok=True)

            # Remove obsolete files from previous runs if any
            images = _list_images(src_img_dir)
            valid_img_names = {p.name for p in images}
            for old in dst_img_dir.iterdir():
                if old.is_file() and old.name not in valid_img_names:
                    old.unlink()

            valid_lbl_names = {f"{p.stem}.txt" for p in images}
            for old in dst_lbl_dir.iterdir():
                if old.is_file() and old.name not in valid_lbl_names:
                    old.unlink()

            for img_path in images:
                _link_or_copy(img_path, dst_img_dir / img_path.name)
                src_lbl = src_lbl_dir / f"{img_path.stem}.txt"
                dst_lbl = dst_lbl_dir / f"{img_path.stem}.txt"

                if not src_lbl.exists():
                    dst_lbl.write_text("", encoding="utf-8")
                    continue

                raw_lines = [ln.strip() for ln in src_lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if not raw_lines:
                    dst_lbl.write_text("", encoding="utf-8")
                    continue

                converted: list[str] = []
                for ln in raw_lines:
                    kind, cls_id, bbox, poly = _parse_label_line(ln)
                    if kind == "malformed" or cls_id is None or bbox is None or poly is None:
                        continue
                    if task_mode == "detect":
                        converted.append(_format_bbox_line(cls_id, bbox))
                    else:
                        converted.append(_format_poly_line(cls_id, poly))

                dst_lbl.write_text(("\n".join(converted) + "\n") if converted else "", encoding="utf-8")

        yaml_content = {
            "path": str(task_root),
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
            "nc": len(names),
            "names": names,
        }
        yaml_path = task_root / "data.yaml"
        with yaml_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(yaml_content, fh, sort_keys=False, allow_unicode=True)
        outputs[task_mode] = yaml_path

    return outputs


def create_grouped_split(
    raw_unaugmented_dir: Path,
    out_dir: Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Path:
    """Create a leakage-free train/valid/test split grouped by numeric part ID.

    Designed for unaugmented Roboflow exports (before applying Roboflow split/augmentations)
    so views from the same physical part (e.g. 13a, 13b, 13c) stay in a single split.
    """
    src_root = Path(raw_unaugmented_dir).resolve()
    dst_root = Path(out_dir).resolve()
    names, _ = _load_data_yaml(src_root)

    records: list[dict[str, Any]] = []
    for candidate_split in ("train", "valid", "test", ""):
        img_dir = (src_root / candidate_split / "images") if candidate_split else (src_root / "images")
        lbl_dir = (src_root / candidate_split / "labels") if candidate_split else (src_root / "labels")
        for img_path in _list_images(img_dir):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            cls_counts: collections.Counter[int] = collections.Counter()
            if lbl_path.exists():
                for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    _, cid, _, _ = _parse_label_line(ln)
                    if cid is not None:
                        cls_counts[cid] += 1
            # Stratify label: rarest present class, or -1 for OK/empty images
            strat_label = min(cls_counts.keys()) if cls_counts else -1
            group_id = _extract_numeric_part_id(_extract_part_prefix(img_path.name))
            records.append(
                {
                    "img_path": img_path,
                    "lbl_path": lbl_path if lbl_path.exists() else None,
                    "group": group_id,
                    "strat": strat_label,
                }
            )

    if not records:
        raise ValueError(f"No images found under {src_root}")

    n_splits = max(3, int(round(1.0 / max(val_ratio, test_ratio, 0.1))))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = [r["strat"] for r in records]
    groups = [r["group"] for r in records]
    folds = list(sgkf.split(records, y, groups))

    val_folds = max(1, round(val_ratio * n_splits))
    test_folds = max(1, round(test_ratio * n_splits))
    test_idx = {idx for f in range(test_folds) for idx in folds[f][1]}
    val_idx = {idx for f in range(test_folds, min(n_splits - 1, test_folds + val_folds)) for idx in folds[f][1]}

    for idx, rec in enumerate(records):
        split = "test" if idx in test_idx else ("valid" if idx in val_idx else "train")
        dst_img_dir = dst_root / split / "images"
        dst_lbl_dir = dst_root / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)
        _link_or_copy(rec["img_path"], dst_img_dir / rec["img_path"].name)
        dst_lbl = dst_lbl_dir / f"{rec['img_path'].stem}.txt"
        if rec["lbl_path"] is not None:
            shutil.copy2(rec["lbl_path"], dst_lbl)
        else:
            dst_lbl.write_text("", encoding="utf-8")

    yaml_path = dst_root / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "path": str(dst_root),
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
                "nc": len(names),
                "names": names,
            },
            fh,
            sort_keys=False,
            allow_unicode=True,
        )
    return yaml_path
