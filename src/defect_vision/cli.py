"""Command-line interface for auditing, preparing, training, evaluating, and predicting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from defect_vision.config import load_config
from defect_vision.dataset_tools import IMAGE_EXTENSIONS, audit_dataset, prepare_datasets
from defect_vision.evaluator import evaluate_suite
from defect_vision.inference import DefectDetector
from defect_vision.reporting import generate_reports
from defect_vision.trainer import run_training_suite

DEFAULT_CONFIG = Path("configs/benchmark.yaml")


def _print_audit_summary(report: dict) -> None:
    print("\n=== VERI KUMESI DENETIM OZETI ===")
    for split, info in report["splits"].items():
        fmt = info["label_formats"]
        print(
            f"  {split.upper():<5} | gorsel={info['images']:4d} | OK={info['ok_empty_images']:3d} | "
            f"NOK={info['nok_images']:3d} | poly={fmt.get('polygon', 0):3d} | bbox={fmt.get('bbox', 0):2d} | "
            f"parca_id={info['unique_numeric_part_ids']}"
        )
    if report["warnings"]:
        print("\nUyarilar:")
        for w in report["warnings"]:
            print(f"  - {w}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="egitim.py",
        description="Bitirme Projesi - Yuzey Kusuru Tespiti ve Segmentasyon Egitim Mimarisi",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_audit = sub.add_parser("audit", help="Ham Roboflow veri kumesini denetle ve raporla")
    p_audit.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML yapilandirma dosyasi")

    # prepare
    p_prep = sub.add_parser("prepare", help="Detect (bbox) ve Segment (polygon) veri gorunumlerini olustur")
    p_prep.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML yapilandirma dosyasi")

    # common training flags helper
    def _add_train_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML yapilandirma dosyasi")
        p.add_argument("--models", nargs="+", default=None, help="Sadece belirtilen model adlarini calistir")
        p.add_argument("--epochs", type=int, default=None, help="Epoch sayisini ez")
        p.add_argument("--imgsz", type=int, default=None, help="Giris cozunurlugunu ez")
        p.add_argument("--batch", type=int, default=None, help="Batch boyutunu ez")
        p.add_argument("--exp-name", default=None, help="Deney klasor adi (experiments/<exp-name>)")
        p.add_argument(
            "--aug-profile",
            default=None,
            choices=["roboflow_preaugmented", "raw_controlled"],
            help="Veri artirma profili",
        )

    p_train = sub.add_parser("train", help="Secili modelleri egit ve run_manifest.json kaydet")
    _add_train_flags(p_train)

    p_bench = sub.add_parser("benchmark", help="Uctan uca denetim, hazirlama, egitim, degerlendirme ve raporlama")
    _add_train_flags(p_bench)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Mevcut bir deneyin run_manifest.json dosyasini degerlendir")
    p_eval.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML yapilandirma dosyasi")
    p_eval.add_argument("--exp-dir", required=True, help="Deney klasoru (run_manifest.json iceren)")

    # predict
    p_pred = sub.add_parser("predict", help="Egitilmis model ile tek gorsel veya klasor uzerinde tahmin yap")
    p_pred.add_argument("--weights", required=True, help="Model agirlik dosyasi (.pt)")
    p_pred.add_argument("--source", required=True, help="Gorsel dosyasi veya klasor yolu")
    p_pred.add_argument("--arch", default="yolo", choices=["yolo", "rtdetr"], help="Model mimarisi")
    p_pred.add_argument("--conf", type=float, default=0.25, help="Guven esigi")
    p_pred.add_argument("--imgsz", type=int, default=640, help="Giris cozunurlugu")
    p_pred.add_argument("--device", default="0", help="GPU id (0) veya cpu")
    p_pred.add_argument("--save-dir", default=None, help="Isaretlenmis gorsellerin kaydedilecegi klasor")

    # export
    p_exp = sub.add_parser("export", help="Egitilmis modeli ONNX formatina aktar")
    p_exp.add_argument("--weights", required=True, help="Model agirlik dosyasi (.pt)")
    p_exp.add_argument("--arch", default="yolo", choices=["yolo", "rtdetr"], help="Model mimarisi")
    p_exp.add_argument("--imgsz", type=int, default=640, help="Giris cozunurlugu")
    p_exp.add_argument("--opset", type=int, default=17, help="ONNX opset surumu")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(argv) if argv is not None else sys.argv[1:]
    if not args_list:
        args_list = ["benchmark"]

    parser = _build_parser()
    args = parser.parse_args(args_list)

    if args.command == "audit":
        cfg = load_config(args.config)
        report = audit_dataset(cfg.raw_dataset_dir, cfg.output_dir)
        _print_audit_summary(report)
        print(f"\nDenetim dosyalari yazildi: {cfg.output_dir / 'dataset_audit.md'}")
        return 0

    if args.command == "prepare":
        cfg = load_config(args.config)
        yamls = prepare_datasets(cfg.raw_dataset_dir, cfg.prepared_dir)
        print("Hazirlanan data.yaml dosyalari:")
        for k, v in yamls.items():
            print(f"  - {k}: {v}")
        return 0

    if args.command in {"train", "benchmark"}:
        cfg = load_config(args.config)
        exp_name = args.exp_name or cfg.experiment_name
        exp_dir = cfg.output_dir / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)

        if args.command == "benchmark":
            report = audit_dataset(cfg.raw_dataset_dir, exp_dir)
            _print_audit_summary(report)

        yamls = prepare_datasets(cfg.raw_dataset_dir, cfg.prepared_dir)
        overrides = {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "aug_profile": args.aug_profile,
        }
        manifest = run_training_suite(
            config=cfg,
            dataset_yamls=yamls,
            exp_dir=exp_dir,
            selected_models=args.models,
            overrides=overrides,
        )

        if args.command == "benchmark":
            eval_results = evaluate_suite(cfg, manifest, exp_dir)
            reports_dir = generate_reports(eval_results, exp_dir)
            print(f"\nBenchmark tamamlandi! Raporlar: {reports_dir}")
        else:
            print(f"\nEgitim tamamlandi! Manifest: {exp_dir / 'run_manifest.json'}")
        return 0

    if args.command == "evaluate":
        cfg = load_config(args.config)
        exp_dir = Path(args.exp_dir).resolve()
        manifest_path = exp_dir / "run_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"run_manifest.json not found at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        eval_results = evaluate_suite(cfg, manifest, exp_dir)
        reports_dir = generate_reports(eval_results, exp_dir)
        print(f"\nDegerlendirme ve raporlama tamamlandi: {reports_dir}")
        return 0

    if args.command == "predict":
        device: int | str = int(args.device) if str(args.device).isdigit() else args.device
        detector = DefectDetector(
            weights_path=args.weights,
            arch=args.arch,
            conf_threshold=args.conf,
            imgsz=args.imgsz,
            device=device,
        )
        src = Path(args.source).resolve()
        targets = (
            sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if src.is_dir()
            else [src]
        )
        out_payload = []
        for img_path in targets:
            save_path = (Path(args.save_dir) / img_path.name) if args.save_dir else None
            res = detector.predict(img_path, save_annotated=save_path)
            out_payload.append(res.to_dict())
        print(json.dumps(out_payload[0] if len(out_payload) == 1 else out_payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "export":
        detector = DefectDetector(
            weights_path=args.weights,
            arch=args.arch,
            imgsz=args.imgsz,
            device="cpu",
        )
        out_path = detector.export_onnx(opset=args.opset)
        print(f"ONNX model disari aktarildi: {out_path}")
        return 0

    return 1
