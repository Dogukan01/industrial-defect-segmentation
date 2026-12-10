"""Production inference wrapper for homography, 3D CAD visualization, and robotic sorting."""

from __future__ import annotations

import importlib.util
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from defect_vision.trainer import load_ultralytics_model


@dataclass(frozen=True)
class DefectDetection:
    """Single detected surface defect with pixel center and optional segmentation centroid."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    center_px: list[float]
    mask_centroid_px: list[float] | None
    area_px: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InspectionResult:
    """Part-level inspection decision and defect list ready for downstream CAD & PLC/MCU."""

    source: str
    image_width: int
    image_height: int
    is_nok: bool
    decision: str  # "NOK" | "OK"
    max_confidence: float
    inference_ms: float
    defects: list[DefectDetection]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "is_nok": self.is_nok,
            "decision": self.decision,
            "max_confidence": self.max_confidence,
            "inference_ms": self.inference_ms,
            "defects": [d.to_dict() for d in self.defects],
        }


class DefectDetector:
    """Unified runtime detector supporting YOLOv11/YOLO26 (det & seg) and RT-DETR checkpoints."""

    def __init__(
        self,
        weights_path: str | Path,
        arch: str = "yolo",
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        device: int | str = 0,
    ) -> None:
        self.weights_path = Path(weights_path).resolve()
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {self.weights_path}")
        self.arch = arch.lower()
        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        self.device = device
        self.model = load_ultralytics_model(self.weights_path, arch=self.arch)

    def predict(self, source: str | Path | np.ndarray, save_annotated: str | Path | None = None) -> InspectionResult:
        """Run single-image inference and extract pixel coordinates for homography mapping."""
        source_label = "<ndarray>" if isinstance(source, np.ndarray) else str(source)
        use_cuda = torch.cuda.is_available() and str(self.device).lower() != "cpu"

        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = self.model.predict(
            source=source if isinstance(source, np.ndarray) else str(source),
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        if use_cuda:
            torch.cuda.synchronize()
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        res = results[0]
        orig_h, orig_w = res.orig_shape
        names = res.names or {}

        masks_data = None
        if getattr(res, "masks", None) is not None and getattr(res.masks, "data", None) is not None:
            masks_data = res.masks.data.cpu().numpy()

        defects: list[DefectDetection] = []
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)

            for idx, (xyxy, conf, cid) in enumerate(zip(xyxy_arr, conf_arr, cls_arr)):
                x1, y1, x2, y2 = (float(v) for v in xyxy)
                cx = round((x1 + x2) / 2.0, 2)
                cy = round((y1 + y2) / 2.0, 2)
                area_px = round(max(0.0, (x2 - x1) * (y2 - y1)), 2)

                mask_centroid: list[float] | None = None
                if masks_data is not None and idx < len(masks_data):
                    mask_bin = (masks_data[idx] > 0.5).astype(np.uint8)
                    if mask_bin.shape[0] != orig_h or mask_bin.shape[1] != orig_w:
                        mask_bin = cv2.resize(mask_bin, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                    moments = cv2.moments(mask_bin)
                    if moments["m00"] > 0:
                        mcx = moments["m10"] / moments["m00"]
                        mcy = moments["m01"] / moments["m00"]
                        mask_centroid = [round(float(mcx), 2), round(float(mcy), 2)]
                        area_px = round(float(moments["m00"]), 2)

                cname = str(names.get(int(cid), cid)) if isinstance(names, dict) else str(names[int(cid)])
                defects.append(
                    DefectDetection(
                        class_id=int(cid),
                        class_name=cname,
                        confidence=round(float(conf), 4),
                        bbox_xyxy=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        center_px=[cx, cy],
                        mask_centroid_px=mask_centroid,
                        area_px=area_px,
                    )
                )

        if save_annotated is not None:
            out_img_path = Path(save_annotated)
            out_img_path.parent.mkdir(parents=True, exist_ok=True)
            plotted = res.plot()
            cv2.imwrite(str(out_img_path), plotted)

        max_conf = max((d.confidence for d in defects), default=0.0)
        is_nok = len(defects) > 0
        return InspectionResult(
            source=source_label,
            image_width=int(orig_w),
            image_height=int(orig_h),
            is_nok=is_nok,
            decision="NOK" if is_nok else "OK",
            max_confidence=round(max_conf, 4),
            inference_ms=inference_ms,
            defects=defects,
        )

    def export_onnx(self, opset: int = 17, simplify: bool = True) -> Path:
        """Export model checkpoint to ONNX if onnx package is installed."""
        if importlib.util.find_spec("onnx") is None:
            raise RuntimeError(
                "ONNX export icin 'onnx' paketi kurulu degil. Kurmak icin:\n"
                "pip install onnx onnxruntime"
            )
        exported = self.model.export(format="onnx", imgsz=self.imgsz, opset=opset, simplify=simplify)
        return Path(exported).resolve()
