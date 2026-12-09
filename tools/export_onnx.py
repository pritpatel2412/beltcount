"""Export YOLO26n (or fallback YOLO model) to ONNX via Ultralytics (isolated from runtime)."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Sequence

import onnxruntime as ort


def export_to_onnx(
    model_name: str = "yolo26n.pt",
    imgsz: int = 640,
    out_path: str | Path = "weights/yolo26n.onnx",
    dynamic: bool = False,
    nms: bool = True,
) -> Path:
    """Export Ultralytics PyTorch model to ONNX and inspect runtime I/O tensors."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/tmp/ultralytics").resolve()))
    from ultralytics import YOLO

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    src_path = Path(model_name)
    tmp_pt: Path | None = None
    # Prevent Ultralytics from overwriting sibling <stem>.onnx when exporting to a different out_path
    if src_path.exists() and out_file.resolve() != src_path.with_suffix(".onnx").resolve():
        tmp_dir = Path("results/tmp/export")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_pt = tmp_dir / src_path.name
        shutil.copy2(src_path, tmp_pt)
        model = YOLO(str(tmp_pt))
    else:
        model = YOLO(model_name)
    exported = Path(str(model.export(format="onnx", imgsz=imgsz, simplify=True, dynamic=dynamic, nms=nms)))
    if exported.resolve() != out_file.resolve():
        shutil.move(str(exported), str(out_file))
    if tmp_pt is not None and tmp_pt.exists():
        tmp_pt.unlink()

    sess = ort.InferenceSession(str(out_file), providers=["CPUExecutionProvider"])
    in_info = [(i.name, i.shape) for i in sess.get_inputs()]
    out_info = [(o.name, o.shape) for o in sess.get_outputs()]
    print(f"Exported {model_name} -> {out_file} | inputs={in_info} | outputs={out_info}")
    return out_file


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.export_onnx")
    parser.add_argument("--model", default="yolo26n.pt", help="Ultralytics model name or .pt path")
    parser.add_argument("--imgsz", type=int, default=640, help="Square ONNX inference size")
    parser.add_argument("--out", default="weights/yolo26n.onnx", help="Destination .onnx path")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic spatial/batch axes")
    args = parser.parse_args(argv)
    export_to_onnx(args.model, args.imgsz, args.out, dynamic=args.dynamic)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
