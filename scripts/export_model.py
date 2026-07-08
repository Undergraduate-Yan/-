import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained YOLO model for deployment.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--format", default="onnx", choices=["onnx", "engine", "openvino", "torchscript"])
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--simplify", action="store_true")
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    model.export(format=args.format, imgsz=args.imgsz, dynamic=args.dynamic, simplify=args.simplify)


if __name__ == "__main__":
    main()
