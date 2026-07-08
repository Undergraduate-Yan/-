import argparse
from pathlib import Path
from typing import Dict

import yaml


def load_training_config(path: Path, profile: str) -> Dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    profiles = payload.get("profiles", {})
    if profile not in profiles:
        choices = ", ".join(sorted(profiles))
        raise SystemExit(f"Unknown profile '{profile}'. Available profiles: {choices}")
    merged = dict(payload.get("common", {}))
    merged.update(profiles[profile])
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11 for public water-surface trash datasets.")
    parser.add_argument("--profile", default="small", help="Training profile name from configs/training_8gb.yaml.")
    parser.add_argument("--data", type=Path, default=Path("dataset/yolo/water_trash/data.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/training_8gb.yaml"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="backend/runs/train")
    parser.add_argument("--name", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(f"Dataset config not found: {args.data}")

    from ultralytics import YOLO

    config = load_training_config(args.config, args.profile)
    model_name = config.pop("model")
    run_name = args.name or f"water_trash_{args.profile}"
    model = YOLO(model_name)
    model.train(
        data=str(args.data),
        device=args.device,
        project=args.project,
        name=run_name,
        resume=args.resume,
        **config,
    )


if __name__ == "__main__":
    main()
