import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def file_hash(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_files(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]


def validate_label(label_path: Path, class_count: int) -> List[str]:
    errors = []
    if not label_path.exists():
        return [f"missing label: {label_path}"]
    for index, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{label_path}:{index} expected 5 columns")
            continue
        try:
            cls_id = int(float(parts[0]))
            values = [float(v) for v in parts[1:]]
        except ValueError:
            errors.append(f"{label_path}:{index} contains non-numeric values")
            continue
        if cls_id < 0 or cls_id >= class_count:
            errors.append(f"{label_path}:{index} class id {cls_id} out of range")
        xc, yc, bw, bh = values
        if not all(0.0 <= value <= 1.0 for value in values):
            errors.append(f"{label_path}:{index} bbox value outside [0,1]")
        if bw <= 0 or bh <= 0:
            errors.append(f"{label_path}:{index} bbox width/height must be positive")
        if xc - bw / 2 < -0.001 or xc + bw / 2 > 1.001 or yc - bh / 2 < -0.001 or yc + bh / 2 > 1.001:
            errors.append(f"{label_path}:{index} bbox extends outside image")
    return errors


def split_paths(data: Dict, split: str, data_file: Path) -> List[Tuple[Path, Path]]:
    root = Path(data.get("path", "."))
    if not root.is_absolute():
        root = (data_file.parent / root).resolve()
    split_value = data[split]
    split_entries = split_value if isinstance(split_value, list) else [split_value]
    paths = []
    for entry in split_entries:
        image_dir = root / str(entry)
        label_dir = root / str(entry).replace("images", "labels", 1)
        paths.append((image_dir, label_dir))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a YOLO dataset for water-surface trash detection.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--hash-duplicates", action="store_true")
    args = parser.parse_args()

    data = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    class_count = len(data.get("names", {}))
    all_errors: List[str] = []
    totals = {}
    seen_hashes: Dict[str, Path] = {}
    duplicates = []

    for split in ["train", "val", "test"]:
        if split not in data:
            continue
        split_total = 0
        for image_dir, label_dir in split_paths(data, split, args.data):
            images = image_files(image_dir)
            split_total += len(images)
            for image_path in images:
                label_path = label_dir / image_path.relative_to(image_dir).with_suffix(".txt")
                all_errors.extend(validate_label(label_path, class_count))
                if args.hash_duplicates:
                    digest = file_hash(image_path)
                    if digest in seen_hashes:
                        duplicates.append((seen_hashes[digest], image_path))
                    else:
                        seen_hashes[digest] = image_path
        totals[split] = split_total

    print("Dataset totals:", totals)
    if duplicates:
        print(f"Duplicate images: {len(duplicates)}")
        for first, second in duplicates[:20]:
            print(f"  {first} == {second}")
    if all_errors:
        print(f"Validation failed with {len(all_errors)} issues.")
        for error in all_errors[:100]:
            print("  " + error)
        raise SystemExit(1)
    print("Validation passed.")


if __name__ == "__main__":
    main()
