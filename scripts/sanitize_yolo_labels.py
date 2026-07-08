import argparse
from pathlib import Path
from typing import List, Optional, Tuple


def sanitize_row(parts: List[str], min_size: float) -> Optional[Tuple[str, str]]:
    if len(parts) != 5:
        return None
    cls_id = str(int(float(parts[0])))
    xc, yc, bw, bh = [float(value) for value in parts[1:]]

    x1 = max(0.0, xc - bw / 2)
    y1 = max(0.0, yc - bh / 2)
    x2 = min(1.0, xc + bw / 2)
    y2 = min(1.0, yc + bh / 2)
    bw = x2 - x1
    bh = y2 - y1
    if bw <= min_size or bh <= min_size:
        return None
    xc = x1 + bw / 2
    yc = y1 + bh / 2
    row = f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
    return cls_id, row


def sanitize_file(path: Path, min_size: float) -> Tuple[int, int, int]:
    kept = 0
    dropped = 0
    changed = 0
    rows = []
    original = path.read_text(encoding="utf-8")
    for line in original.splitlines():
        if not line.strip():
            continue
        sanitized = sanitize_row(line.split(), min_size)
        if sanitized is None:
            dropped += 1
            continue
        _, row = sanitized
        rows.append(row)
        kept += 1
        if row != line.strip():
            changed += 1
    updated = "\n".join(rows) + ("\n" if rows else "")
    if updated != original:
        path.write_text(updated, encoding="utf-8")
    return kept, dropped, changed


def main() -> None:
    parser = argparse.ArgumentParser(description="Clip YOLO labels to image boundaries and drop invalid boxes.")
    parser.add_argument("--labels", type=Path, required=True, help="Label directory or one label file.")
    parser.add_argument("--min-size", type=float, default=1e-6)
    args = parser.parse_args()

    label_paths = [args.labels] if args.labels.is_file() else sorted(args.labels.rglob("*.txt"))
    total_kept = 0
    total_dropped = 0
    total_changed = 0
    changed_files = 0
    for path in label_paths:
        kept, dropped, changed = sanitize_file(path, args.min_size)
        total_kept += kept
        total_dropped += dropped
        total_changed += changed
        if changed or dropped:
            changed_files += 1
    print(
        {
            "files": len(label_paths),
            "changed_files": changed_files,
            "kept_boxes": total_kept,
            "dropped_boxes": total_dropped,
            "changed_boxes": total_changed,
        }
    )


if __name__ == "__main__":
    main()
