"""Local dataset indexer for the Dataset Ninja Google Recaptcha Image archive.

Never downloads or serves arbitrary URLs. Copy extracted image files into a
local directory and run this script to build a vetted path-only manifest.
"""
import argparse
import json
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CATEGORIES = {"car", "other", "crosswalk", "bus", "hydrant", "palm",
              "traffic_light", "bicycle", "bridge", "stair", "chimney", "motorcycle"}

def index(root: Path, output: Path, limit: int = 5000):
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected dataset directory")
    images = []
    for file in sorted(root.rglob("*")):
        if len(images) >= limit:
            break
        if file.is_symlink() or not file.is_file() or file.suffix.lower() not in EXTENSIONS:
            continue
        parts = {p.lower().replace("-", "_") for p in file.relative_to(root).parts[:-1]}
        labels = sorted(parts & CATEGORIES)
        if not labels:
            continue
        rel = file.relative_to(root).as_posix()
        if file.stat().st_size > 8 * 1024 * 1024:
            continue
        images.append({"path": rel, "labels": labels})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"version": 1, "images": images}, indent=2), encoding="utf-8")
    return len(images)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="Extracted dataset directory")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("fixtures") / "index.json")
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()
    print(f"Indexed {index(args.directory, args.output, args.limit)} images")
