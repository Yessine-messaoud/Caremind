"""Train a YOLO care-symbol detector on the clean dataset (`prepare_label_dataset.py`).

Augmentation is online (Ultralytics), tuned for care labels: no flips (they mirror the
digits and the P / F / W letters), small rotations and perspective (labels are photographed
at an angle, on fabric), colour jitter, mosaic for small symbols.

Usage (GPU, extra `vision-train`):
    python eval/train_label_detector.py --data data/label_symbols/data.yaml --name y11s_640
Weights: models/label_detector/<name>/weights/best.pt (git-ignored).
"""

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AUGMENTATION: dict[str, float] = {
    "fliplr": 0.0,
    "flipud": 0.0,
    "degrees": 10.0,
    "shear": 2.0,
    "perspective": 0.0005,
    "translate": 0.1,
    "scale": 0.5,
    "hsv_h": 0.015,
    "hsv_s": 0.5,
    "hsv_v": 0.4,
    "mosaic": 1.0,
    "mixup": 0.0,
    "erasing": 0.0,
}


def dataset_hash(data_yaml: Path) -> str:
    """Hash of every label file: a run is tied to the exact annotations it saw."""
    digest = hashlib.sha256()
    for label in sorted(data_yaml.parent.rglob("labels/*.txt")):
        digest.update(label.name.encode())
        digest.update(label.read_bytes())
    return digest.hexdigest()[:12]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/label_symbols/data.yaml"))
    parser.add_argument("--model", default="yolo11s.pt", help="pretrained checkpoint")
    parser.add_argument("--name", default="y11s_640")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    from ultralytics import YOLO  # type: ignore[attr-defined,unused-ignore]

    project = Path("models/label_detector").resolve()
    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        device=args.device,
        project=str(project),
        name=args.name,
        exist_ok=True,
        workers=2,  # Windows: dataloader workers are processes, keep it small
        plots=True,
        **AUGMENTATION,
    )
    manifest: dict[str, Any] = {
        "name": args.name,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "dataset": str(args.data),
        "dataset_hash": dataset_hash(args.data),
        "base_model": args.model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "seed": args.seed,
        "augmentation": AUGMENTATION,
        "weights": str(project / args.name / "weights" / "best.pt"),
    }
    out = Path("eval/results/label_detector")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.train.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
