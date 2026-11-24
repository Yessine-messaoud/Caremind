# Care-symbol detector: results (`y11s_640`)

YOLO11s (COCO-pretrained), 640 px, trained on `data/label_symbols` (dataset hash `2f80b04469bd`,
built by `eval/prepare_label_dataset.py` from the two Roboflow exports: 207 distinct photos,
56 classes, split by photo). Early stop at epoch 84, best epoch 59. Manifest: `y11s_640.train.json`.

## Detection (box level, Ultralytics `val`)

| Split | Photos | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| valid (used for early stopping) | 33 | 0.622 | 0.665 | 0.721 | 0.564 |
| test (held out) | 36 | 0.526 | 0.516 | 0.536 | 0.380 |

## Label reading (symbol set per label, threshold 0.5, not tuned)

`real_photos`: 11 web photos of real labels, never used for training or tuning
(`eval/labels/real_photos.jsonl`, hand-annotated). `labels`: the 12 synthetic labels.

| Set | Reader | Material P / R | Symbol P | Symbol R | All symbols right | p50 |
|---|---|---|---|---|---|---|
| real_photos | `qwen2.5vl:3b` | 83.3 % / 100 % | 48.2 % | 48.2 % | 0 % | 4.0 s |
| real_photos | `qwen2.5vl:3b` + `y11s_640` | 83.3 % / 100 % | **82.7 %** | **76.8 %** | 18.2 % | 2.1 s |
| labels (synthetic) | `qwen2.5vl:3b` | 94.1 % / 94.1 % | 43.1 % | 40.0 % | 0 % | 3.5 s |
| labels (synthetic) | `qwen2.5vl:3b` + `y11s_640` | 94.1 % / 94.1 % | **80.9 %** | **69.1 %** | 8.3 % | 1.6 s |

The detector roughly doubles symbol precision and recall; composition still comes from the
vision model, unchanged.

## Error patterns (real photos)

- **Gentle-cycle bars** under the wash tub are missed (`wash_30_gentle` → `wash_30`,
  `wash_40_gentle` → `wash_30`/`wash_40`): the main cause of "not all symbols right".
- Iron dots occasionally off by one (`iron_medium` ↔ `iron_low`).
- Hand wash read as `wash_30` once; a few tiny symbols (drip dry) missed.
- No inversion of a prohibition (e.g. `bleach_no` → `bleach_any`) was observed.

## Caveats

- n = 11 real photos: a direction, not a precise estimate. The test split (36 photos) is the
  larger held-out measure; its photos share sources with training, so it is optimistic.
- Three real-photo annotations are uncertain (gentle bars on `web-04`, `web-06`, `web-09`).
