# Care-label symbol dataset audit

## Splits

| Split | Images | Source photos | Empty | Boxes | Polygons | Bad lines |
|---|---|---|---|---|---|---|
| train | 2529 | 126 | 0 | 17145 | 1240 | 0 |
| valid | 722 | 130 | 0 | 7075 | 61 | 0 |
| test | 0 | 0 | 0 | 0 | 0 | 0 |

## Duplicates and leakage

- exact duplicate groups: 0
- exact cross split groups: 0
- sources in several splits: {'train/valid': 111}
- valid images whose source is in train: 289
- test images whose source is in train: 0
- near duplicate groups: 633
- near duplicate cross split groups: 117
- train copies per source: {3: 7, 7: 1, 9: 1, 12: 7, 15: 13, 16: 1, 18: 10, 21: 36, 23: 1, 24: 31, 26: 1, 27: 14, 30: 3}

## Boxes

- count: 24220
- area median: 0.0076
- area p10: 0.0021
- small share lt 1pct: 0.5984
- tiny share lt 0 1pct: 0.01
- out of bounds: 0

## Classes

| id | class | train inst. | train sources | valid inst. | test inst. | flag |
|---|---|---|---|---|---|---|
| 39 | steam | 3 | 1 | 0 | 0 | few train, few eval |
| 17 | dry_clean | 21 | 1 | 91 | 0 | few train |
| 32 | line_dry_in_shade | 21 | 1 | 24 | 0 | few train |
| 36 | natural_dry | 21 | 1 | 72 | 0 | few train |
| 42 | tumble_dry_no_heat | 21 | 1 | 48 | 0 | few train |
| 7 | DN_dry | 42 | 2 | 52 | 0 | few train |
| 10 | DN_steam | 42 | 2 | 52 | 0 | few train |
| 15 | chlorine_bleach | 42 | 2 | 46 | 0 | few train |
| 20 | dry_clean_low_heat | 42 | 2 | 29 | 0 | few train |
| 21 | dry_clean_no_steam | 42 | 2 | 29 | 0 | few train |
| 23 | dry_clean_reduced_moisture | 42 | 2 | 29 | 0 | few train |
| 24 | dry_clean_short_cycle | 42 | 2 | 29 | 0 | few train |
| 45 | wring | 45 | 3 | 4 | 0 | few train, few eval |
| 27 | iron | 48 | 2 | 73 | 0 | few train |
| 38 | shade_dry | 87 | 4 | 77 | 0 | few train |
| 18 | dry_clean_any_solvent | 90 | 4 | 77 | 0 | few train |
| 44 | wet_clean | 105 | 3 | 96 | 0 |  |
| 4 | 70C | 111 | 4 | 89 | 0 |  |
| 14 | bleach | 117 | 5 | 77 | 0 |  |
| 35 | machine_wash_permanent_press | 123 | 6 | 63 | 0 |  |
| 16 | drip_dry | 129 | 6 | 80 | 0 |  |
| 22 | dry_clean_petrol_only | 132 | 4 | 119 | 0 |  |
| 33 | machine_wash_delicate | 150 | 7 | 63 | 0 |  |
| 34 | machine_wash_normal | 171 | 8 | 120 | 0 |  |
| 13 | DN_wring | 175 | 10 | 107 | 0 |  |
| 2 | 50C | 204 | 6 | 142 | 0 |  |
| 43 | tumble_dry_normal | 216 | 9 | 92 | 0 |  |
| 31 | line_dry | 231 | 9 | 85 | 0 |  |
| 5 | 95C | 234 | 6 | 120 | 0 |  |
| 25 | dry_flat | 249 | 14 | 169 | 0 |  |
| 28 | iron_high | 251 | 10 | 116 | 0 |  |
| 41 | tumble_dry_medium | 261 | 12 | 107 | 0 |  |
| 37 | non_chlorine_bleach | 264 | 12 | 121 | 0 |  |
| 3 | 60C | 309 | 9 | 102 | 0 |  |
| 26 | hand_wash | 458 | 22 | 246 | 0 |  |
| 12 | DN_wash | 537 | 18 | 193 | 0 |  |
| 40 | tumble_dry_low | 588 | 27 | 149 | 0 |  |
| 29 | iron_low | 829 | 42 | 389 | 0 |  |
| 30 | iron_medium | 833 | 38 | 224 | 0 |  |
| 19 | dry_clean_any_solvent_except_trichloroethylene | 917 | 36 | 288 | 0 |  |
| 9 | DN_iron | 1044 | 39 | 342 | 0 |  |
| 0 | 30C | 1133 | 49 | 427 | 0 |  |
| 1 | 40C | 1280 | 53 | 420 | 0 |  |
| 8 | DN_dry_clean | 1553 | 68 | 548 | 0 |  |
| 11 | DN_tumble_dry | 1592 | 66 | 496 | 0 |  |
| 6 | DN_bleach | 2298 | 100 | 753 | 0 |  |
