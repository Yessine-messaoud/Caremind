# Care-label symbol dataset audit

## Splits

| Split | Images | Source photos | Empty | Boxes | Polygons | Bad lines |
|---|---|---|---|---|---|---|
| train | 294 | 97 | 0 | 2136 | 0 | 0 |
| valid | 54 | 52 | 0 | 335 | 0 | 0 |
| test | 48 | 48 | 13 | 214 | 55 | 0 |

## Duplicates and leakage

- exact duplicate groups: 1
- exact cross split groups: 1
- sources in several splits: {'train/valid': 1, 'test/valid': 1}
- valid images whose source is in train: 1
- test images whose source is in train: 0
- near duplicate groups: 92
- near duplicate cross split groups: 5
- train copies per source: {3: 96, 6: 1}

## Boxes

- count: 2685
- area median: 0.006
- area p10: 0.002
- small share lt 1pct: 0.6827
- tiny share lt 0 1pct: 0.0056
- out of bounds: 0

## Classes

| id | class | train inst. | train sources | valid inst. | test inst. | flag |
|---|---|---|---|---|---|---|
| 14 | DN_wet_clean | 0 | 0 | 1 | 0 | few train, few eval |
| 18 | ER_11 | 0 | 0 | 0 | 1 | few train, few eval |
| 50 | KR_18 | 0 | 0 | 1 | 0 | few train, few eval |
| 55 | KR_6 | 0 | 0 | 1 | 0 | few train, few eval |
| 59 | drip_dry_in_shade | 0 | 0 | 1 | 0 | few train, few eval |
| 63 | dry_clean_any_solvent_except_trichloroethylene_delicate | 0 | 0 | 1 | 0 | few train, few eval |
| 64 | dry_clean_any_solvent_except_trichloroethylene_very_delicate | 0 | 0 | 1 | 0 | few train, few eval |
| 68 | dry_clean_petrol_only_delicate | 0 | 0 | 1 | 0 | few train, few eval |
| 69 | dry_clean_petrol_only_very_delicate | 0 | 0 | 1 | 0 | few train, few eval |
| 73 | dry_flat_in_shade | 0 | 0 | 2 | 1 | few train, few eval |
| 87 | steam | 0 | 0 | 1 | 1 | few train, few eval |
| 96 | wet_clean_delicate | 0 | 0 | 1 | 0 | few train, few eval |
| 97 | wet_clean_very_delicate | 0 | 0 | 1 | 0 | few train, few eval |
| 5 | 90C | 3 | 1 | 0 | 0 | few train, few eval |
| 16 | ER_1 | 3 | 1 | 0 | 0 | few train, few eval |
| 17 | ER_10 | 3 | 1 | 0 | 0 | few train, few eval |
| 19 | ER_12 | 3 | 1 | 0 | 0 | few train, few eval |
| 22 | ER_17 | 3 | 1 | 0 | 0 | few train, few eval |
| 26 | ER_20 | 3 | 1 | 0 | 0 | few train, few eval |
| 28 | ER_22 | 3 | 1 | 0 | 0 | few train, few eval |
| 36 | ER_36 | 3 | 1 | 0 | 0 | few train, few eval |
| 40 | ER_40 | 3 | 1 | 2 | 2 | few train, few eval |
| 41 | ER_41 | 3 | 1 | 0 | 1 | few train, few eval |
| 44 | ER_45 | 3 | 1 | 0 | 0 | few train, few eval |
| 47 | ER_6 | 3 | 1 | 3 | 0 | few train, few eval |
| 49 | KR_13 | 3 | 1 | 2 | 0 | few train, few eval |
| 51 | KR_19 | 3 | 1 | 2 | 0 | few train, few eval |
| 52 | KR_26 | 3 | 1 | 0 | 0 | few train, few eval |
| 53 | KR_32 | 3 | 1 | 2 | 0 | few train, few eval |
| 54 | KR_5 | 3 | 1 | 1 | 0 | few train, few eval |
| 80 | line_dry_in_shade | 3 | 1 | 1 | 0 | few train, few eval |
| 88 | tumble_dry_delicate | 3 | 1 | 0 | 0 | few train, few eval |
| 89 | tumble_dry_high | 3 | 1 | 1 | 0 | few train, few eval |
| 94 | tumble_dry_very_delicate | 3 | 1 | 0 | 0 | few train, few eval |
| 98 | wring | 3 | 1 | 1 | 0 | few train, few eval |
| 8 | DN_dry | 6 | 2 | 1 | 0 | few train, few eval |
| 11 | DN_steam | 6 | 2 | 1 | 0 | few train, few eval |
| 27 | ER_21 | 6 | 2 | 6 | 0 | few train, few eval |
| 29 | ER_23 | 6 | 2 | 0 | 0 | few train, few eval |
| 30 | ER_24 | 6 | 2 | 2 | 0 | few train, few eval |
| 32 | ER_26 | 6 | 2 | 3 | 1 | few train, few eval |
| 34 | ER_29 | 6 | 2 | 1 | 1 | few train, few eval |
| 43 | ER_43 | 6 | 2 | 0 | 0 | few train, few eval |
| 60 | dry_clean | 6 | 2 | 1 | 0 | few train, few eval |
| 65 | dry_clean_low_heat | 6 | 2 | 1 | 0 | few train, few eval |
| 66 | dry_clean_no_steam | 6 | 2 | 1 | 0 | few train, few eval |
| 70 | dry_clean_reduced_moisture | 6 | 2 | 1 | 0 | few train, few eval |
| 71 | dry_clean_short_cycle | 6 | 2 | 1 | 0 | few train, few eval |
| 84 | natural_dry | 6 | 2 | 1 | 0 | few train, few eval |
| 92 | tumble_dry_no_heat | 6 | 2 | 1 | 0 | few train, few eval |
| 21 | ER_16 | 9 | 3 | 0 | 0 | few train, few eval |
| 24 | ER_19 | 9 | 3 | 2 | 0 | few train, few eval |
| 39 | ER_39 | 9 | 3 | 0 | 1 | few train, few eval |
| 57 | chlorine_bleach | 9 | 2 | 1 | 0 | few train, few eval |
| 75 | iron | 9 | 3 | 1 | 1 | few train, few eval |
| 86 | shade_dry | 9 | 3 | 1 | 0 | few train, few eval |
| 56 | bleach | 12 | 4 | 1 | 2 | few train, few eval |
| 58 | drip_dry | 12 | 4 | 1 | 1 | few train, few eval |
| 61 | dry_clean_any_solvent | 12 | 4 | 1 | 1 | few train, few eval |
| 95 | wet_clean | 12 | 2 | 2 | 1 | few train, few eval |
| 35 | ER_3 | 15 | 5 | 5 | 0 | few train, few eval |
| 48 | ER_7 | 15 | 5 | 6 | 1 | few train, few eval |
| 79 | line_dry | 15 | 5 | 1 | 3 | few train, few eval |
| 83 | machine_wash_permanent_press | 15 | 5 | 3 | 0 | few train, few eval |
| 91 | tumble_dry_medium | 15 | 5 | 2 | 5 | few train, few eval |
| 4 | 70C | 18 | 4 | 3 | 0 | few train, few eval |
| 20 | ER_15 | 18 | 6 | 3 | 2 | few train, few eval |
| 67 | dry_clean_petrol_only | 18 | 4 | 1 | 1 | few train, few eval |
| 76 | iron_high | 18 | 6 | 5 | 3 | few train, few eval |
| 81 | machine_wash_delicate | 18 | 6 | 3 | 0 | few train, few eval |
| 93 | tumble_dry_normal | 18 | 5 | 2 | 2 | few train, few eval |
| 25 | ER_2 | 21 | 7 | 5 | 2 | few train, few eval |
| 72 | dry_flat | 24 | 8 | 3 | 3 | few train, few eval |
| 82 | machine_wash_normal | 24 | 7 | 5 | 1 | few train, few eval |
| 85 | non_chlorine_bleach | 24 | 7 | 1 | 6 | few train, few eval |
| 2 | 50C | 27 | 6 | 0 | 0 | few train, few eval |
| 6 | 95C | 27 | 5 | 4 | 0 | few train, few eval |
| 15 | DN_wring | 27 | 9 | 2 | 0 | few train, few eval |
| 90 | tumble_dry_low | 27 | 9 | 6 | 10 | few train, few eval |
| 3 | 60C | 30 | 6 | 4 | 4 | few train, few eval |
| 31 | ER_25 | 33 | 11 | 3 | 0 | few train, few eval |
| 45 | ER_5 | 33 | 11 | 5 | 1 | few train, few eval |
| 38 | ER_38 | 45 | 15 | 12 | 2 | few train, few eval |
| 42 | ER_42 | 48 | 16 | 14 | 2 | few train, few eval |
| 74 | hand_wash | 48 | 15 | 3 | 7 | few train, few eval |
| 46 | ER_52 | 51 | 16 | 13 | 2 | few train, few eval |
| 78 | iron_medium | 54 | 17 | 9 | 14 | few train |
| 13 | DN_wash | 66 | 14 | 5 | 1 | few train, few eval |
| 37 | ER_37 | 66 | 21 | 16 | 2 | few train, few eval |
| 1 | 40C | 72 | 18 | 12 | 17 | few train |
| 33 | ER_27 | 78 | 25 | 21 | 3 | few train |
| 62 | dry_clean_any_solvent_except_trichloroethylene | 78 | 20 | 11 | 6 | few train, few eval |
| 10 | DN_iron | 81 | 16 | 5 | 9 | few train, few eval |
| 77 | iron_low | 84 | 28 | 7 | 12 | few train, few eval |
| 0 | 30C | 90 | 23 | 7 | 9 | few train, few eval |
| 23 | ER_18 | 105 | 34 | 21 | 3 |  |
| 9 | DN_dry_clean | 120 | 33 | 12 | 22 |  |
| 12 | DN_tumble_dry | 132 | 34 | 13 | 18 |  |
| 7 | DN_bleach | 180 | 47 | 23 | 26 |  |
