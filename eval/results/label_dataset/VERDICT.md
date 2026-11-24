# Care-label symbol datasets: verdict

Reproduce: `python eval/audit_label_dataset.py --galleries` → `dataset1/`, `dataset2/` (audit + class crop
sheets) and `overlap.json`.

| | dataset1 — "Laundry labels" | dataset2 — "laundry-coach" |
|---|---|---|
| Source | Roboflow `carescan/laundry-labels-obuwg` v1 | Roboflow `laundrycoach/laundry-coach` v1 |
| License | Public domain | CC BY 4.0 (attribution required) |
| Images / distinct photos | 3,251 / **145** (≈ 22 noisy copies per photo) | 396 / **195** (3 augmented copies per train photo) |
| Classes | 46 (temperature and wash cycle are separate classes) | 99 (ISO-style `ER_n`, Korean `KR_n`, descriptive names) |
| Splits | train / valid only; 111 photos in both | train / valid / test; 13 of 48 test images unannotated |
| Label consistency (crop sheets) | consistent; a few boxes cover a whole label | consistent; finer (e.g. 40 °C gentle vs very gentle) |
| Known defect | — | 50 % horizontal flip in augmentation: mirrored P / F / digits in train |

**The two exports share most photos**: 113 of dataset2's 195 photos are near-duplicates of dataset1
photos. Together they hold **≈ 227 distinct photos**. The first version of `ressources/` merged the
two exports under dataset1's 46 names, which is why class ids 46–98 had no name and many names showed
the wrong symbol.

## Verdict

- Usable **once merged correctly** (one taxonomy, one copy of each photo, split by photo).
  Done by `eval/prepare_label_dataset.py` with `data/label_symbol_map.json`
  (dataset2 preferred on shared photos: finer and ISO-aligned labels).
- **Small**: ≈ 227 photos is enough to train a first detector for the frequent symbols
  (wash temperatures, do-not-bleach/tumble/iron/dry-clean, irons), not for rare ones
  (steam, chlorine bleach, F/W circles, drip/shade drying: 1–7 photos each).
- **Offline augmentation is pointless**: both exports are already copies of the same photos.
  Augmentation is applied online during training, without flips (mirrored letters/digits).
- **No trustworthy test set**: the 48-image test set is partly unannotated and its photos also
  appear in dataset1. Our test split is built by photo; a final test on **other real photos** is
  still needed.

## Next data steps (by value)

1. Our own test set: 50–100 real label photos (phones, varied garments), annotated once, never tuned on.
2. More photos for the rare codes (≥ 15 per code), or synthetic labels from clean symbol drawings
   pasted on fabric textures.
3. The CL2018 / Carelabel128 datasets of Kralicek et al. (ICDAR 2019, cmp.felk.cvut.cz/carelabel)
   as an independent benchmark (their symbol recall/precision ≈ 0.42 / 0.44).
