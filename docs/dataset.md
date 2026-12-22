# Dataset: Mystic Multisource Monoglyphs (MMM)

## Summary
- **Images:** `16,015` square `.png` crops (`width == height` for all files)
- **Classes:** `516` unique Gardiner sign codes (`<STYLE>1_<id>_<GARDINER>.png`)
- **Color modes:** `9` style folders in 8-bit grayscale (`L`); `UNC` in `RGB`
- **Resolutions:** `5×5` px to `273×273` px (per-folder medians: `38×38` to `97×97`)

## Writing Styles

| Category | Style | Images | Classes | Mode | Median Size |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Printed | `UNC` | 2,755 | 515 | `RGB` | 78×78 |
| | `DEN` | 1,129 | 218 | `L` | 48×48 |
| | `MED` | 1,387 | 142 | `L` | 92×92 |
| Handwritten | `ABD` | 2,934 | 242 | `L` | 38×38 |
| | `SPL` | 1,010 | 115 | `L` | 50×50 |
| | `STH` | 627 | 118 | `L` | 41×41 |
| | `BIO` | 929 | 157 | `L` | 61×61 |
| Physical (Stone) | `GLH` | 4,030 | 171 | `L` | 50×50 |
| | `STN` | 854 | 150 | `L` | 71×71 |
| | `BAH` | 360 | 103 | `L` | 97×97 |

## Frequency Buckets (Track 1)

Sample counts range from `1,027` (`X1`) and `1,022` (`N35`) down to `1` (`Y9`). For 5-fold stratified evaluation in Track 1, classes with fewer than `5` images (`60` classes, `135` images, `0.84%`) are excluded so every class appears in every fold, retaining **`15,880` images across `456` classes (`99.16%`)**:

| Bucket | Images per Class | Classes | Track 1 Role |
| :--- | :---: | :---: | :--- |
| Head | `50+` | 53 | Undersampling target |
| Medium | `20–49` | 65 | Unmodified stability reference |
| Tail | `5–19` | 338 | Oversampling / augmentation target |
| Excluded | `1–4` | 60 | Excluded in Track 1; kept in Track 2 LOSO when present in training styles |
