# 01 — Dataset Analysis (MMM)

## Overview
- **Source:** Mystic Multisource Monoglyphs (`MMM (1).zip`)
- **Total images:** `16,015` square `.png` images (`width == height` for 100% of files)
- **Unique Gardiner classes:** `516` (parsed from filename suffix `STYLE1_<id>_<GARDINER>.png`)
- **Image modes:**
  - 9 style folders (`ABD`, `BAH`, `BIO`, `DEN`, `GLH`, `MED`, `SPL`, `STH`, `STN`): **Grayscale (`L`)**
  - 1 style folder (`UNC`): **Color (`RGB`)**
- **Resolutions:** Variable square sizes from `5×5` px up to `273×273` px (folder medians range from `38×38` to `97×97`).

## Writing Styles (10 Domains)

| Category | Style | Images | Unique Classes | Mode | Median Size | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Printed** | `UNC` | 2,755 | 515 | `RGB` | 78×78 | Clean digital Unicode fonts |
| | `DEN` | 1,129 | 218 | `L` | 48×48 | Printed publications |
| | `MED` | 1,387 | 142 | `L` | 92×92 | Printed publications |
| **Handwritten** | `ABD` | 2,934 | 242 | `L` | 38×38 | Handwritten manuscripts |
| | `SPL` | 1,010 | 115 | `L` | 50×50 | Handwritten manuscripts |
| | `STH` | 627 | 118 | `L` | 41×41 | Handwritten manuscripts |
| | `BIO` | 929 | 157 | `L` | 61×61 | Handwritten manuscripts |
| **Physical (Stone)** | `GLH` | 4,030 | 171 | `L` | 50×50 | Largest folder (cleaned Glyph pyramid set) |
| | `STN` | 854 | 150 | `L` | 71×71 | Stone inscriptions |
| | `BAH` | 360 | 103 | `L` | 97×97 | Smallest & hardest (heavy stone erosion) |

## Long-Tail Distribution & 3-Bucket Split

Class counts range from `1,027` images (`X1`) and `1,022` (`N35`) down to `1` image (`Y9`). For Track 1 (stratified `80/20` split), classes with `< 5` images (`60` classes, `135` images = `0.84%`) are excluded so every class has at least 4 training samples and 1 test sample, leaving **`15,880` images across `456` classes (`99.16%`)**:

| Bucket | Count Range | Classes | Role in Track 1 |
| :--- | :---: | :---: | :--- |
| **Head** | `50+` | 53 | Target for undersampling (cap e.g. `120`) |
| **Medium** | `20–49` | 65 | Kept intact as stability reference |
| **Tail** | `5–19` | 338 | Target for oversampling / safe image augmentation (target e.g. `25`) |
| *Excluded* | `1–4` | 60 | Excluded in Track 1; retained in Track 2 LOSO where present in train |
