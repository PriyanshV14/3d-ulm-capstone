# 2D ULM pipeline

| File | What it does |
|---|---|
| `ulm2d_radial_symmetry.py` | Full 2D pipeline with **Radial Symmetry** localization |
| `ulm2d_gaussian_fit.py` | Same pipeline with **2D Gaussian Fitting** localization (`scipy.optimize.curve_fit`) |

Both scripts: read `net_003.avi` → SVD filter (2 largest singular values removed) → threshold at mean + 2σ and
5×5 local maxima → 7×7 patch localization → Hungarian tracking (10 px gate, direction penalty, 1 missed frame,
minimum 3 points) → velocity → density map → scoring against `gt_scat_inside.txt` (0.106 mm match radius).

By default both scripts read the data from `data/ultrasr_hf/` in this repository (change `DATA_FOLDER` to use
another folder). They do not depend on `src/invivo/ulm_brain.py`; its two display settings are copied in.
Each run prints a validation report and writes `density_map_radial_symmetry.png` or `density_map_gaussian_fit.png` and a `.pkl` file with the tracks to `out_2d/` (ignored by git).
