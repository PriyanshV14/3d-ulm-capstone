# Data

The datasets are public and are **not** stored in this repository. Download them and point the scripts to
their folders.

| Dataset | Used for | Files used | Source |
|---|---|---|---|
| ULTRA-SR Challenge, high-frequency (HF) simulation | 2D evaluation with ground truth | `net_003.avi`, `gt_scat_inside.txt` | ULTRA-SR synthetic data on Zenodo (Lerendegui *et al.*, IEEE TMI 2024) |
| PALA in-vivo rat brain (bolus) | 2D in-vivo demonstration (no ground truth) | IQ / B-mode sequences | Zenodo, doi:10.5281/zenodo.4343435 (Heiles *et al.*, Nat. Biomed. Eng. 2022) |
| 3D phantom (made in this project) | 3D evaluation with ground truth | `vol_px.npy`, `grid.json` (ground truth is already in `src/sim3d/ground_truth/`) | Re-create with `src/sim3d/` (about a day on a 10-core laptop) |

Suggested layout on your machine:

```
data/
├── ultrasr_hf/        net_003.avi, gt_scat_inside.txt
├── pala_rat/          in-vivo files
└── phantom3d/         vol_px.npy, grid.json
```

Everything inside `data/` except this file is ignored by git.
