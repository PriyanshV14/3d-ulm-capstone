# Results

## 2D: ULTRA-SR high-frequency dataset

Same 500 frames, clutter filter, detection, tracker and scoring; only the localizer differs.
Match radius 0.106 mm (half a wavelength at 7.24 MHz).

| Metric | Radial Symmetry | Gaussian Fitting | GF − RS |
|---|---|---|---|
| **Localization** | | | |
| Precision (%) ↑ | 86.40 | **87.49** | +1.09 |
| Recall (%) ↑ | 49.89 | **58.77** | +8.88 |
| AED (µm) ↓ | 41.68 | **33.00** | −8.68 |
| **Tracking** | | | |
| Precision (%) ↑ | 74.00 | **76.73** | +2.73 |
| Recall (%) ↑ | 51.01 | **53.51** | +2.50 |
| Distance-weighted Jaccard J ↑ | 0.2257 | **0.2404** | +0.0147 |
| **Velocity error** | | | |
| MAE (mm/s) ↓ | 2.56 | **1.86** | −0.70 |
| RMSE (mm/s) ↓ | 2.96 | **2.25** | −0.71 |

![Frame 127 detections](figures/fig_2d_frame127_detections.png)

*Frame 127 after SVD filtering, and detections (green) against ground truth (red rings) for RS and GF.*

| Ground truth | Radial Symmetry | Gaussian Fitting |
|---|---|---|
| ![](figures/fig_2d_density_gt.jpg) | ![](figures/fig_2d_density_rs.jpg) | ![](figures/fig_2d_density_gf.jpg) |

## 2D: in-vivo rat brain (no ground truth)

| Density | Velocity (mm/s) | Flow direction |
|---|---|---|
| ![](figures/fig_invivo_rat_density.png) | ![](figures/fig_invivo_rat_velocity.png) | ![](figures/fig_invivo_rat_direction.png) |

## 3D: simulated Y-shaped vessel phantom

21 elevation planes (y = −3 to +3 mm, 0.3 mm apart), 500 frames at 50 Hz, L11-4v probe,
11,947 ground-truth MB positions. "2D rule" ignores elevation; "strict 3D rule" uses x, y and z.
The v4 run used radial symmetry in x–z from an earlier version of the pipeline; the current
`ulm3d_pipeline.py` reproduces the vgauss (`--y-method parab3`) and vgauss_y (`--y-method gauss`) runs.

| Metric | v4: RS x-z, 3-plane y | vgauss: GF x-z, 3-plane y | **vgauss_y: GF x-z, 5-plane GF y** |
|---|---|---|---|
| Localization, 2D rule: precision / recall (%) | 94.5 / 55.0 | 95.5 / 64.6 | 95.8 / 64.4 |
| Localization, strict 3D: precision / recall (%) | 75.3 / 43.8 | 77.9 / 52.7 | **82.5 / 55.5** |
| Jaccard, strict 3D (%) | 38.3 | 45.8 | **49.7** |
| RMSE x / y / z (µm) | 33 / 44 / 33 | 20 / 45 / 32 | **20 / 43 / 33** |
| Link precision / recall (%) | 90.4 / 80.8 | **92.6 / 83.7** | 92.3 / 83.4 |
| Velocity MAE / RMSE (mm/s) | 3.6 / 4.0 | – / 3.4 | **3.0 / 3.4** |
| Surface distance pred→true / true→pred (µm) | 17 / 22 | 18 / 21 | **15 / 19** |
| Dice / IoU | 0.801 / 0.668 | 0.796 / – | **0.818 / 0.693** |

![Phantom plane](figures/fig_3d_bmode_plane.png)

*One phantom plane: raw B-mode and after SVD filtering.*

| Reconstructed vs true vessel | Surface error |
|---|---|
| ![](figures/fig_3d_mesh_compare.png) | ![](figures/fig_3d_surface_error.png) |

![Junction](figures/fig_3d_junction.png)

*Reconstructed surface (grey) over the true vessel wall (red wireframe) at the bifurcation.*
