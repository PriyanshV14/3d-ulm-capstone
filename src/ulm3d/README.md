# 3D ULM pipeline

`ulm3d_pipeline.py` turns the simulated volumes into tracks, velocities and a vessel surface (STL) and
scores them against the ground truth.

| Stage | Method |
|---|---|
| 1 SVD clutter filter | 2 largest components removed, computed from the 500×500 Gram matrix (identical to a full SVD, fits in 16 GB RAM) |
| 2 Localization | smoothing, threshold at mean + 6σ, 7×7×3 local maxima → 2D Gaussian fit in x–z → y from a 3-plane parabola (`--y-method parab3`) or a 5-plane Gaussian (`--y-method gauss`) |
| 3 Tracking | 3D Hungarian assignment with constant-velocity prediction, gap bridging (up to 4 frames), residual and displacement filters |
| 4 Vessel | track density in 50 µm voxels → local-ridge threshold → closing / joining → marching cubes → Taubin smoothing → `vessel.stl` |
| 5 Scoring | localization precision / recall / Jaccard / AED (strict 3D rule and x–z rule), link precision / recall, J-map, velocity error, surface distance, Dice / IoU, centreline coverage |

## Run

```
# final configuration (Gaussian fit in x-z and y)
python src/ulm3d/ulm3d_pipeline.py --vol data/phantom3d --gt src/sim3d/ground_truth --out out_gauss_y --y-method gauss --also-2d-style

# Gaussian fit in x-z, parabola in y
python src/ulm3d/ulm3d_pipeline.py --vol data/phantom3d --gt src/sim3d/ground_truth --out out_gauss --also-2d-style
```

`--vol` is the folder with `vol_px.npy` and `grid.json`. Add `--frames 100` for a quick test.
Each stage is cached in `--out`; `--redo locs|tracks|vessel` repeats from that stage. `--preset 2d` uses the
detection and tracking settings of the 2D pipeline. `--help` lists all options.

Output: `vessel.stl`, `overview.png`, `metrics.json`, `locs.npz`, `tracks.npz`, `density.npy`.

## Checks

```
python src/ulm3d/check_run.py data/phantom3d out_gauss_y          # input shape, outputs, fast SVD vs full SVD
python src/ulm3d/plot_vessel_compare.py out_gauss_y/vessel.stl src/sim3d/ground_truth/gt_vessel.stl compare.png
```
