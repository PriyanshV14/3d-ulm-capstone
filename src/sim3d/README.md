# 3D phantom: ground truth and simulation

Builds a 3D ULM dataset with full ground truth, matched to the 2D ULTRA-SR HF data
(L11-4v probe, 50 Hz, 500 frames, same pixel grid and noise level).

```
sim3d/
├── ground_truth/   Y-shaped vessel and bubble tracks (included) and the script that makes them
├── matlab/         BUFF + Field II multi-plane simulation
└── tools/          conversion to vol_px.npy, noise calibration, previews, a fast synthetic stand-in
```

## 1. Ground truth (`ground_truth/`, already included)

One 210 µm trunk splitting into two 167 µm branches (~24 mm centreline), Poiseuille flow, 30 bubbles/s
injected (~22 bubbles per frame), 500 frames at 50 Hz. Coordinates in metres; frames are 0-based.

| File | Contents |
|---|---|
| `gt_tracks.csv` | one row per bubble per frame: frame, bubble id, x, y, z, vx, vy, vz, edge id, ... |
| `gt_edges.csv` | vessel segments (end points, radius, mean velocity, flow, length) |
| `gt_vessel.stl` | true vessel surface |
| `gt_vessel_mask.npz` | true vessel as a 25 µm voxel mask |
| `params.json` | all generation parameters |

Regenerate: `python make_gt_vessel.py --buff-netgen <path to BUFF>/net_gen --out out`, check with `python check_gt.py out`.

## 2. Simulation (`matlab/`, needs MATLAB + Field II + BUFF)

Each frame is imaged at 21 probe positions along y (−3 to +3 mm, 0.3 mm apart) with 3 plane-wave angles.
Bubbles are frozen within a frame and move between frames. RF noise is calibrated to the real 2D frames.

1. Copy the `.m` files and the `ground_truth/` folder (renamed `step1`) into BUFF's `examples/cross_tube` folder.
2. Check the paths in `step3_config.m`.
3. Run `step3_calibrate_noise`, then `step3_simulate_stack`, or `run_parallel.bat N` (Windows) /
   `run_parallel.sh N` (Linux) for N parallel MATLAB workers. `step3_run_parallel.m` uses the Parallel Computing Toolbox.

## 3. Conversion (`tools/`)

```
python tools/load_step3.py --in step3_out --calib tools/calib.json --out vols_buff
```

writes `vol_px.npy` (500 × 180 × 503 × 21 = frames × z × x × y, log-compressed 0–255) and `grid.json`.
`check_volumes.py` and `make_preview.py` check and preview the result.

`render_volumes.py` makes a fast synthetic stand-in (PSF + noise model calibrated on the 2D data, see
`README_step2.md`), useful for testing the pipeline without running the full simulation.
