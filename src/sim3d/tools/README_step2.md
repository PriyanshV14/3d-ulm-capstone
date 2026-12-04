# Step 2 - synthetic noisy 3D volumes from the ground-truth tracks

Stand-in for the BUFF/Field II RF simulation (step 3). Same bubble tracks (made by BUFF's net_gen vessel
generator), but the image is produced by a PSF + noise model calibrated on ULTRA-SR net_003 instead of simulating
bubble physics + beamforming. Use it to build/debug the 3D ULM pipeline; use step 3 for the final realistic data.

## Make the volumes (about 3 minutes, 2.8 GB, needs numpy + scipy only)
    python3 render_volumes.py --gt ../ground_truth/gt_tracks.csv --params ../ground_truth/params.json --out vols
Options: --frames 0 100 (subset), --dy-mm 0.2 (plane spacing), --sigma-y-mm 0.35 (elevation blur, ASSUMED),
         --noise-sigma-y-planes 0 (noise independent between planes), --seed.

## Output
vols/vol_px.npy : float16, shape (frame, z, x, y) = (500, 180, 503, 31), values 0..255, log-compressed like the 2D video
                  (40 dB range -> 8 bit). vol[f, :, :, k] looks like one frame of net_003.
vols/grid.json  : x_mm, y_mm, z_mm of every index; frame_rate_hz = 50; model parameters.
Voxel size 39.14 um in x and z (same pixel grid as the 2D data), 0.2 mm in y.
Ground truth (positions, velocities, bubble ids, vessel STL) is in the step-1 zip, same coordinates, SI units.

## Calibration (calib/)
Measured on net_003.avi + gt_scat_inside.txt:
  log compression      57.3 px per neper (= 40 dB over 8 bit)
  bubble blob (sigma)  95 um in x, 143 um in z  (FWHM 224 / 337 um)
  bubble brightness    median amplitude 4.6x noise rms, log-normal spread 0.63
  background noise     Rayleigh-like, correlation 1.97 px in x, 2.88 px in z, independent frame to frame
Validation (calib/validate_2d.png): rendering the REAL 2D ground truth with this model and running the
SVD + radial-symmetry localisation from src/ulm2d/ulm2d_radial_symmetry.py on real vs synthetic frames (first 60):
  precision 0.77 / 0.80, recall 0.47 / 0.50, localisation error 44 / 40 um, pixel mean 33.7 / 34.0, p99 151 / 147.

## What is assumed (not measured)
* elevation blur sigma_y = 0.35 mm (from L11-4V geometry) - the real value comes out of the BUFF stack in step 3.
* noise is independent between y planes (like a stack of separate 2D scans). Real 3D probes would correlate it.
* per-bubble persistent amplitude (size) vs per-frame fluctuation split 0.45 / 0.44.
* the real noise has a finer streaky texture than the Gaussian-smoothed noise used here (statistics match, texture is smoother).
