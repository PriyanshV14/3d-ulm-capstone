# In-vivo rat brain

Two scripts process the PALA in-vivo rat brain bolus data (`PALA_data_InVivoRatBrainBolus/IQ/*.mat`).
There is no ground truth, so the outputs are checked visually only.

| File | Output |
|---|---|
| `ulm_brain.py` | Density map (`Output_Map_CubeRoot_<time>.png`, cube-root display) and the raw count map (`.mat`) |
| `veldir.py` | Velocity-magnitude map (`Output_VelocityMap_<time>.png`) and axial-direction map (`Output_AxialDirection_<time>.png`), plus both velocity arrays (`.mat`) |

Both scripts use the same processing chain:
SVD clutter filter (first 10 components removed) → 50–250 Hz bandpass → morphological peak detection
(max 100 bubbles per frame) → radial-symmetry localization on a 3×3 mask → Hungarian frame-to-frame tracking
(2-pixel jump, tracks ≥ 10 frames) → smoothing and interpolation of each track → rendering on a 10× finer grid.

`veldir.py` also computes the speed and the axial component of velocity along each track, averages them per
pixel, keeps only pixels crossed by at least 8 tracks, and converts to mm/s using the transmit wavelength and
frame rate read from the data. Pixel brightness in both velocity maps comes from the density map.

Set the data folder in `DATA_INPUT` at the top of each script. Both run in 10 parallel worker processes.
