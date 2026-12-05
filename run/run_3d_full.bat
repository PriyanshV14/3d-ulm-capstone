@echo off
REM 3D pipeline, final configuration (Gaussian fit in x-z and 5-plane Gaussian in y), all 500 frames, about 20 min
REM Needs data\phantom3d\vol_px.npy and grid.json
REM Output: out_gauss_y\vessel.stl, metrics.json, overview.png. Re-running resumes from the cached stages.
cd /d "%~dp0.."
python src\ulm3d\ulm3d_pipeline.py --vol data\phantom3d --gt src\sim3d\ground_truth --out out_gauss_y --y-method gauss --also-2d-style %*
pause
