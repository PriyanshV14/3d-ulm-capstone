@echo off
REM 2D pipeline, Gaussian Fitting (slower: one fit per candidate)
REM Output: out_2d\density_map_gaussian_fit.png and simu2_tracking_gaussian.pkl
cd /d "%~dp0.."
python src\ulm2d\ulm2d_gaussian_fit.py
pause
