@echo off
REM 3D pipeline from scratch on the first 30 frames only (quick test / live demo)
REM Output: out_demo\vessel.stl, metrics.json, overview.png
cd /d "%~dp0.."
if exist out_demo rmdir /s /q out_demo
python src\ulm3d\ulm3d_pipeline.py --vol data\phantom3d --gt src\sim3d\ground_truth --out out_demo --frames 30 --y-method gauss --also-2d-style %*
pause
