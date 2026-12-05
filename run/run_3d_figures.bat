@echo off
REM 3D figures (mesh comparison, surface error, phantom plane) from the full run in out_gauss_y
REM Output: results\figures\
cd /d "%~dp0.."
python scripts\figures\make_report_figures.py --run out_gauss_y %*
pause
