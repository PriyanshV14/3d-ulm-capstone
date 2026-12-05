@echo off
REM 2D pipeline, Radial Symmetry. Needs data\ultrasr_hf\net_003.avi and gt_scat_inside.txt
REM Output: out_2d\density_map_radial_symmetry.png and simu2_tracking_state_radial.pkl
cd /d "%~dp0.."
python src\ulm2d\ulm2d_radial_symmetry.py
pause
