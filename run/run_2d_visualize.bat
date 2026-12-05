@echo off
REM Frame-127 views and region of interest from the saved 2D results (run a 2D runner first)
REM Output: out_2d\visualizations\
cd /d "%~dp0.."
python scripts\figures\visualize_frame_roi.py
pause
