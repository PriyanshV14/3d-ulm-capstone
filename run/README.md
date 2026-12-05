# Runners (Windows)

Double-click a file, or run it from a Command Prompt. Each one changes to the repository folder first, so it
works from anywhere. Python must be on PATH with the packages from `requirements.txt`.

| File | What it runs | Output |
|---|---|---|
| `run_2d_radial_symmetry.bat` | 2D pipeline, Radial Symmetry | `out_2d/` |
| `run_2d_gaussian_fit.bat` | 2D pipeline, Gaussian Fitting | `out_2d/` |
| `run_2d_visualize.bat` | frame-127 and region-of-interest figures from the saved 2D results | `out_2d/visualizations/` |
| `run_3d_quick.bat` | 3D pipeline from scratch on the first 30 frames (quick test, live demo) | `out_demo/` |
| `run_3d_full.bat` | 3D pipeline, final configuration, all 500 frames (about 20 min; resumes from cache) | `out_gauss_y/` |
| `run_3d_figures.bat` | 3D figures from the full run | `results/figures/` |

Data needed: `data/ultrasr_hf/` for 2D and `data/phantom3d/` for 3D (see `data/README.md`).
Extra options can be added after the 3D runners, e.g. `run_3d_quick.bat --frames 50`.
