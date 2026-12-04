# Figure scripts

| File | Makes | Needs |
|---|---|---|
| `make_figures.py` | Runs both 2D localizers and makes the frame-127 detection figure, error histograms, recall-vs-depth plot, density maps, the LaTeX metrics table, `metrics.csv` and `timing.txt` | `net_003.avi`, `gt_scat_inside.txt` |
| `make_density_maps.py` | Ground-truth, RS and GF density maps drawn with one renderer on a common grid (`--only gt` for the ground truth alone, `--axes` for mm axes, `--colorbar` for the colour bar) | `gt_scat_inside.txt`; for RS / GF the `cache_rs.pkl` / `cache_gf.pkl` written by `make_figures.py` |
| `visualize_frame_roi.py` | Raw vs SVD-filtered frame, full-frame detections vs ground truth, and a 4×4 mm region chosen so its precision and recall are close to the whole-frame values | `.pkl` file written by `ulm2d_radial_symmetry.py` or `ulm2d_gaussian_fit.py` (set `METHOD`) |
| `make_report_figures.py` | All 3D figures: phantom plane, mesh comparison, surface error, junction close-up | 3D pipeline outputs |

The 2D scripts read from `data/ultrasr_hf/` by default (`--data-folder` to change) and write to
`data/ultrasr_hf/figures_2d/`. Run `make_figures.py` before `make_density_maps.py`.
