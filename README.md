# 3D Ultrasound Localization Microscopy for Tissue Angioarchitecture

**Phantom validation toward in-vivo studies**

Capstone project (CPG No. RCPG 1), Thapar Institute of Engineering and Technology, Patiala, 2026.

**Student:** Priyansh Verma (102315053)  
**Mentors:** Dr. Kuntal Chowdhury (CSED), Dr. Debabrata Ghosh (ECED)

---

## Overview

Ultrasound Localization Microscopy (ULM) maps blood vessels far below the diffraction limit of ultrasound by
localizing and tracking individual microbubbles (MB). Most ULM is 2D, so vessels at different depths in the
elevation direction can appear merged.

This repository contains:

1. **A 2D ULM pipeline**: SVD clutter filter, detection, sub-pixel localization (Radial Symmetry or Gaussian
   Fitting), Hungarian tracking, velocity estimation, density maps, and scoring against ground truth.
2. **An in-vivo demonstration** of the 2D pipeline on rat brain data.
3. **A 3D ground-truth phantom**: a Y-shaped vessel simulated as 21 elevation planes over 500 frames.
4. **A 3D ULM pipeline** that adds elevation estimation, 3D tracking and reconstruction of the vessel as an
   STL surface mesh, scored against the true vessel.

<p align="center">
  <img src="results/figures/fig_3d_mesh_compare.png" width="48%">
  <img src="results/figures/fig_3d_junction.png" width="48%">
</p>

---

## Repository structure

```
3d-ulm-capstone/
├── README.md
├── requirements.txt          Python packages
├── LICENSE
├── src/
│   ├── ulm2d/                2D pipeline (Radial Symmetry and Gaussian Fitting versions)
│   ├── invivo/               2D pipeline applied to in-vivo rat brain data
│   ├── sim3d/                3D phantom: ground truth (included), MATLAB + Field II + BUFF simulation, conversion
│   └── ulm3d/                3D pipeline: localization, tracking, vessel mesh, scoring
├── scripts/
│   └── figures/              scripts that make the figures and tables
├── results/
│   ├── README.md             all metrics (2D and 3D)
│   └── figures/              result figures
├── data/
│   └── README.md             where to download the datasets (data is not stored in this repository)
└── docs/                     project poster
```

---

## Pipeline

```
B-mode frames ─► SVD clutter filter ─► detection ─► localization ─► Hungarian tracking ─► density map / STL mesh
                 (remove 2 largest     (mean + kσ,   RS or GF in x-z;   (motion prediction,     │
                  singular values)      local maxima) y from neighbouring   gap bridging)         ▼
                                                      planes in 3D                          scoring vs ground truth
```

| Stage | 2D | 3D |
|---|---|---|
| Clutter filter | SVD, 2 largest components removed | Same, computed through the Gram matrix to fit in 16 GB RAM |
| Detection | mean + 2σ, 5×5 local maxima | smoothing, mean + 6σ, 7×7×3 local maxima |
| Localization | Radial Symmetry or 2D Gaussian fit on a 7×7 patch | Gaussian fit in x-z; 5-plane Gaussian fit in y |
| Tracking | Hungarian, 10 px gate, 1 missed frame, ≥ 3 points | Hungarian, gates 1.2 / 0.5 mm, up to 4 missed frames, ≥ 8 points |
| Output | density and velocity maps | density volume, `vessel.stl` |
| Scoring | ULTRA-SR metrics, 0.106 mm match radius | same metrics in 3D, plus Dice and surface distance |

---

## Main results

**2D, ULTRA-SR high-frequency dataset** (only the localizer differs between the two runs)

| Metric | Radial Symmetry | Gaussian Fitting |
|---|---|---|
| Localization precision / recall (%) | 86.40 / 49.89 | **87.49 / 58.77** |
| Localization error, AED (µm) | 41.68 | **33.00** |
| Tracking precision / recall (%) | 74.00 / 51.01 | **76.73 / 53.51** |
| Velocity MAE / RMSE (mm/s) | 2.56 / 2.96 | **1.86 / 2.25** |

**3D, simulated phantom** (final configuration: Gaussian fit in x-z and y)

| Metric | Value |
|---|---|
| 3D localization precision / recall | 82.5% / 55.5% |
| Track-link precision / recall | 92.3% / 83.4% |
| Velocity RMSE | 3.4 mm/s |
| Mean surface distance to true vessel | 15–19 µm |
| Dice | 0.818 |

Full tables are in [`results/README.md`](results/README.md).

---

## Getting started

### 1. Install

```bash
git clone https://github.com/<your-username>/3d-ulm-capstone.git
cd 3d-ulm-capstone
pip install -r requirements.txt
```

MATLAB (with the Parallel Computing Toolbox), Field II and BUFF are needed only to re-create the 3D phantom.

### 2. Get the data

See [`data/README.md`](data/README.md). The datasets are public and are not stored here.

### 3. Run

```bash
# 2D, Radial Symmetry
python src/ulm2d/ulm2d_radial_symmetry.py

# 2D, Gaussian Fitting
python src/ulm2d/ulm2d_gaussian_fit.py

# 2D, in-vivo rat brain: density map, then velocity and direction maps
python src/invivo/ulm_brain.py
python src/invivo/veldir.py

# 3D: convert the simulated planes to one volume array, then run the pipeline (final configuration)
python src/sim3d/tools/load_step3.py --in step3_out --calib src/sim3d/tools/calib.json --out data/phantom3d
python src/ulm3d/ulm3d_pipeline.py --vol data/phantom3d --gt src/sim3d/ground_truth --out out_gauss_y --y-method gauss --also-2d-style

# figures
python scripts/figures/make_figures.py
python scripts/figures/make_report_figures.py --run out_gauss_y
```

Set the data paths at the top of each script or pass them as arguments.

---

## Tools

Python 3 (NumPy, SciPy, pandas, Matplotlib, scikit-image, numpy-stl) · MATLAB with Parallel Computing Toolbox ·
Field II · BUFF · MeshLab (viewing meshes)

## Data sources

- **ULTRA-SR Challenge, high-frequency dataset** (2D, with ground truth): Lerendegui *et al.*, IEEE TMI 2024; data on Zenodo.
- **PALA in-vivo rat brain data**: Heiles *et al.*, Nature Biomedical Engineering 2022; data on Zenodo, doi:10.5281/zenodo.4343435.
- **BUFF** simulation framework: Lerendegui *et al.*, arXiv:2211.00754. **Field II**: Jensen, 1996.

## License

Code is released under the MIT License (see `LICENSE`). The datasets keep their own licenses.
