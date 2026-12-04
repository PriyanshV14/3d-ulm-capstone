#!/usr/bin/env python3
"""
make_figures.py  -  one-shot figure + table generator for the 2D results.

Runs BOTH 2D pipelines (Radial Symmetry from ulm2d_radial_symmetry.py, Gaussian Fitting
from ulm2d_gaussian_fit.py) on the same data, with the same SVD filter, candidate
detection, tracking and evaluation code, then produces:

    fig_overlay      one frame, ground truth vs detections, both methods
    fig_errors       localization-error and velocity-error histograms
    fig_recall_depth localization recall as a function of depth
    fig_density      ground-truth / Radial Symmetry / Gaussian Fitting density maps
    table_metrics.tex  results table (LaTeX, ready to paste)
    metrics.csv, timing.txt

Usage (from a terminal, in the folder that holds this file):
    python make_figures.py
    python make_figures.py --data-folder path/to/ultrasr_hf
    python make_figures.py --frame 127 --crop -2 2 18 22      # overlay settings

Results of each pipeline are cached, so re-running to tweak a figure takes
seconds. Use --recompute to force the pipelines to run again.

Nothing here imports ulm_brain: the few constants it supplied are written out
below (MIN_TRAJECTORY=3, MAX_JUMP=10, MAX_DROPPED_FRAMES=1).
"""
import os
import sys
import time
import pickle
import argparse
import warnings
import concurrent.futures

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.ndimage import maximum_filter, gaussian_filter
from scipy.signal import convolve2d
from scipy.optimize import curve_fit, linear_sum_assignment

try:
    import cv2
    USE_CV2 = True
except ImportError:
    import imageio
    USE_CV2 = False

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# CONSTANTS (identical to the values in the two 2D pipeline scripts)
# =============================================================================
FRAME_RATE = 50.0
Z_BOUNDS = (10.0, 30.0)
X_BOUNDS = (-10.0, 10.0)
PATCH_R = 3
SEARCH_RADIUS_MM = 0.106
MAX_JUMP_PIXELS = 10.0
MIN_TRK_LEN = 3
MAX_DROPPED = 1
LARGE_COST = 1e9

# Results of the two 2D pipeline scripts, used only as a sanity check on screen.
EXPECTED = {
    "rs": dict(loc_precision=86.40, loc_recall=49.89, loc_aed_um=41.68, trk_precision=74.00,
               trk_recall=51.01, J=0.2257, vel_mae=2.56, vel_rmse=2.96),
    "gf": dict(loc_precision=87.49, loc_recall=58.77, loc_aed_um=33.00, trk_precision=76.73,
               trk_recall=53.51, J=0.2404, vel_mae=1.86, vel_rmse=2.25),
}

NAMES = {"rs": "Radial Symmetry", "gf": "Gaussian Fitting"}
COLORS = {"rs": "#0072B2", "gf": "#D55E00"}   # colour-blind safe pair


# =============================================================================
# LOCALIZATION WORKERS (top level so multiprocessing can pickle them)
# =============================================================================
def _candidates(filt_img):
    """Global mean + 2 sigma threshold, then 5x5 maxima. Same in both 2D scripts."""
    mean_val = np.mean(filt_img)
    std_val = np.std(filt_img)
    thresh_val = mean_val + (2.0 * std_val)
    thresh_img = np.copy(filt_img)
    thresh_img[thresh_img < thresh_val] = 0
    local_max = (thresh_img == maximum_filter(thresh_img, size=5))
    peaks = (thresh_img > 0) & local_max
    return np.argwhere(peaks)


def gaussian_2d_centered(coords, amplitude, z_center, x_center, sigma_z, sigma_x, offset):
    z, x = coords
    g = offset + amplitude * np.exp(-(((z - z_center) ** 2) / (2 * sigma_z ** 2)
                                      + ((x - x_center) ** 2) / (2 * sigma_x ** 2)))
    return g.ravel()


def radial_symmetry_frame(f, filt_img, H, W, patch_r):
    """Verbatim logic of process_single_frame in ulm2d_radial_symmetry.py."""
    local_fits = []
    candidates = _candidates(filt_img)
    for z, x in candidates:
        if z - patch_r < 0 or z + patch_r + 1 > H or x - patch_r < 0 or x + patch_r + 1 > W:
            continue
        patch = filt_img[z - patch_r: z + patch_r + 1, x - patch_r: x + patch_r + 1]

        dIdu = patch[:-1, 1:] - patch[1:, :-1]
        dIdv = patch[:-1, :-1] - patch[1:, 1:]
        kernel = np.ones((3, 3), dtype=float) / 9.0
        fdu = convolve2d(dIdu, kernel, mode="same", boundary="fill", fillvalue=0)
        fdv = convolve2d(dIdv, kernel, mode="same", boundary="fill", fillvalue=0)
        gx = (fdu - fdv).ravel()
        gz = (-(fdu + fdv)).ravel()

        z_grid, x_grid = np.mgrid[-patch_r:patch_r + 1, -patch_r:patch_r + 1]
        x_k = (x_grid[:-1, :-1] + 0.5).ravel()
        z_k = (z_grid[:-1, :-1] + 0.5).ravel()

        m2 = gx ** 2 + gz ** 2
        mask = m2 > 1e-6
        if not np.any(mask):
            continue
        gx, gz, x_k, z_k, m2 = gx[mask], gz[mask], x_k[mask], z_k[mask], m2[mask]

        sum_m2 = np.sum(m2)
        x_cg = np.sum(m2 * x_k) / sum_m2
        z_cg = np.sum(m2 * z_k) / sum_m2
        dist = np.sqrt((x_k - x_cg) ** 2 + (z_k - z_cg) ** 2)
        omega = 1.0 / np.maximum(dist, 1e-12)

        u = -gz
        v = gx
        Suu = np.sum(omega * u ** 2)
        Svv = np.sum(omega * v ** 2)
        Suv = np.sum(omega * u * v)
        c_k = u * x_k + v * z_k
        bx = np.sum(omega * u * c_k)
        bz = np.sum(omega * v * c_k)
        A = np.array([[Suu, Suv], [Suv, Svv]])
        b_vec = np.array([bx, bz])
        try:
            center = np.linalg.solve(A, b_vec)
            x_c_offset, z_c_offset = center[0], center[1]
            if abs(x_c_offset) > 2.0 or abs(z_c_offset) > 2.0:
                continue
            local_fits.append({'intensity': filt_img[z, x], 'z_final': z + z_c_offset,
                               'x_final': x + x_c_offset, 'f': f})
        except np.linalg.LinAlgError:
            continue
    return local_fits


def gaussian_fit_frame(f, filt_img, H, W, patch_r):
    """Verbatim logic of process_single_frame in ulm2d_gaussian_fit.py."""
    local_fits = []
    patch_coords = np.mgrid[-patch_r:patch_r + 1, -patch_r:patch_r + 1]
    candidates = _candidates(filt_img)
    for z, x in candidates:
        if z - patch_r < 0 or z + patch_r + 1 > H or x - patch_r < 0 or x + patch_r + 1 > W:
            continue
        patch = filt_img[z - patch_r: z + patch_r + 1, x - patch_r: x + patch_r + 1]
        p_min = patch.min()
        p_max = patch.max()
        if p_max == p_min:
            continue
        initial_guess = (p_max - p_min, 0.0, 0.0, 1.5, 1.5, p_min)
        lower_bounds = (0, -2.0, -2.0, 0.5, 0.5, -np.inf)
        upper_bounds = (np.inf, 2.0, 2.0, 4.0, 4.0, np.inf)
        try:
            popt, _ = curve_fit(gaussian_2d_centered, patch_coords, patch.ravel(),
                                p0=initial_guess, bounds=(lower_bounds, upper_bounds), maxfev=1500)
            amp, z_c, x_c, sig_z, sig_x, off = popt
            local_fits.append({'intensity': filt_img[z, x], 'z_final': z + z_c,
                               'x_final': x + x_c, 'f': f})
        except RuntimeError:
            continue
    return local_fits


def localize_frame(args):
    """Worker: runs one localizer on one frame and times it."""
    method, f, filt_img, H, W = args
    t0 = time.perf_counter()
    if method == "rs":
        fits = radial_symmetry_frame(f, filt_img, H, W, PATCH_R)
    else:
        fits = gaussian_fit_frame(f, filt_img, H, W, PATCH_R)
    return f, fits, time.perf_counter() - t0


# =============================================================================
# DATA LOADING + SVD (shared by both methods, same as the 2D scripts)
# =============================================================================
def read_video(path):
    frames = []
    if USE_CV2:
        cap = cv2.VideoCapture(path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32))
        cap.release()
    else:
        reader = imageio.get_reader(path)
        for frame in reader:
            gray = frame[..., 0] if frame.ndim == 3 else frame
            frames.append(gray.astype(np.float32))
    return np.stack(frames, axis=-1)


def read_gt(path):
    with open(path, 'r') as f_obj:
        first_line = f_obj.readline().strip().split(',')
    gt_cols = (['frame', 'bubble_id', 'x_m', 'y_m', 'z_m', 'radius_m']
               if len(first_line) > 5 else ['frame', 'bubble_id', 'x_m', 'y_m', 'z_m'])
    df_gt = pd.read_csv(path, sep=',', header=None, names=gt_cols[:len(first_line)])
    df_gt['x_mm'] = df_gt['x_m'] * 1000.0
    df_gt['z_mm'] = df_gt['z_m'] * 1000.0
    df_gt['frame'] = df_gt['frame'].astype(int) - 1
    df_gt['bubble_id'] = df_gt['bubble_id'].astype(int)
    return df_gt.reset_index(drop=True)


def svd_filter(video_matrix):
    H, W, T = video_matrix.shape
    casorati = video_matrix.astype(np.float32).reshape(H * W, T)
    U, S, Vh = np.linalg.svd(casorati, full_matrices=False)
    S_filtered = np.copy(S)
    S_filtered[0:2] = 0
    filtered = (U @ np.diag(S_filtered) @ Vh).reshape(H, W, T)
    filtered[filtered < 0] = 0
    return filtered


# =============================================================================
# ONE FULL PIPELINE RUN: localize -> evaluate -> track -> evaluate
# =============================================================================
def run_method(method, video_filtered, df_gt, workers):
    H, W, T = video_filtered.shape
    PIXEL_WIDTH_MM = (X_BOUNDS[1] - X_BOUNDS[0]) / (W - 1)
    PIXEL_HEIGHT_MM = (Z_BOUNDS[1] - Z_BOUNDS[0]) / (H - 1)

    # ---- localization (parallel over frames) ------------------------------------
    print(f"\n[{NAMES[method]}] localizing {T} frames ...")
    tasks = [(method, f, video_filtered[:, :, f], H, W) for f in range(T)]
    all_fits, cpu_seconds = [], 0.0
    t_wall = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (f, fits, dt) in enumerate(ex.map(localize_frame, tasks, chunksize=2), 1):
            all_fits.extend(fits)
            cpu_seconds += dt
            sys.stdout.write(f"\r   frame {i}/{T}")
            sys.stdout.flush()
    wall_seconds = time.perf_counter() - t_wall
    print()

    # ---- duplicate purge (same as the 2D scripts) --------------------------------
    rows = [[ft['intensity'], ft['z_final'], ft['x_final'], ft['f']] for ft in all_fits]
    if not rows:
        raise RuntimeError(f"{NAMES[method]}: no microbubbles localized")
    df_preds = pd.DataFrame(rows, columns=['int', 'z', 'x', 'f'])
    df_preds['z_round'] = df_preds['z'].round(1)
    df_preds['x_round'] = df_preds['x'].round(1)
    df_preds = df_preds.drop_duplicates(subset=['f', 'z_round', 'x_round'])
    localized_pts = df_preds[['int', 'z', 'x', 'f']].values
    print(f"   {len(localized_pts):,} localizations after duplicate removal")

    pred_frames = localized_pts[:, 3].astype(int)
    pred_z_mm = (localized_pts[:, 1] * PIXEL_HEIGHT_MM) + Z_BOUNDS[0]
    pred_x_mm = (localized_pts[:, 2] * PIXEL_WIDTH_MM) + X_BOUNDS[0]

    # ---- localization metrics ----------------------------------------------------
    loc_tp, loc_fp, loc_fn = 0, 0, 0
    loc_errors_mm = []
    pred_to_gt_map = {}
    pred_tp = np.zeros(len(localized_pts), dtype=bool)   # extra: for the overlay figure
    gt_hit = np.zeros(len(df_gt), dtype=bool)            # extra: for recall-vs-depth

    for f_idx in range(T):
        gt_f = df_gt[df_gt['frame'] == f_idx]
        gt_coords = gt_f[['x_mm', 'z_mm']].values
        gt_bids = gt_f['bubble_id'].values

        pred_mask = pred_frames == f_idx
        if not np.any(pred_mask):
            loc_fn += len(gt_coords)
            continue
        pred_indices = np.where(pred_mask)[0]
        pred_coords = np.column_stack((pred_x_mm[pred_mask], pred_z_mm[pred_mask]))
        if len(gt_coords) == 0:
            loc_fp += len(pred_coords)
            continue

        cost_matrix = cdist(pred_coords, gt_coords)
        cost_matrix[cost_matrix > SEARCH_RADIUS_MM] = 1e9
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        valid_matches = cost_matrix[row_ind, col_ind] <= SEARCH_RADIUS_MM
        valid_preds = pred_indices[row_ind[valid_matches]]
        valid_gts = col_ind[valid_matches]
        valid_dists = cost_matrix[row_ind[valid_matches], col_ind[valid_matches]]

        for i in range(len(valid_preds)):
            loc_errors_mm.append(valid_dists[i])
            pred_to_gt_map[(f_idx, valid_preds[i])] = gt_bids[valid_gts[i]]
        pred_tp[valid_preds] = True
        gt_hit[gt_f.index.values[valid_gts]] = True

        frame_tp = len(valid_preds)
        loc_tp += frame_tp
        loc_fp += len(pred_coords) - frame_tp
        loc_fn += len(gt_coords) - frame_tp

    loc_precision = loc_tp / (loc_tp + loc_fp) if (loc_tp + loc_fp) > 0 else 0
    loc_recall = loc_tp / (loc_tp + loc_fn) if (loc_tp + loc_fn) > 0 else 0
    loc_aed_um = np.mean(loc_errors_mm) * 1000.0 if loc_errors_mm else 0.0

    # ---- tracking (verbatim kinematic engine) ------------------------------------
    print("   tracking ...")
    pt_coords, pt_indices = [], []
    for f_idx in range(T):
        mask = pred_frames == f_idx
        if np.any(mask):
            pt_coords.append(np.column_stack((localized_pts[mask, 1], localized_pts[mask, 2])))
            pt_indices.append(np.where(mask)[0])
        else:
            pt_coords.append(np.empty((0, 2)))
            pt_indices.append(np.array([], dtype=int))

    active_tracks, finished_tracks = [], []
    for f_idx in range(len(pt_coords)):
        pts = pt_coords[f_idx]
        if len(active_tracks) == 0:
            for i in range(len(pts)):
                active_tracks.append({'hist': [(f_idx, i)], 'pred_loc': pts[i],
                                      'velocity': np.array([0.0, 0.0]), 'missed': 0})
            continue

        num_tracks, num_pts = len(active_tracks), len(pts)
        if num_pts > 0:
            cost_matrix = np.full((num_tracks, num_pts), LARGE_COST)
            for r, trk in enumerate(active_tracks):
                for c, pt in enumerate(pts):
                    dist = np.linalg.norm(trk['pred_loc'] - pt)
                    if dist <= MAX_JUMP_PIXELS:
                        angle_penalty = 0.0
                        if np.any(trk['velocity']):
                            dir_current = trk['velocity'] / (np.linalg.norm(trk['velocity']) + 1e-9)
                            prev_idx = trk['hist'][-1]
                            prev_loc = pt_coords[prev_idx[0]][prev_idx[1]]
                            dir_proposed = pt - prev_loc
                            dir_proposed = dir_proposed / (np.linalg.norm(dir_proposed) + 1e-9)
                            angle_penalty = (1.0 - np.dot(dir_current, dir_proposed)) * MAX_JUMP_PIXELS
                        cost_matrix[r, c] = dist + angle_penalty
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        else:
            row_ind, col_ind = [], []

        next_active, assigned_pts, assigned_tracks = [], set(), set()
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < (LARGE_COST / 2):
                trk = active_tracks[r]
                curr_loc = pts[c]
                prev_idx_data = trk['hist'][-1]
                prev_loc = pt_coords[prev_idx_data[0]][prev_idx_data[1]]
                dt_frames = f_idx - prev_idx_data[0]
                velocity = (curr_loc - prev_loc) / dt_frames
                trk['hist'].append((f_idx, c))
                trk['pred_loc'] = curr_loc + velocity
                trk['velocity'] = velocity
                trk['missed'] = 0
                next_active.append(trk)
                assigned_pts.add(c)
                assigned_tracks.add(r)

        for r in set(range(num_tracks)) - assigned_tracks:
            trk = active_tracks[r]
            if trk['missed'] < MAX_DROPPED:
                trk['missed'] += 1
                trk['pred_loc'] += trk['velocity']
                next_active.append(trk)
            else:
                finished_tracks.append(trk['hist'])

        if num_pts > 0:
            for c in set(range(num_pts)) - assigned_pts:
                next_active.append({'hist': [(f_idx, c)], 'pred_loc': pts[c],
                                    'velocity': np.array([0.0, 0.0]), 'missed': 0})
        active_tracks = next_active

    finished_tracks.extend([t['hist'] for t in active_tracks])
    raw_tracks = [t for t in finished_tracks if len(t) >= MIN_TRK_LEN]

    # ---- tracking + velocity metrics (verbatim) ----------------------------------
    track_tp_count, track_fp_count, track_fn_count = 0, 0, 0
    tp_d, fp_d, fn_d = 0.0, 0.0, 0.0
    vel_errors_mm_s = []

    localized_gt_nodes = {(gt_bid, f_idx) for (f_idx, _), gt_bid in pred_to_gt_map.items()}

    gt_pairs_dict = {}
    for bid, group in df_gt.sort_values(by=['bubble_id', 'frame']).groupby('bubble_id'):
        f_vals, x_vals, z_vals = group['frame'].values, group['x_mm'].values, group['z_mm'].values
        for k in range(len(f_vals) - 1):
            if f_vals[k + 1] == f_vals[k] + 1:
                dx, dz = x_vals[k + 1] - x_vals[k], z_vals[k + 1] - z_vals[k]
                gt_pairs_dict[(bid, f_vals[k], f_vals[k + 1])] = {
                    'dist': np.sqrt(dx ** 2 + dz ** 2), 'dx': dx, 'dz': dz}

    matched_gt_pairs = set()
    for trk in raw_tracks:
        for step in range(len(trk) - 1):
            f1, p1_local = trk[step]
            f2, p2_local = trk[step + 1]
            if f2 == f1 + 1:
                g_p1, g_p2 = pt_indices[f1][p1_local], pt_indices[f2][p2_local]
                dx_est = pred_x_mm[g_p2] - pred_x_mm[g_p1]
                dz_est = pred_z_mm[g_p2] - pred_z_mm[g_p1]
                pred_dist = np.sqrt(dx_est ** 2 + dz_est ** 2)
                bid1 = pred_to_gt_map.get((f1, g_p1), None)
                bid2 = pred_to_gt_map.get((f2, g_p2), None)
                if bid1 is not None and bid2 is not None:
                    if bid1 == bid2:
                        track_tp_count += 1
                        tp_d += pred_dist
                        matched_gt_pairs.add((bid1, f1, f2))
                        dt = 1.0 / FRAME_RATE
                        gt_data = gt_pairs_dict[(bid1, f1, f2)]
                        vel_err = np.sqrt((dx_est / dt - gt_data['dx'] / dt) ** 2
                                          + (dz_est / dt - gt_data['dz'] / dt) ** 2)
                        vel_errors_mm_s.append(vel_err)
                    else:
                        track_fp_count += 1
                        fp_d += pred_dist

    for gt_key, gt_data in gt_pairs_dict.items():
        bid, f_start, f_end = gt_key
        if gt_key not in matched_gt_pairs:
            if (bid, f_start) in localized_gt_nodes and (bid, f_end) in localized_gt_nodes:
                track_fn_count += 1
                fn_d += gt_data['dist']

    denom = tp_d + fp_d + fn_d
    J = tp_d / denom if denom > 0 else 0.0
    track_precision = (track_tp_count / (track_tp_count + track_fp_count)
                       if (track_tp_count + track_fp_count) > 0 else 0)
    track_recall = (track_tp_count / (track_tp_count + track_fn_count)
                    if (track_tp_count + track_fn_count) > 0 else 0)
    vel_arr = np.array(vel_errors_mm_s)
    vel_mae = float(np.mean(vel_arr)) if len(vel_arr) else 0.0
    vel_rmse = float(np.sqrt(np.mean(vel_arr ** 2))) if len(vel_arr) else 0.0

    track_paths = [np.array([localized_pts[pt_indices[f][p], 1:3] for f, p in trk])
                   for trk in raw_tracks]

    return dict(
        method=method,
        pred_f=pred_frames, pred_x_mm=pred_x_mm, pred_z_mm=pred_z_mm, pred_tp=pred_tp,
        gt_hit=gt_hit,
        loc_errors_um=np.array(loc_errors_mm) * 1000.0,
        vel_errors=vel_arr,
        track_paths=track_paths,
        metrics=dict(loc_precision=loc_precision * 100, loc_recall=loc_recall * 100,
                     loc_aed_um=loc_aed_um, trk_precision=track_precision * 100,
                     trk_recall=track_recall * 100, J=J, J_map=2 * J - 1,
                     vel_mae=vel_mae, vel_rmse=vel_rmse,
                     loc_tp=loc_tp, loc_fp=loc_fp, loc_fn=loc_fn,
                     trk_tp=track_tp_count, trk_fp=track_fp_count, trk_fn=track_fn_count),
        timing=dict(cpu_seconds=cpu_seconds, wall_seconds=wall_seconds,
                    ms_per_frame=1000.0 * cpu_seconds / T, n_frames=T,
                    n_localizations=int(len(localized_pts))),
    )


# =============================================================================
# FIGURES
# =============================================================================
def setup_matplotlib():
    import matplotlib as mpl
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
    })


def save_fig(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches='tight', pad_inches=0.02)
    print(f"   saved {name}.png / .pdf")


def load_background(video_path, f_idx, out_dir, mode):
    """Background image for the frame figures, scaled to 0-255.
    'filtered' (default): the SVD-filtered frame, i.e. what the localizers actually see.
    'raw': the plain B-mode frame from the video (tissue speckle dominates, bubbles are hard to see)."""
    if mode == "raw":
        if USE_CV2:
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            cap.release()
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fr = imageio.get_reader(video_path).get_data(f_idx)
        return (fr[..., 0] if fr.ndim == 3 else fr).astype(np.float32)
    cache = os.path.join(out_dir, f"bg_filtered_frame{f_idx + 1}.npy")
    if os.path.exists(cache):
        filt = np.load(cache)
    else:
        print("   computing SVD-filtered background frame (reads the whole video once) ...")
        filt = svd_filter(read_video(video_path))[:, :, f_idx]
        np.save(cache, filt)
    top = np.percentile(filt, 99.7)
    return (255.0 * np.clip(filt / max(top, 1e-9), 0, 1) ** 0.6).astype(np.float32)


def fig_overlay(res, df_gt, raw_frame, f_idx, crop, out_dir, width_in):
    """Two panels: the same crop of the same frame, one panel per method."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    H, W = raw_frame.shape
    dx = (X_BOUNDS[1] - X_BOUNDS[0]) / (W - 1)
    dz = (Z_BOUNDS[1] - Z_BOUNDS[0]) / (H - 1)
    extent = [X_BOUNDS[0] - dx / 2, X_BOUNDS[1] + dx / 2, Z_BOUNDS[1] + dz / 2, Z_BOUNDS[0] - dz / 2]
    x0, x1, z0, z1 = crop

    gt_f = df_gt[df_gt['frame'] == f_idx]
    in_crop_gt = (gt_f.x_mm >= x0) & (gt_f.x_mm <= x1) & (gt_f.z_mm >= z0) & (gt_f.z_mm <= z1)

    fig, axes = plt.subplots(1, 2, figsize=(width_in, width_in / 2 * (z1 - z0) / (x1 - x0) + 0.35))
    for ax, key in zip(axes, ("rs", "gf")):
        res_k = res[key]
        ax.imshow(raw_frame, cmap='gray', extent=extent, vmin=0, vmax=255,
                  interpolation='bicubic', aspect='equal')
        pm = res_k['pred_f'] == f_idx
        px, pz, ptp = res_k['pred_x_mm'][pm], res_k['pred_z_mm'][pm], res_k['pred_tp'][pm]
        hit = res_k['gt_hit'][gt_f.index.values]

        missed = (~hit) & in_crop_gt.values
        ax.scatter(gt_f.x_mm.values[missed], gt_f.z_mm.values[missed], s=34, facecolors='none',
                   edgecolors='#E69F00', linewidths=0.9, zorder=3)
        ax.scatter(px[ptp], pz[ptp], marker='+', s=22, c='#00D5FF', linewidths=0.9, zorder=4)
        ax.scatter(px[~ptp], pz[~ptp], marker='x', s=18, c='#FF2BD6', linewidths=0.9, zorder=4)

        in_p = (px >= x0) & (px <= x1) & (pz >= z0) & (pz <= z1)
        n_tp, n_fp = int((ptp & in_p).sum()), int((~ptp & in_p).sum())
        n_fn = int(missed.sum())
        ax.set_xlim(x0, x1)
        ax.set_ylim(z1, z0)
        ax.set_title(f"{NAMES[key]}\nTP {n_tp}  FP {n_fp}  FN {n_fn}", pad=2)
        ax.set_xlabel("Lateral (mm)")
        ax.tick_params(pad=1.5)
    axes[0].set_ylabel("Depth (mm)")
    axes[1].set_yticklabels([])

    handles = [
        Line2D([], [], marker='+', ls='', color='#00D5FF', markersize=5, label='Matched detection (TP)'),
        Line2D([], [], marker='x', ls='', color='#FF2BD6', markersize=4.5, label='Unmatched detection (FP)'),
        Line2D([], [], marker='o', ls='', mfc='none', mec='#E69F00', markersize=5, label='Missed ground truth (FN)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.2, columnspacing=0.9, fontsize=6)
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=0.6)
    save_fig(fig, out_dir, "fig_overlay")
    plt.close(fig)


def fig_frame_crop(res, df_gt, raw_frame, f_idx, crop, out_dir, width_in):
    """Full frame with the crop box marked, then the zoomed crop for each method.
    Same markers and counts as fig_overlay."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    H, W = raw_frame.shape
    dx = (X_BOUNDS[1] - X_BOUNDS[0]) / (W - 1)
    dz = (Z_BOUNDS[1] - Z_BOUNDS[0]) / (H - 1)
    extent = [X_BOUNDS[0] - dx / 2, X_BOUNDS[1] + dx / 2, Z_BOUNDS[1] + dz / 2, Z_BOUNDS[0] - dz / 2]
    x0, x1, z0, z1 = crop

    gt_f = df_gt[df_gt['frame'] == f_idx]
    in_crop_gt = (gt_f.x_mm >= x0) & (gt_f.x_mm <= x1) & (gt_f.z_mm >= z0) & (gt_f.z_mm <= z1)

    fig, axes = plt.subplots(1, 3, figsize=(width_in, width_in / 3 + 0.55))

    # (a) whole frame with the crop box
    ax = axes[0]
    ax.imshow(raw_frame, cmap='gray', extent=extent, vmin=0, vmax=255, interpolation='bicubic', aspect='equal')
    ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec='#E69F00', lw=1.0, ls='--'))
    ax.set_title(f"(a) Full frame\nFrame {f_idx + 1}, crop marked", pad=2)
    ax.set_xlabel("Lateral (mm)")
    ax.set_ylabel("Depth (mm)")
    ax.tick_params(pad=1.5)

    # (b), (c) zoomed crop per method
    for ax, key, tag in zip(axes[1:], ("rs", "gf"), ("(b)", "(c)")):
        res_k = res[key]
        ax.imshow(raw_frame, cmap='gray', extent=extent, vmin=0, vmax=255,
                  interpolation='bicubic', aspect='equal')
        pm = res_k['pred_f'] == f_idx
        px, pz, ptp = res_k['pred_x_mm'][pm], res_k['pred_z_mm'][pm], res_k['pred_tp'][pm]
        hit = res_k['gt_hit'][gt_f.index.values]
        missed = (~hit) & in_crop_gt.values
        # same style as visualize_frame_roi.py: every ground-truth MB as a hollow red ring,
        # every detection as a filled green dot (a dot inside a ring = match)
        ax.scatter(gt_f.x_mm.values, gt_f.z_mm.values, s=30, facecolors='none',
                   edgecolors='#FF1F1F', linewidths=0.9, zorder=3)
        ax.scatter(px, pz, s=12, c='#00E000', edgecolors='k', linewidths=0.3, zorder=4)
        in_p = (px >= x0) & (px <= x1) & (pz >= z0) & (pz <= z1)
        n_tp, n_fp, n_fn = int((ptp & in_p).sum()), int((~ptp & in_p).sum()), int(missed.sum())
        ax.set_xlim(x0, x1)
        ax.set_ylim(z1, z0)
        ax.set_title(f"{tag} {NAMES[key]}\nTP {n_tp}  FP {n_fp}  FN {n_fn}", pad=2)
        ax.set_xlabel("Lateral (mm)")
        ax.tick_params(pad=1.5)
        for sp in ax.spines.values():
            sp.set_edgecolor('#E69F00')
            sp.set_linestyle('--')
            sp.set_linewidth(0.9)

    handles = [
        Line2D([], [], marker='o', ls='', mfc='#00E000', mec='k', mew=0.3, markersize=4, label='Detection'),
        Line2D([], [], marker='o', ls='', mfc='none', mec='#FF1F1F', markersize=5.5, label='Ground truth'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.2, columnspacing=1.6, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8)
    save_fig(fig, out_dir, "fig_frame_crop")
    plt.close(fig)


def fig_errors(res, out_dir, width_in):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(width_in, 1.95))

    bins = np.linspace(0, SEARCH_RADIUS_MM * 1000, 26)
    for key in ("rs", "gf"):
        e = res[key]['loc_errors_um']
        axes[0].hist(e, bins=bins, density=True, histtype='stepfilled', alpha=0.35, color=COLORS[key])
        axes[0].hist(e, bins=bins, density=True, histtype='step', color=COLORS[key], linewidth=0.9,
                     label=NAMES[key])
    axes[0].set_xlabel("Localization error ($\\mu$m)")
    axes[0].set_ylabel("Probability density")
    axes[0].set_title("(a)", pad=2, loc='left')

    hi = max(np.percentile(res[k]['vel_errors'], 99) for k in ("rs", "gf"))
    bins_v = np.linspace(0, hi, 26)
    for key in ("rs", "gf"):
        v = res[key]['vel_errors']
        axes[1].hist(v, bins=bins_v, density=True, histtype='stepfilled', alpha=0.35, color=COLORS[key])
        axes[1].hist(v, bins=bins_v, density=True, histtype='step', color=COLORS[key], linewidth=0.9,
                     label=NAMES[key])
    axes[1].set_xlabel("Velocity error (mm/s)")
    axes[1].set_title("(b)", pad=2, loc='left')

    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.4, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.0)
    save_fig(fig, out_dir, "fig_errors")
    plt.close(fig)


def fig_recall_depth(res, df_gt, out_dir, width_in, n_bins=8):
    import matplotlib.pyplot as plt
    edges = np.linspace(Z_BOUNDS[0], Z_BOUNDS[1], n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    which = np.clip(np.digitize(df_gt['z_mm'].values, edges) - 1, 0, n_bins - 1)

    fig, ax = plt.subplots(figsize=(width_in, 1.9))
    for key in ("rs", "gf"):
        rec = [100 * res[key]['gt_hit'][which == b].mean() if np.any(which == b) else np.nan
               for b in range(n_bins)]
        ax.plot(centers, rec, marker='o', ms=3, lw=1.0, color=COLORS[key], label=NAMES[key])
    ax.set_xlabel("Depth (mm)")
    ax.set_ylabel("Localization recall (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc='best')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig_recall_depth")
    plt.close(fig)


def render_density(paths, H, W, upsample, blur):
    """Same canvas / pixel mapping / 1/3 power law as Step 5 of the 2D scripts, but each track is
    interpolated just densely enough to leave no gaps (the fixed x120 of the scripts gives
    the same picture, only slower)."""
    canvas = (H * upsample + 1, W * upsample + 1)
    dens = np.zeros(canvas, dtype=np.float32)
    flat = dens.reshape(-1)
    for path in paths:
        if len(path) < MIN_TRK_LEN:
            continue
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1) * upsample
        n_sub = int(max(2, np.ceil(seg.max()) + 1))
        t = np.arange(len(path))
        dense_t = np.linspace(0, len(path) - 1, (len(path) - 1) * n_sub + 1)
        pz = np.floor(((np.interp(dense_t, t, path[:, 0]) + 1.0) * upsample) + 0.5).astype(int) - 1
        px = np.floor(((np.interp(dense_t, t, path[:, 1]) + 1.0) * upsample) + 0.5).astype(int) - 1
        ok = (pz >= 0) & (pz < canvas[0]) & (px >= 0) & (px < canvas[1])
        if not ok.any():
            continue
        idx = np.unique(pz[ok] * canvas[1] + px[ok])
        flat[idx] += 1
    out = np.power(dens, 1 / 3)
    if blur > 0:
        out = gaussian_filter(out, sigma=blur)
    m = out.max()
    return out / m if m > 0 else out


def gt_paths_pixels(df_gt, H, W):
    pw = (X_BOUNDS[1] - X_BOUNDS[0]) / (W - 1)
    ph = (Z_BOUNDS[1] - Z_BOUNDS[0]) / (H - 1)
    paths = []
    for _, g in df_gt.sort_values(['bubble_id', 'frame']).groupby('bubble_id'):
        f = g['frame'].values
        zz = (g['z_mm'].values - Z_BOUNDS[0]) / ph
        xx = (g['x_mm'].values - X_BOUNDS[0]) / pw
        cuts = np.where(np.diff(f) != 1)[0] + 1
        for fs, zs, xs in zip(np.split(f, cuts), np.split(zz, cuts), np.split(xx, cuts)):
            if len(fs) >= MIN_TRK_LEN:
                paths.append(np.column_stack((zs, xs)))
    return paths


def fig_density(res, df_gt, H, W, out_dir, upsample, blur, width_in):
    import matplotlib.pyplot as plt
    print("   rendering density maps (this is the slow figure) ...")
    maps = [("Ground truth", render_density(gt_paths_pixels(df_gt, H, W), H, W, upsample, blur)),
            (NAMES["rs"], render_density(res["rs"]["track_paths"], H, W, upsample, blur)),
            (NAMES["gf"], render_density(res["gf"]["track_paths"], H, W, upsample, blur))]
    extent = [X_BOUNDS[0], X_BOUNDS[1], Z_BOUNDS[1], Z_BOUNDS[0]]
    fig, axes = plt.subplots(1, 3, figsize=(width_in, width_in / 3 + 0.3))
    for ax, (title, img) in zip(axes, maps):
        ax.imshow(img, cmap='hot', vmin=0, vmax=1, extent=extent, interpolation='antialiased')
        ax.set_title(title, pad=2)
        ax.set_xlabel("Lateral (mm)")
        ax.tick_params(pad=1.5)
    axes[0].set_ylabel("Depth (mm)")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout(w_pad=0.5)
    save_fig(fig, out_dir, "fig_density")
    plt.close(fig)


# =============================================================================
# TABLE + SUMMARY
# =============================================================================
def write_table(res, out_dir, use_jmap):
    m_rs, m_gf = res["rs"]["metrics"], res["gf"]["metrics"]
    jkey = "J_map" if use_jmap else "J"
    jlabel = "Tracking $J_{map}$" if use_jmap else "Tracking $J$"
    rows = [  # label, key, format, higher_is_better
        ("Localization precision (\\%)", "loc_precision", "{:.2f}", True),
        ("Localization recall (\\%)", "loc_recall", "{:.2f}", True),
        ("Localization AED ($\\mu$m)", "loc_aed_um", "{:.2f}", False),
        ("Tracking precision (\\%)", "trk_precision", "{:.2f}", True),
        ("Tracking recall (\\%)", "trk_recall", "{:.2f}", True),
        (jlabel, jkey, "{:.4f}", True),
        ("Velocity MAE (mm/s)", "vel_mae", "{:.2f}", False),
        ("Velocity RMSE (mm/s)", "vel_rmse", "{:.2f}", False),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\caption{Localization, tracking and velocity results for the two localization methods on the high frequency dataset. The better value in each row is in bold.}",
        "\\label{tab:results}",
        "\\centering",
        "\\begin{tabular}{|l|c|c|}",
        "\\hline",
        "\\textbf{Metric} & \\textbf{Radial Symmetry} & \\textbf{Gaussian Fitting} \\\\",
        "\\hline",
    ]
    for label, key, fmt, hib in rows:
        a, b = m_rs[key], m_gf[key]
        a_s, b_s = fmt.format(a), fmt.format(b)
        a_better = (a > b) if hib else (a < b)
        if a_better:
            a_s = f"\\textbf{{{a_s}}}"
        elif a != b:
            b_s = f"\\textbf{{{b_s}}}"
        lines.append(f"{label} & {a_s} & {b_s} \\\\")
        lines.append("\\hline")
    lines += ["\\end{tabular}", "\\end{table}"]
    with open(os.path.join(out_dir, "table_metrics.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("   saved table_metrics.tex")


def write_summary(res, out_dir):
    rows = []
    for key in ("rs", "gf"):
        d = dict(method=NAMES[key])
        d.update(res[key]["metrics"])
        rows.append(d)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "metrics.csv"), index=False)

    with open(os.path.join(out_dir, "timing.txt"), "w", encoding="utf-8") as fh:
        fh.write("Localization cost (summed worker time per frame; independent of how many cores were used)\n")
        for key in ("rs", "gf"):
            t = res[key]["timing"]
            fh.write(f"{NAMES[key]:18s} {t['ms_per_frame']:9.1f} ms/frame   "
                     f"{t['cpu_seconds']:8.1f} s total CPU   wall {t['wall_seconds']:.1f} s   "
                     f"{t['n_localizations']:,} localizations\n")
    print("   saved metrics.csv, timing.txt")


def sanity_check(res):
    print("\n" + "=" * 78)
    print(" SANITY CHECK against the results of the 2D pipeline scripts")
    print("=" * 78)
    for key in ("rs", "gf"):
        print(f" {NAMES[key]}")
        for k, exp in EXPECTED[key].items():
            got = res[key]["metrics"][k]
            flag = "ok" if abs(got - exp) <= (0.011 if exp > 5 else 0.0006 if k == "J" else 0.011) else "DIFFERS"
            print(f"   {k:15s} got {got:9.4f}   expected {exp:9.4f}   {flag}")
    print("=" * 78)


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-folder", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "ultrasr_hf"))
    ap.add_argument("--video-name", default="net_003.avi")
    ap.add_argument("--gt-name", default="gt_scat_inside.txt")
    ap.add_argument("--out", default=None, help="output folder (default: <data-folder>/figures_2d)")
    ap.add_argument("--frame", type=int, default=127,
                    help="1-based frame for the overlay figure (127 matches Fig. 7D of the challenge paper)")
    ap.add_argument("--crop", type=float, nargs=4, default=[-2.5, 1.5, 19.5, 23.5],
                    metavar=("X0", "X1", "Z0", "Z1"), help="overlay crop in mm")
    ap.add_argument("--upsample", type=int, default=10)
    ap.add_argument("--blur", type=float, default=0.0, help="gaussian blur sigma for density maps")
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    ap.add_argument("--col-width", type=float, default=3.5, help="single-column figure width, inches")
    ap.add_argument("--page-width", type=float, default=7.16, help="double-column figure width, inches")
    ap.add_argument("--recompute", action="store_true", help="ignore cached pipeline results")
    ap.add_argument("--skip-density", action="store_true")
    ap.add_argument("--bg", choices=["filtered", "raw"], default="filtered",
                    help="background of the frame figures: SVD-filtered frame (default) or raw B-mode frame")
    ap.add_argument("--only", nargs="+", choices=["overlay", "frame_crop", "errors", "recall_depth", "density"],
                    help="build only these figures, e.g. --only frame_crop density")
    ap.add_argument("--jmap", action="store_true", help="report 2J-1 (challenge J_map) in the table")
    args = ap.parse_args()

    video_path = os.path.join(args.data_folder, args.video_name)
    gt_path = os.path.join(args.data_folder, args.gt_name)
    out_dir = args.out or os.path.join(args.data_folder, "figures_2d")
    os.makedirs(out_dir, exist_ok=True)

    df_gt = read_gt(gt_path)

    # ---- run (or load) the two pipelines -----------------------------------------
    res, video_filtered = {}, None
    for key in ("rs", "gf"):
        cache = os.path.join(out_dir, f"cache_{key}.pkl")
        if os.path.exists(cache) and not args.recompute:
            print(f"[{NAMES[key]}] loading cached result ({cache})")
            with open(cache, "rb") as fh:
                res[key] = pickle.load(fh)
            continue
        if video_filtered is None:
            print("Reading video and applying SVD clutter filter ...")
            video_matrix = read_video(video_path)
            video_filtered = svd_filter(video_matrix)
            del video_matrix
        res[key] = run_method(key, video_filtered, df_gt, args.workers)
        with open(cache, "wb") as fh:
            pickle.dump(res[key], fh)

    sanity_check(res)

    # ---- figures -----------------------------------------------------------------
    print("\nBuilding figures ...")
    setup_matplotlib()

    f_idx = args.frame - 1
    raw_frame = load_background(video_path, f_idx, out_dir, args.bg)
    H, W = raw_frame.shape

    wanted = set(args.only) if args.only else {"frame_crop", "errors", "recall_depth", "density"}
    if args.skip_density:
        wanted.discard("density")
    if "overlay" in wanted:
        fig_overlay(res, df_gt, raw_frame, f_idx, args.crop, out_dir, args.col_width)
    if "frame_crop" in wanted:
        fig_frame_crop(res, df_gt, raw_frame, f_idx, args.crop, out_dir, args.page_width)
    if "errors" in wanted:
        fig_errors(res, out_dir, args.col_width)
    if "recall_depth" in wanted:
        fig_recall_depth(res, df_gt, out_dir, args.col_width)
    if "density" in wanted:
        fig_density(res, df_gt, H, W, out_dir, args.upsample, args.blur, args.page_width)
    write_table(res, out_dir, args.jmap)
    write_summary(res, out_dir)

    print(f"\nDone. Everything is in: {out_dir}")


if __name__ == "__main__":
    main()