import os
import sys
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.spatial.distance import cdist
from scipy.ndimage import maximum_filter, gaussian_filter
from scipy.signal import convolve2d
from scipy.optimize import linear_sum_assignment
import warnings
import concurrent.futures
# Display settings shared with src/invivo/ulm_brain.py (same values)
ULM_SETTINGS = {'UPSAMPLE_RATIO': 10, 'GAUSSIAN_BLUR': 0.0}
import matplotlib.pyplot as plt
try:
    import cv2
    USE_CV2 = True
except ImportError:
    import imageio
    USE_CV2 = False

sys.stdout.reconfigure(encoding='utf-8')


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# TOP-LEVEL FUNCTIONS FOR MULTIPROCESSING
# =============================================================================
def process_single_frame(f, filt_img, H, W, patch_r):
    """Worker function with Global thresholding and Parthasarathy Radial Symmetry Center (RSC)."""
    local_fits = []
    
    # 1. GLOBAL STATISTICAL THRESHOLD (Mean + 2.0 Sigma)
    mean_val = np.mean(filt_img)
    std_val = np.std(filt_img)
    thresh_val = mean_val + (2.0 * std_val)
    
    thresh_img = np.copy(filt_img)
    thresh_img[thresh_img < thresh_val] = 0
    
    # 2. STRICT MAXIMA EXTRACTION (size=5)
    local_max = (thresh_img == maximum_filter(thresh_img, size=5))
    peaks = (thresh_img > 0) & local_max
    candidates = np.argwhere(peaks)
    
    for z, x in candidates:
        if z - patch_r < 0 or z + patch_r + 1 > H or x - patch_r < 0 or x + patch_r + 1 > W:
            continue
            
        patch = filt_img[z - patch_r : z + patch_r + 1, x - patch_r : x + patch_r + 1]
        
        # 3. PARTHASARATHY RADIAL SYMMETRY CENTER (RSC) ALGORITHM

        # Calculate diagonal derivatives
        dIdu = patch[:-1, 1:] - patch[1:, :-1]
        dIdv = patch[:-1, :-1] - patch[1:, 1:]

        # 3x3 uniform averaging filter over the derivative fields
        kernel = np.ones((3, 3), dtype=float) / 9.0
        fdu = convolve2d(dIdu, kernel, mode="same", boundary="fill", fillvalue=0)
        fdv = convolve2d(dIdv, kernel, mode="same", boundary="fill", fillvalue=0)

        # Map back to Cartesian gradients (X and Z)
        gx = fdu - fdv
        gz = -(fdu + fdv)
        
        gx = gx.ravel()
        gz = gz.ravel()
        
        # Midpoint coordinates relative to the patch center
        z_grid, x_grid = np.mgrid[-patch_r:patch_r+1, -patch_r:patch_r+1]
        x_k = (x_grid[:-1, :-1] + 0.5).ravel()
        z_k = (z_grid[:-1, :-1] + 0.5).ravel()
        
        # Squared gradient magnitude calculation for proper weighting
        m2 = gx**2 + gz**2
        mask = m2 > 1e-6
        if not np.any(mask):
            continue
            
        gx = gx[mask]
        gz = gz[mask]
        x_k = x_k[mask]
        z_k = z_k[mask]
        m2 = m2[mask]
        
        # Calculate gradient-intensity centroid using squared magnitude
        sum_m2 = np.sum(m2)
        x_cg = np.sum(m2 * x_k) / sum_m2
        z_cg = np.sum(m2 * z_k) / sum_m2
        
        # Distance from centroid for spatial weighting
        dist = np.sqrt((x_k - x_cg)**2 + (z_k - z_cg)**2)
        
        # Parthasarathy Weighting formulation
        omega = 1.0 / np.maximum(dist, 1e-12)
        
        # Line normal vector (u, v) perpendicular to the intensity gradient
        u = -gz
        v = gx
        
        # Weighted least squares system matrices
        Suu = np.sum(omega * u**2)
        Svv = np.sum(omega * v**2)
        Suv = np.sum(omega * u * v)
        
        c_k = u * x_k + v * z_k
        bx = np.sum(omega * u * c_k)
        bz = np.sum(omega * v * c_k)
        
        A = np.array([
            [Suu, Suv],
            [Suv, Svv]
        ])
        b_vec = np.array([bx, bz])
        
        try:
            center = np.linalg.solve(A, b_vec)
            x_c_offset = center[0]
            z_c_offset = center[1]
            
            # Boundary constraint: True peak must lie within +/- 2 pixels of patch center
            if abs(x_c_offset) > 2.0 or abs(z_c_offset) > 2.0:
                continue
                
            local_fits.append({
                'intensity': filt_img[z, x],
                'z_final': z + z_c_offset,
                'x_final': x + x_c_offset,
                'f': f
            })
                
        except np.linalg.LinAlgError:
            continue
            
    return local_fits

# =============================================================================
# MAIN EXECUTION BLOCK
# =============================================================================
if __name__ == '__main__':
    # 1. PATHS & METADATA
    # Folder with net_003.avi and gt_scat_inside.txt (see data/README.md)
    DATA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'ultrasr_hf')
    VIDEO_PATH = os.path.join(DATA_FOLDER, "net_003.avi")
    GT_PATH = os.path.join(DATA_FOLDER, "gt_scat_inside.txt")
    # Results go to out_2d/ in the repository, not into the data folder
    OUTPUT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'out_2d')
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("="*80)
    print(" ULM BENCHMARK: STRICT EID1 (RADIAL SYMMETRY - 2D X-Z EVALUATION)")
    print("="*80)

    with open(GT_PATH, 'r') as f_obj:
        first_line = f_obj.readline().strip().split(',')
    
    gt_cols = ['frame', 'bubble_id', 'x_m', 'y_m', 'z_m', 'radius_m'] if len(first_line) > 5 else ['frame', 'bubble_id', 'x_m', 'y_m', 'z_m']

    df_gt = pd.read_csv(GT_PATH, sep=',', header=None, names=gt_cols[:len(first_line)])
    df_gt['x_mm'] = df_gt['x_m'] * 1000.0
    df_gt['z_mm'] = df_gt['z_m'] * 1000.0
    df_gt['frame'] = df_gt['frame'].astype(int) - 1
    df_gt['bubble_id'] = df_gt['bubble_id'].astype(int)

    FRAME_RATE = 50.0  
    z_bounds = [10.0, 30.0] 
    x_bounds = [-10.0, 10.0]

    # 2. READ VIDEO
    print("\n[STEP 1/5] Reading Video...")
    frames = []

    if USE_CV2:
        cap = cv2.VideoCapture(VIDEO_PATH)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(gray.astype(np.float32))
        cap.release()
    else:
        reader = imageio.get_reader(VIDEO_PATH)
        for frame in reader:
            gray = frame[..., 0] if frame.ndim == 3 else frame
            frames.append(gray.astype(np.float32))

    video_matrix = np.stack(frames, axis=-1)
    H, W, T = video_matrix.shape

    PIXEL_WIDTH_MM = (x_bounds[-1] - x_bounds[0]) / (W - 1)
    PIXEL_HEIGHT_MM = (z_bounds[-1] - z_bounds[0]) / (H - 1)

    # =============================================================================
    # 3. SVD CLUTTER FILTER
    # =============================================================================
    print("\n[STEP 1.5/5] Applying SVD Clutter Filter...")
    casorati = video_matrix.astype(np.float32).reshape(H * W, T)
    U, S, Vh = np.linalg.svd(casorati, full_matrices=False)
    
    S_filtered = np.copy(S)
    S_filtered[0:2] = 0
    
    casorati_filtered = U @ np.diag(S_filtered) @ Vh
    video_filtered = casorati_filtered.reshape(H, W, T)
    video_filtered[video_filtered < 0] = 0

    # =============================================================================
    # 4. PARALLEL LOCALIZATION
    # =============================================================================
    print("\n[STEP 2/5] Running Parallel Localization (Global Thresholding -> Radial Symmetry)...")
    patch_r = 3  
    all_fits = []

    tasks = [(f, video_filtered[:, :, f], H, W, patch_r) for f in range(T)]
    
    completed_frames = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(process_single_frame, *task): task for task in tasks}
        
        for future in concurrent.futures.as_completed(futures):
            completed_frames += 1
            sys.stdout.write(f"\r           Processed {completed_frames}/{T} frames ...")
            sys.stdout.flush()
            
            try:
                result = future.result()
                all_fits.extend(result)
            except Exception as exc:
                print(f"\nFrame processing generated an exception: {exc}")

    print("\n") 

    # =============================================================================
    # UNCONSTRAINED EXTRACTION & DUPLICATE PURGE
    # =============================================================================
    localized_pts_list = []
    if len(all_fits) > 0:
        for fit in all_fits:
            localized_pts_list.append([fit['intensity'], fit['z_final'], fit['x_final'], fit['f']])

    if len(localized_pts_list) > 0:
        df_preds = pd.DataFrame(localized_pts_list, columns=['int', 'z', 'x', 'f'])
        df_preds['z_round'] = df_preds['z'].round(1)
        df_preds['x_round'] = df_preds['x'].round(1)
        df_preds = df_preds.drop_duplicates(subset=['f', 'z_round', 'x_round'])
        localized_pts = df_preds[['int', 'z', 'x', 'f']].values
    else:
        localized_pts = np.array([])

    print(f"           Total verified microbubbles after purge: {len(localized_pts):,}")

    # =============================================================================
    # 5. METRIC 1: LOCALIZATION (PRECISION, RECALL, AED)
    # =============================================================================
    print("\n[STEP 3/5] Validating Localization Metrics...")
    val_settings = ULM_SETTINGS.copy()
    val_settings['FRAMERATE'] = FRAME_RATE
    val_settings['MIN_TRAJECTORY'] = 3  
    val_settings['MAX_JUMP'] = 10.0    
    val_settings['MAX_DROPPED_FRAMES'] = 1    

    if len(localized_pts) == 0:
        print("Error: No microbubbles localized.")
        sys.exit()

    pred_frames = localized_pts[:, 3].astype(int)
    pred_z_mm = (localized_pts[:, 1] * PIXEL_HEIGHT_MM) + z_bounds[0]
    pred_x_mm = (localized_pts[:, 2] * PIXEL_WIDTH_MM) + x_bounds[0]

    SEARCH_RADIUS_MM = 0.106  

    loc_tp, loc_fp, loc_fn = 0, 0, 0
    loc_errors_mm = []
    pred_to_gt_map = {} 

    for f_idx in range(len(frames)):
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
        LARGE_DIST = 1e9
        cost_matrix[cost_matrix > SEARCH_RADIUS_MM] = LARGE_DIST
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        valid_matches = cost_matrix[row_ind, col_ind] <= SEARCH_RADIUS_MM
        valid_preds = pred_indices[row_ind[valid_matches]]
        valid_gts = col_ind[valid_matches]
        valid_dists = cost_matrix[row_ind[valid_matches], col_ind[valid_matches]]
        
        for i in range(len(valid_preds)):
            pred_id = valid_preds[i]
            gt_id = valid_gts[i]
            
            loc_errors_mm.append(valid_dists[i])
            pred_to_gt_map[(f_idx, pred_id)] = gt_bids[gt_id]
            
        frame_tp = len(valid_preds)
        frame_fp = len(pred_coords) - frame_tp
        frame_fn = len(gt_coords) - frame_tp
        
        loc_tp += frame_tp
        loc_fp += frame_fp
        loc_fn += frame_fn

    loc_precision = loc_tp / (loc_tp + loc_fp) if (loc_tp + loc_fp) > 0 else 0
    loc_recall = loc_tp / (loc_tp + loc_fn) if (loc_tp + loc_fn) > 0 else 0
    loc_aed_um = np.mean(loc_errors_mm) * 1000.0 if loc_errors_mm else 0.0

    # =============================================================================
    # 6. METRIC 2 & 3: TRACKING & VELOCITY ERRORS
    # =============================================================================
    print("\n[STEP 4/5] Reconstructing Trajectories & Validating Flow Velocity...")

    pt_coords = []
    pt_indices = []
    for f_idx in range(len(frames)):
        mask = pred_frames == f_idx
        if np.any(mask):
            pt_coords.append(np.column_stack((localized_pts[mask, 1], localized_pts[mask, 2])))
            pt_indices.append(np.where(mask)[0])
        else:
            pt_coords.append(np.empty((0, 2)))
            pt_indices.append(np.array([], dtype=int))

    MAX_JUMP_PIXELS = val_settings.get('MAX_JUMP', 10.0)  
    MIN_TRK_LEN = val_settings.get('MIN_TRAJECTORY', 3)  
    MAX_DROPPED = val_settings.get('MAX_DROPPED_FRAMES', 1)
    LARGE_COST = 1e9        

    active_tracks = [] 
    finished_tracks = []
    
    for f_idx in range(len(pt_coords)):
        pts = pt_coords[f_idx]
        
        if len(active_tracks) == 0:
            for i in range(len(pts)):
                active_tracks.append({
                    'hist': [(f_idx, i)],
                    'pred_loc': pts[i],
                    'velocity': np.array([0.0, 0.0]),
                    'missed': 0
                })
            continue
            
        num_tracks = len(active_tracks)
        num_pts = len(pts)
        
        if num_pts > 0:
            # Cost = distance to the predicted position + direction penalty, for every
            # (track, detection) pair at once. Same formula as the original per-pair loops.
            P = np.array([t['pred_loc'] for t in active_tracks], dtype=float)
            V = np.array([t['velocity'] for t in active_tracks], dtype=float)
            L = np.array([pt_coords[t['hist'][-1][0]][t['hist'][-1][1]] for t in active_tracks], dtype=float)
            d = P[:, None, :] - pts[None, :, :]
            dist = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1])
            vn = np.sqrt(V[:, 0] * V[:, 0] + V[:, 1] * V[:, 1])[:, None]
            dir_current = V / (vn + 1e-9)
            prop = pts[None, :, :] - L[:, None, :]
            pn = np.sqrt(prop[..., 0] * prop[..., 0] + prop[..., 1] * prop[..., 1])[..., None]
            dir_proposed = prop / (pn + 1e-9)
            dot = dir_current[:, None, 0] * dir_proposed[..., 0] + dir_current[:, None, 1] * dir_proposed[..., 1]
            angle_penalty = (1.0 - dot) * MAX_JUMP_PIXELS
            angle_penalty[~np.any(V != 0, axis=1)] = 0.0   # no direction yet for new tracks
            cost_matrix = np.where(dist <= MAX_JUMP_PIXELS, dist + angle_penalty, LARGE_COST)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        else:
            row_ind, col_ind = [], []
        
        next_active = []
        assigned_pts = set()
        assigned_tracks = set()
        
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < (LARGE_COST / 2):
                trk = active_tracks[r]
                curr_loc = pts[c]
                
                prev_idx_data = trk['hist'][-1]
                prev_loc = pt_coords[prev_idx_data[0]][prev_idx_data[1]]
                
                dt_frames = f_idx - prev_idx_data[0]
                velocity = (curr_loc - prev_loc) / dt_frames
                
                pred_loc = curr_loc + velocity
                
                trk['hist'].append((f_idx, c))
                trk['pred_loc'] = pred_loc
                trk['velocity'] = velocity
                trk['missed'] = 0
                
                next_active.append(trk)
                assigned_pts.add(c)
                assigned_tracks.add(r)
                
        unassigned_tracks = set(range(num_tracks)) - assigned_tracks
        for r in unassigned_tracks:
            trk = active_tracks[r]
            if trk['missed'] < MAX_DROPPED:
                trk['missed'] += 1
                trk['pred_loc'] += trk['velocity']
                next_active.append(trk)
            else:
                finished_tracks.append(trk['hist'])
                
        if num_pts > 0:
            unassigned_pts = set(range(num_pts)) - assigned_pts
            for c in unassigned_pts:
                next_active.append({
                    'hist': [(f_idx, c)],
                    'pred_loc': pts[c],
                    'velocity': np.array([0.0, 0.0]),
                    'missed': 0
                })
                
        active_tracks = next_active
        
    finished_tracks.extend([t['hist'] for t in active_tracks])
    raw_tracks = [t for t in finished_tracks if len(t) >= MIN_TRK_LEN]

    track_tp_count, track_fp_count, track_fn_count = 0, 0, 0
    tp_d, fp_d, fn_d = 0.0, 0.0, 0.0
    vel_errors_mm_s = []

    localized_gt_nodes = set()
    for (f_idx, pred_id), gt_bid in pred_to_gt_map.items():
        localized_gt_nodes.add((gt_bid, f_idx))

    gt_pairs_dict = {}
    df_gt_sorted = df_gt.sort_values(by=['bubble_id', 'frame'])
    for bid, group in df_gt_sorted.groupby('bubble_id'):
        f_vals = group['frame'].values
        x_vals = group['x_mm'].values
        z_vals = group['z_mm'].values
        for k in range(len(f_vals) - 1):
            if f_vals[k+1] == f_vals[k] + 1:
                dx = x_vals[k+1] - x_vals[k]
                dz = z_vals[k+1] - z_vals[k]
                dist = np.sqrt(dx**2 + dz**2)
                gt_pairs_dict[(bid, f_vals[k], f_vals[k+1])] = {
                    'dist': dist, 'dx': dx, 'dz': dz
                }

    matched_gt_pairs = set()

    for trk in raw_tracks:
        for step in range(len(trk) - 1):
            f1, p1_local = trk[step]
            f2, p2_local = trk[step+1]
            
            if f2 == f1 + 1:
                g_p1 = pt_indices[f1][p1_local]
                g_p2 = pt_indices[f2][p2_local]
                
                dx_est = pred_x_mm[g_p2] - pred_x_mm[g_p1]
                dz_est = pred_z_mm[g_p2] - pred_z_mm[g_p1]
                pred_dist = np.sqrt(dx_est**2 + dz_est**2)
                
                bid1 = pred_to_gt_map.get((f1, g_p1), None)
                bid2 = pred_to_gt_map.get((f2, g_p2), None)
                
                if bid1 is not None and bid2 is not None:
                    if bid1 == bid2:
                        track_tp_count += 1
                        tp_d += pred_dist
                        matched_gt_pairs.add((bid1, f1, f2))
                        
                        dt = 1.0 / FRAME_RATE
                        vx_est = dx_est / dt
                        vz_est = dz_est / dt
                        
                        gt_data = gt_pairs_dict[(bid1, f1, f2)]
                        vx_gt = gt_data['dx'] / dt
                        vz_gt = gt_data['dz'] / dt
                        
                        vel_err = np.sqrt((vx_est - vx_gt)**2 + (vz_est - vz_gt)**2)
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

    denom = (tp_d + fp_d + fn_d)
    j_map = tp_d / denom if denom > 0 else 0.0

    track_precision = track_tp_count / (track_tp_count + track_fp_count) if (track_tp_count + track_fp_count) > 0 else 0
    track_recall = track_tp_count / (track_tp_count + track_fn_count) if (track_tp_count + track_fn_count) > 0 else 0

    vel_mae_mm_s = np.mean(vel_errors_mm_s) if vel_errors_mm_s else 0.0
    vel_rmse_mm_s = np.sqrt(np.mean(np.array(vel_errors_mm_s)**2)) if vel_errors_mm_s else 0.0

    # =============================================================================
    # 7. METRIC 4 & ULM_BRAIN EXACT VISUALIZATION
    # =============================================================================
    import pickle
    with open(os.path.join(OUTPUT_FOLDER, 'simu2_tracking_state_radial.pkl'), 'wb') as f:
        pickle.dump({
            'raw_tracks': raw_tracks, 
            'localized_pts': localized_pts, 
            'pt_indices': pt_indices, 
            'H': H, 
            'W': W,
            'raw_frame_127': video_matrix[:, :, 126] if T > 126 else None,
            'svd_frame_127': video_filtered[:, :, 126] if T > 126 else None,
            'raw_frame_200': video_matrix[:, :, 199] if T > 199 else None,
            'svd_frame_200': video_filtered[:, :, 199] if T > 199 else None
        }, f)
        
    print("\n[STEP 5/5] Generating Fine-Tuned Super-Resolution Map (With Interpolation)...")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    UPSAMPLE_RATIO = ULM_SETTINGS.get('UPSAMPLE_RATIO', 10)
    canvas_shape = (H * UPSAMPLE_RATIO + 1, W * UPSAMPLE_RATIO + 1)
    master_density_map = np.zeros(canvas_shape, dtype=np.float32)

    interp_factor = max(1, int(np.round(15.0 * UPSAMPLE_RATIO * 0.8))) 

    for trk in raw_tracks:
        if len(trk) < MIN_TRK_LEN:
            continue
            
        path_z = []
        path_x = []
        for step in trk:
            f, p_local = step
            g_p = pt_indices[f][p_local]
            path_z.append(localized_pts[g_p, 1])
            path_x.append(localized_pts[g_p, 2])
            
        path_z = np.array(path_z)
        path_x = np.array(path_x)
        
        time_steps = np.arange(len(path_z))
        dense_time = np.linspace(0, len(path_z) - 1, (len(path_z) - 1) * interp_factor + 1)
        
        path_z_interp = np.interp(dense_time, time_steps, path_z)
        path_x_interp = np.interp(dense_time, time_steps, path_x)
        
        pixel_z = np.floor(((path_z_interp + 1.0) * UPSAMPLE_RATIO) + 0.5).astype(int) - 1
        pixel_x = np.floor(((path_x_interp + 1.0) * UPSAMPLE_RATIO) + 0.5).astype(int) - 1
        
        valid_bounds = (pixel_z >= 0) & (pixel_z < canvas_shape[0]) & (pixel_x >= 0) & (pixel_x < canvas_shape[1])
        pixel_z, pixel_x = pixel_z[valid_bounds], pixel_x[valid_bounds]
        if len(pixel_z) == 0: continue
            
        unique_coords = np.unique(np.column_stack((pixel_z, pixel_x)), axis=0)
        master_density_map[unique_coords[:, 0], unique_coords[:, 1]] += 1

    print("           Applying 1/3 power law rendering and saving outputs...")
    compressed_display = master_density_map.copy()
    compressed_display = np.power(compressed_display, 1/3)
    
    if ULM_SETTINGS.get('GAUSSIAN_BLUR', 0) > 0:
        compressed_display = gaussian_filter(compressed_display, sigma=ULM_SETTINGS['GAUSSIAN_BLUR'])
        
    max_val = np.max(compressed_display)
    if max_val > 0: 
        compressed_display /= max_val

    dpi = 200
    fig = plt.figure(figsize=(compressed_display.shape[1]/dpi, compressed_display.shape[0]/dpi), dpi=dpi, frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(compressed_display, cmap='hot', vmin=0.0, vmax=1.0, interpolation='bicubic')
    ax.set_axis_off()
    
    session_id = "simu2_kinematic_interpolated"
    output_png = os.path.join(OUTPUT_FOLDER, 'density_map_radial_symmetry.png')
    fig.savefig(output_png, dpi=dpi, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    
    print(f"           Fine-tuned continuous map successfully saved to: {output_png}")

    # --- Background Dice/IoU Math ---
    GRID_H, GRID_W = video_matrix.shape[0] * 2, video_matrix.shape[1] * 2
    gt_density_grid = np.zeros((GRID_H, GRID_W), dtype=float)
    pred_density_grid = np.zeros((GRID_H, GRID_W), dtype=float)

    def grid_index(z_mm, x_mm):
        gz = np.clip((np.asarray(z_mm) - z_bounds[0]) / (z_bounds[-1] - z_bounds[0]) * (GRID_H - 1), 0, GRID_H - 1).astype(int)
        gx = np.clip((np.asarray(x_mm) - x_bounds[0]) / (x_bounds[-1] - x_bounds[0]) * (GRID_W - 1), 0, GRID_W - 1).astype(int)
        return gz, gx

    np.add.at(gt_density_grid, grid_index(df_gt['z_mm'].values, df_gt['x_mm'].values), 1)
    np.add.at(pred_density_grid, grid_index(pred_z_mm, pred_x_mm), 1)

    gt_mask = gaussian_filter(gt_density_grid, sigma=1.0) > 0.05
    pred_mask = gaussian_filter(pred_density_grid, sigma=1.0) > 0.05

    intersection = np.logical_and(gt_mask, pred_mask)
    union = np.logical_or(gt_mask, pred_mask)

    dice_score = (2.0 * np.sum(intersection)) / (np.sum(gt_mask) + np.sum(pred_mask)) if (np.sum(gt_mask) + np.sum(pred_mask)) > 0 else 0.0
    iou_score = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0.0
    
    # =============================================================================
    # 8. PRINT FINAL UNIFIED REPORT (CLEANED)
    # =============================================================================
    print("\n" + "="*80)
    print("             FINAL 2D X-Z ULM VALIDATION REPORT (STRICT PIPELINE)")
    print("="*80)
    print("1. LOCALIZATION METRICS (X-Z ONLY, 0.106 mm TOLERANCE):")
    print(f"   --> True Positives (TP)     : {loc_tp:,}")
    print(f"   --> False Positives (FP)    : {loc_fp:,}")
    print(f"   --> False Negatives (FN)    : {loc_fn:,}")
    print(f"   --> Precision               : {loc_precision:.4f} ({loc_precision*100:.2f}%)")
    print(f"   --> Recall                  : {loc_recall:.4f} ({loc_recall*100:.2f}%)")
    print(f"   --> Localization AED        : {loc_aed_um:.2f} µm")
    print("-" * 80)
    print("2. TRACKING METRICS (DISTANCE-WEIGHTED J-MAP):")
    print(f"   --> Track True Positives (TPd): {tp_d:.2f} mm traveled")
    print(f"   --> Track False Positives(FPd): {fp_d:.2f} mm traveled")
    print(f"   --> Track Missed Pairs   (FNd): {fn_d:.2f} mm traveled")
    print(f"   --> Tracking Distance Score   : {j_map:.4f} [0.0 to 1.0]")
    print(f"   --> (Raw Count TP)            : {track_tp_count:,}")
    print(f"   --> (Raw Count FP)            : {track_fp_count:,}")
    print(f"   --> (Raw Count FN)            : {track_fn_count:,}")
    print(f"   --> (Raw Count Precision)     : {track_precision:.4f} ({track_precision*100:.2f}%)")
    print(f"   --> (Raw Count Recall)        : {track_recall:.4f} ({track_recall*100:.2f}%)")
    print("-" * 80)
    print("3. VELOCITY ERROR METRICS (X-Z IN-PLANE VECTOR ERROR):")
    print(f"   --> Velocity MAE            : {vel_mae_mm_s:.2f} mm/s")
    print(f"   --> Velocity RMSE           : {vel_rmse_mm_s:.2f} mm/s")
    print("-" * 80)
    print("4. DENSITY MAP MASK COMPARISON:")
    print(f"   --> Dice Coefficient        : {dice_score:.4f}")
    print(f"   --> IoU Score               : {iou_score:.4f}")
    print("="*80 + "\n")