import os
import numpy as np
import scipy.io as sio
import scipy.linalg
import scipy.signal
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter
from scipy.ndimage import gaussian_filter
from skimage.morphology import reconstruction
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

## =============================================================================
# 1. GLOBAL CONFIGURATION & PATHS
# =============================================================================

# ULM Parameters for Dataset 1: In Vivo Rat Brain Bolus
ULM_SETTINGS = {
    'FRAMERATE': 1000,        # Sourced directly from hardware FrameRateUF
    'SVD_LIMITS': [10, -1],   # Discard first 10 eigenvectors to remove skull/tissue
    'MAX_JUMP': 2.0,          # Maximum linking distance (pixels) - increased for faster blood flow
    'MAX_DROPPED_FRAMES': 0,  # Gap closing allowance
    'MIN_TRAJECTORY': 10,     # Minimum length for a valid track (bubbles are more stable here)
    'MAX_BUBBLES': 100,       # Max bubbles per frame to prevent overlap
    'NLOCAL_MAX': 4,          # Density limit for Radial Symmetry
    'FREQ_LOW': 50.0,         # Bandpass lower bound (Hz)
    'FREQ_HIGH': 250.0,       # Bandpass upper bound (Hz)
    'UPSAMPLE_RATIO': 10,     # Super-resolution pixel scaling
    'MASK_SIZE': [3, 3],      # Radial symmetry mask size
    'GAUSSIAN_BLUR': 0.0      # Display rendering blur (Disabled for Dataset 1 in MATLAB)
}

# Define Input/Output Directories
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# UPDATE THIS TO POINT TO YOUR NEW DATASET FOLDER
DATA_INPUT = os.path.join(CURRENT_DIR, 'PALA_data_InVivoRatBrainBolus', 'IQ')
DATA_OUTPUT = os.path.join(CURRENT_DIR, 'Results', 'PALA_Python_Export_RatBrain')

# Ensure output directory exists
os.makedirs(DATA_OUTPUT, exist_ok=True)

# =============================================================================
# 3. EXACT MATHEMATICAL CORE ENGINES
# =============================================================================

def apply_svd_clutter_filter(iq_data, cutoff_limits):
    rows, cols, frames = iq_data.shape
    casorati_matrix = iq_data.reshape((rows * cols, frames), order='F')
    
    start_idx = max(0, int(cutoff_limits[0]) - 1)
    end_idx = frames if cutoff_limits[1] == -1 else int(cutoff_limits[1])
    
    if start_idx < 1 and end_idx >= frames:
        return iq_data
    
    # EXACT MATCH: [U,~] = svd(X'*X)
    corr_matrix = np.dot(casorati_matrix.conj().T, casorati_matrix)
    U, _, _ = scipy.linalg.svd(corr_matrix, full_matrices=False, lapack_driver='gesvd')
    
    V = np.dot(casorati_matrix, U)
    filtered_casorati = np.dot(V[:, start_idx:end_idx], U[:, start_idx:end_idx].conj().T)
    
    return filtered_casorati.reshape((rows, cols, frames), order='F')

def detect_morphological_peaks(img_array):
    img_float = img_array.astype(np.float64)
    marker_img = img_float - 1e-6
    kernel_3x3 = np.ones((3, 3), dtype=bool)
    morph_recon = reconstruction(marker_img, img_float, method='dilation', footprint=kernel_3x3)
    return (img_float > morph_recon) & (img_float > 0)

def smooth_trajectory(coords, window=20):
    smoothed_coords = np.zeros_like(coords, dtype=np.float64)
    total_pts = len(coords)
    for idx in range(total_pts):
        dynamic_margin = min(idx, total_pts - 1 - idx, (window - 1) // 2)
        smoothed_coords[idx] = np.mean(coords[idx - dynamic_margin : idx + dynamic_margin + 1])
    return smoothed_coords

def conv2_exact_matlab(A, B):
    return scipy.signal.convolve2d(A, B, mode='same', boundary='fill', fillvalue=0.0)

def interp1_exact_matlab(x_old, y_old, x_new):
    return np.interp(x_new, x_old, y_old)

def compute_subpixel_radial_symmetry_exact(patch):
    Nz, Nx = patch.shape
    z_grid, x_grid = np.mgrid[0:Nz-1, 0:Nx-1]
    z_grid = z_grid - (Nz - 1) / 2.0 + 0.5
    x_grid = x_grid - (Nx - 1) / 2.0 + 0.5

    grad_z = patch[:-1, 1:] - patch[1:, :-1]
    grad_x = patch[:-1, :-1] - patch[1:, 1:]

    avg_kernel = np.ones((3, 3)) / 9.0
    smooth_z = conv2_exact_matlab(grad_z, avg_kernel)
    smooth_x = conv2_exact_matlab(grad_x, avg_kernel)
    
    magnitude_sq = smooth_z**2 + smooth_x**2

    # EXACT MATCH: NaN/Inf manual fallback
    with np.errstate(divide='ignore', invalid='ignore'):
        m = -(smooth_x + smooth_z) / (smooth_z - smooth_x)
        unsmooth_m = (grad_x + grad_z) / (grad_z - grad_x)
        
        nan_mask = np.isnan(m)
        if np.any(nan_mask):
            m[nan_mask] = unsmooth_m[nan_mask]
        if np.any(np.isnan(m)):
            m[np.isnan(m)] = 0
            
        inf_mask = np.isinf(m)
        if np.any(inf_mask):
            valid_m = m[~inf_mask]
            if len(valid_m) > 0:
                m[inf_mask] = 10 * np.max(valid_m)
            else:
                m = unsmooth_m

    intercept = z_grid - m * x_grid
    sum_mag_sq = np.sum(magnitude_sq)
    if sum_mag_sq == 0: return 0.0, 0.0

    z_center = np.sum(magnitude_sq * z_grid) / sum_mag_sq
    x_center = np.sum(magnitude_sq * x_grid) / sum_mag_sq

    distances = np.sqrt((z_grid - z_center)**2 + (x_grid - x_center)**2)
    distances[distances == 0] = 1e-10
    weights = magnitude_sq / distances

    w_slope_mod = weights / (m**2 + 1)
    sum_w = np.sum(w_slope_mod)
    sum_w_slope_sq = np.sum(m**2 * w_slope_mod)
    sum_w_slope = np.sum(m * w_slope_mod)
    sum_w_slope_int = np.sum(m * intercept * w_slope_mod)
    sum_w_int = np.sum(intercept * w_slope_mod)

    determinant = sum_w_slope**2 - sum_w_slope_sq * sum_w
    if abs(determinant) < 1e-10: return 0.0, 0.0

    final_x = (sum_w_slope_int * sum_w - sum_w_slope * sum_w_int) / determinant
    final_z = (sum_w_slope_int * sum_w_slope - sum_w_slope_sq * sum_w_int) / determinant
    return final_z, final_x


# =============================================================================
# 4. EXACT TRACKING LOGIC
# =============================================================================

def munkres_exact(cost_mat):
    cost_mat = np.array(cost_mat, dtype=float)
    assignment = np.zeros(cost_mat.shape[0], dtype=int) - 1
    cost = 0.0

    valid_mat = ~np.isnan(cost_mat) & (cost_mat < np.inf)
    if not np.any(valid_mat): return assignment, cost

    sum_valid = np.sum(cost_mat[valid_mat])
    big_m = 10 ** (np.ceil(np.log10(sum_valid)) + 1) if sum_valid > 0 else 10.0
    
    c_mat = cost_mat.copy()
    c_mat[~valid_mat] = big_m

    valid_col = np.any(valid_mat, axis=0)
    valid_row = np.any(valid_mat, axis=1)

    n_rows = np.sum(valid_row)
    n_cols = np.sum(valid_col)
    n = max(n_rows, n_cols)
    if n == 0: return assignment, cost

    maxv = 10 * np.max(c_mat[valid_mat])
    d_mat = np.full((n, n), maxv, dtype=float)
    d_mat[:n_rows, :n_cols] = c_mat[np.ix_(valid_row, valid_col)]

    min_r = np.min(d_mat, axis=1)
    min_c = np.min(d_mat - min_r[:, np.newaxis], axis=0)

    z_p = d_mat == (min_c + min_r[:, np.newaxis])
    star_z = np.zeros(n, dtype=int) - 1
    
    while np.any(z_p):
        c_arr, r_arr = np.where(z_p.T)
        r, c = r_arr[0], c_arr[0]
        star_z[r] = c
        z_p[r, :] = False
        z_p[:, c] = False

    while True:
        if np.all(star_z >= 0): break
        
        cover_column = np.zeros(n, dtype=bool)
        cover_column[star_z[star_z >= 0]] = True
        cover_row = np.zeros(n, dtype=bool)
        prime_z = np.zeros(n, dtype=int) - 1
        
        diff = d_mat[~cover_row][:, ~cover_column] - (min_r[~cover_row, np.newaxis] + min_c[np.newaxis, ~cover_column])
        c_idx_rel, r_idx_rel = np.where(diff.T == 0) 
        
        c_r = np.where(~cover_row)[0]
        c_c = np.where(~cover_column)[0]
        r_idx = c_r[r_idx_rel]
        c_idx = c_c[c_idx_rel]
        
        while True:
            step = 6
            while len(c_idx) > 0:
                u_zr, u_zc = r_idx[0], c_idx[0]
                prime_z[u_zr] = u_zc
                stz = star_z[u_zr]
                
                if stz == -1:
                    step = 5
                    break
                    
                cover_row[u_zr] = True
                cover_column[stz] = False
                
                mask = r_idx != u_zr
                r_idx = r_idx[mask]
                c_idx = c_idx[mask]
                
                c_r = np.where(~cover_row)[0]
                mask_z = d_mat[~cover_row, stz] == (min_r[~cover_row] + min_c[stz])
                
                r_idx = np.concatenate((r_idx, c_r[mask_z]))
                c_idx = np.concatenate((c_idx, np.full(np.sum(mask_z), stz, dtype=int)))
                
            if step == 6:
                sub_d = d_mat[~cover_row][:, ~cover_column]
                sub_r = min_r[~cover_row]
                sub_c = min_c[~cover_column]
                
                diff_m = sub_d - (sub_r[:, np.newaxis] + sub_c[np.newaxis, :])
                minval = np.min(diff_m)
                
                c_idx_rel, r_idx_rel = np.where(diff_m.T == minval) 
                r_idx = np.where(~cover_row)[0][r_idx_rel]
                c_idx = np.where(~cover_column)[0][c_idx_rel]
                
                min_c[~cover_column] += minval
                min_r[cover_row] -= minval
            else:
                break
                
        row_z1_arr = np.where(star_z == u_zc)[0]
        row_z1 = row_z1_arr[0] if len(row_z1_arr) > 0 else -1
        star_z[u_zr] = u_zc
        
        while row_z1 != -1:
            star_z[row_z1] = -1
            u_zc = prime_z[row_z1]
            u_zr = row_z1
            row_z1_arr = np.where(star_z == u_zc)[0]
            row_z1 = row_z1_arr[0] if len(row_z1_arr) > 0 else -1
            star_z[u_zr] = u_zc

    row_idx = np.where(valid_row)[0]
    col_idx = np.where(valid_col)[0]
    
    star_z = star_z[:n_rows]
    v_idx = star_z < n_cols
    
    assigned_rows = row_idx[v_idx]
    assigned_cols = col_idx[star_z[v_idx]]
    
    assignment[assigned_rows] = assigned_cols
    
    for r, c in zip(assigned_rows, assigned_cols):
        if not valid_mat[r, c]:
            assignment[r] = -1
            
    assigned_mask = assignment >= 0
    if np.any(assigned_mask):
        cost = np.sum(cost_mat[assigned_mask, assignment[assigned_mask]])
        
    return assignment, cost

def assign_frame_to_frame(pts_a, pts_b, max_radius):
    if len(pts_a) == 0 or len(pts_b) == 0: 
        return np.full(len(pts_a), -1, dtype=int)
    
    delta = pts_b[np.newaxis, :, :] - pts_a[:, np.newaxis, :]
    dist_sq = np.sum(delta**2, axis=2).astype(float)
    radius_sq = max_radius ** 2
    dist_sq[dist_sq > radius_sq] = np.inf
    
    assignment, _ = munkres_exact(dist_sq)
    
    assignments = np.full(len(pts_a), -1, dtype=int)
    for i, target_idx in enumerate(assignment):
        if target_idx != -1 and dist_sq[i, target_idx] <= radius_sq:
            assignments[i] = target_idx
            
    return assignments

def stitch_track_gaps(pts_a, pts_b, max_radius):
    if len(pts_a) == 0 or len(pts_b) == 0: 
        return np.full(len(pts_a), -1, dtype=int)
        
    delta = pts_b[np.newaxis, :, :] - pts_a[:, np.newaxis, :]
    dist_sq = np.sum(delta**2, axis=2).astype(float)
    radius_sq = max_radius ** 2
    dist_sq[dist_sq > radius_sq] = np.inf
    
    assignments = np.full(len(pts_a), -1, dtype=int)
    
    while not np.all(np.isinf(dist_sq)):
        row_mins = np.min(dist_sq, axis=1)
        target_matches = np.argmin(dist_sq, axis=1)
        priority_order = np.argsort(row_mins, kind='stable')
        
        for src_idx in priority_order:
            tgt_idx = target_matches[src_idx]
            if tgt_idx in assignments:
                break 
            else:
                assignments[src_idx] = tgt_idx
                dist_sq[:, tgt_idx] = np.inf
                dist_sq[src_idx, :] = np.inf
                if np.all(np.isinf(dist_sq)): break
    return assignments

def reconstruct_microbubble_tracks(frame_points, settings):
    total_frames = len(frame_points)
    pts_per_frame = [len(f) for f in frame_points]
    total_pts = sum(pts_per_frame)
    if total_pts == 0: return []
    
    free_targets = [list(range(n)) for n in pts_per_frame]
    free_sources = [list(range(n)) for n in pts_per_frame]
    
    forward_links = np.full(total_pts, -1, dtype=int)
    global_offsets = np.insert(np.cumsum(pts_per_frame), 0, 0)
    
    radius = settings['MAX_JUMP']
    gap_allowance = settings['MAX_DROPPED_FRAMES']
    
    for f in range(total_frames - 1):
        matches = assign_frame_to_frame(frame_points[f], frame_points[f+1], radius)
        for src_node, tgt_node in enumerate(matches):
            if tgt_node != -1:
                forward_links[global_offsets[f] + src_node] = global_offsets[f+1] + tgt_node
                free_sources[f].remove(src_node)
                free_targets[f+1].remove(tgt_node)
                
    if gap_allowance > 0:
        for f in range(total_frames - 2):
            for future_f in range(f + 2, min(f + gap_allowance + 1, total_frames)):
                if not free_sources[f] or not free_targets[future_f]: continue
                
                src_pts = frame_points[f][free_sources[f]]
                tgt_pts = frame_points[future_f][free_targets[future_f]]
                matches = stitch_track_gaps(src_pts, tgt_pts, radius)
                
                rem_src, rem_tgt = [], []
                for k, t_idx in enumerate(matches):
                    if t_idx != -1:
                        orig_src = free_sources[f][k]
                        orig_tgt = free_targets[future_f][t_idx]
                        forward_links[global_offsets[f] + orig_src] = global_offsets[future_f] + orig_tgt
                        rem_src.append(orig_src)
                        rem_tgt.append(orig_tgt)
                        
                for item in rem_src: free_sources[f].remove(item)
                for item in rem_tgt: free_targets[future_f].remove(item)
                
    indegrees = np.zeros(total_pts, dtype=int)
    for link in forward_links:
        if link != -1: indegrees[link] += 1
            
    final_trajectories = []
    for start_idx in np.where(indegrees == 0)[0]:
        path = []
        curr_node = start_idx
        while curr_node != -1:
            f_idx = np.searchsorted(global_offsets[1:], curr_node, side='right')
            path.append([f_idx, curr_node - global_offsets[f_idx]])
            curr_node = forward_links[curr_node]
        final_trajectories.append(path)
        
    return final_trajectories


# =============================================================================
# 5. HIGH-LEVEL WRAPPERS
# =============================================================================

def extract_and_localize_microbubbles_exact(matrix_in, settings):
    depth, width, frames = matrix_in.shape
    margin_z = int(np.round(settings['MASK_SIZE'][0] / 2.0))
    margin_x = int(np.round(settings['MASK_SIZE'][1] / 2.0))
    recorded_points = []
    
    for t_idx in range(frames):
        current_frame = np.abs(matrix_in[:, :, t_idx])
        peak_mask = detect_morphological_peaks(current_frame)
        
        peak_mask[:margin_z, :] = False; peak_mask[-margin_z:, :] = False
        peak_mask[:, :margin_x] = False; peak_mask[:, -margin_x:] = False
        
        candidates = np.argwhere(peak_mask)
        if len(candidates) == 0: continue
            
        peak_values = current_frame[candidates[:, 0], candidates[:, 1]]
        
        # EXACT MATCH: N+1 array slice offset
        if len(peak_values) > settings['MAX_BUBBLES']:
            sorted_peaks = np.sort(peak_values)[::-1]
            cutoff_value = sorted_peaks[settings['MAX_BUBBLES']]
            
            valid_mask = peak_values > cutoff_value
            candidates = candidates[valid_mask]
            peak_values = peak_values[valid_mask]
        
        if len(candidates) == 0: continue
        
        for z, x in candidates:
            roi = current_frame[z - margin_z : z + margin_z + 1, x - margin_x : x + margin_x + 1]
            
            # EXACT MATCH: Enforce NLocalMax=4 threshold
            if np.sum(detect_morphological_peaks(roi)) > settings['NLOCAL_MAX']: 
                continue
                
            sub_z, sub_x = compute_subpixel_radial_symmetry_exact(roi)
            if abs(sub_z) > margin_z or abs(sub_x) > margin_x: continue
            
            recorded_points.append([current_frame[z, x], z + sub_z, x + sub_x, t_idx])
            
    return np.array(recorded_points)

def perform_tracking_and_interpolation_exact(tracking_data, settings):
    if len(tracking_data) == 0: return []
    unique_frames = np.unique(tracking_data[:, 3]).astype(int)
    start_f, end_f = int(np.min(unique_frames)), int(np.max(unique_frames))
    
    pt_coords, pt_metadata = [], [] 
    for t_idx in range(start_f, end_f + 1):
        mask = np.where(tracking_data[:, 3] == t_idx)[0]
        if len(mask) > 0:
            pt_coords.append(tracking_data[mask, 1:3])
            pt_metadata.append(tracking_data[mask])
        else:
            pt_coords.append(np.empty((0, 2)))
            pt_metadata.append(np.empty((0, 4)))
            
    raw_trajectories = reconstruct_microbubble_tracks(pt_coords, settings)
    
    upsample_ratio = max(1, int(np.round(settings['MAX_JUMP'] * settings['UPSAMPLE_RATIO'] * 0.8)))
    interpolated_paths = []
    
    for trajectory in raw_trajectories:
        if len(trajectory) >= settings['MIN_TRAJECTORY']:
            path_data = np.array([pt_metadata[f_idx][p_idx, 1:4] for f_idx, p_idx in trajectory])
            z_vals, x_vals = path_data[:, 0], path_data[:, 1]
            
            z_smoothed = smooth_trajectory(z_vals, window=20)
            x_smoothed = smooth_trajectory(x_vals, window=20)
            
            time_steps = np.arange(len(z_vals))
            dense_time = np.linspace(0, len(z_vals) - 1, (len(z_vals) - 1) * upsample_ratio + 1)
            
            z_interp = interp1_exact_matlab(time_steps, z_smoothed, dense_time)
            x_interp = interp1_exact_matlab(time_steps, x_smoothed, dense_time)
            
            interpolated_paths.append(np.column_stack((z_interp, x_interp)))
            
    return interpolated_paths

def render_super_resolution_image(trajectories, canvas_dimensions, settings):
    density_map = np.zeros(canvas_dimensions, dtype=np.float32)
    bb = settings['UPSAMPLE_RATIO']
    
    for path in trajectories:
        # EXACT MATCH: MATLAB MatOut transform (aa offset shifts +2.0 to 0-based Python coordinates)
        pixel_z = np.floor(((path[:, 0] + 1.0) * bb) + 0.5).astype(int) - 1
        pixel_x = np.floor(((path[:, 1] + 1.0) * bb) + 0.5).astype(int) - 1
        
        valid_bounds = (pixel_z >= 0) & (pixel_z < canvas_dimensions[0]) & (pixel_x >= 0) & (pixel_x < canvas_dimensions[1])
        pixel_z, pixel_x = pixel_z[valid_bounds], pixel_x[valid_bounds]
        if len(pixel_z) == 0: continue
            
        # EXACT MATCH: Tracks are counted only once per pixel (ind = unique(ind))
        unique_coords = np.unique(np.column_stack((pixel_z, pixel_x)), axis=0)
        
        # Accumulate the filtered, unique coordinates
        density_map[unique_coords[:, 0], unique_coords[:, 1]] += 1
        
    return density_map


# =============================================================================
# 6. PARALLEL EXECUTION & MAIN
# =============================================================================

def process_data_chunk(file_path, file_name, settings, filter_b, filter_a, canvas_size):
    try:
        try:
            mat_data = sio.loadmat(file_path)
            data_keys = [k for k in mat_data.keys() if not k.startswith('__')]
            target_var = 'IQ' if 'IQ' in data_keys else (data_keys[0] if data_keys else None)
            if not target_var: 
                return file_name, None, 0
                
            iq_array = mat_data[target_var]
            if iq_array.shape[0] < 10: iq_array = np.moveaxis(iq_array, 0, -1)
            iq_array = iq_array.astype(np.complex64)
            
            # EXACT MATCH: Border blanking limits
            iq_array[:, [0, -1], :] = 0
            iq_array[[0, -1], :, :] = 0
            
        except Exception as e:
            print(f"  [LOAD ERROR] {file_name}: {e}")
            return file_name, None, 0

        iq_filtered = apply_svd_clutter_filter(iq_array, settings['SVD_LIMITS'])
        iq_filtered = lfilter(filter_b, filter_a, iq_filtered, axis=-1)
        iq_filtered[~np.isfinite(iq_filtered)] = 0
        
        localized_pts = extract_and_localize_microbubbles_exact(iq_filtered, settings)
        final_trajectories = perform_tracking_and_interpolation_exact(localized_pts, settings)
        density_chunk = render_super_resolution_image(final_trajectories, canvas_size, settings)
        
        return file_name, density_chunk, len(final_trajectories)

    except Exception as e:
        print(f"  [CRASH IN WORKER] {file_name} generated an exception: {e}")
        return file_name, None, 0


if __name__ == '__main__':
    if not os.path.exists(DATA_INPUT):
        print(f"Data directory not found: {DATA_INPUT}")
        exit()
        
    dataset_files = sorted([f for f in os.listdir(DATA_INPUT) if f.endswith('.mat')])
    print(f"[START] Processing {len(dataset_files)} Data Blocks")
    session_id = datetime.now().strftime("%H%M%S")
    
    nyquist = 0.5 * ULM_SETTINGS['FRAMERATE']
    f_b, f_a = butter(2, [ULM_SETTINGS['FREQ_LOW']/nyquist, ULM_SETTINGS['FREQ_HIGH']/nyquist], btype='bandpass')

    init_file = os.path.join(DATA_INPUT, dataset_files[0])
    init_data = sio.loadmat(init_file)
    init_key = [k for k in init_data.keys() if not k.startswith('__')][0]
    height, width = init_data[init_key].shape[0], init_data[init_key].shape[1]
    
    # EXACT MATCH: MATLAB padding res*[H W]+[1 1]
    canvas_shape = (height * ULM_SETTINGS['UPSAMPLE_RATIO'] + 1, width * ULM_SETTINGS['UPSAMPLE_RATIO'] + 1)
    master_density_map = np.zeros(canvas_shape, dtype=np.float32)

    available_cores = 10 #max(1, multiprocessing.cpu_count() - 1)
    print(f"--> Initiating {available_cores} worker threads")
    
    start_time = datetime.now()
    
    with ProcessPoolExecutor(max_workers=available_cores) as executor:
        task_futures = {
            executor.submit(process_data_chunk, os.path.join(DATA_INPUT, f), f, ULM_SETTINGS, f_b, f_a, canvas_shape): f 
            for f in dataset_files
        }
        
        finished_tasks = 0
        for task in as_completed(task_futures):
            f_name = task_futures[task]
            try:
                res_name, chunk_map, tracks_found = task.result()
                if chunk_map is not None:
                    master_density_map += chunk_map
                    finished_tasks += 1
                    print(f"  [{finished_tasks}/{len(dataset_files)}] {res_name} Processed | Flow Vectors: {tracks_found}")
            except Exception as e:
                print(f"  [ERROR] {f_name} failed: {e}")

    end_time = datetime.now()
    print(f"\n[DONE] Compute cycle completed in {(end_time - start_time).total_seconds():.1f}s.")
    
   # -------------------------------------------------------------------------
    # EXPORT & VISUALIZATION (MATLAB CUBE ROOT MATCH)
    # -------------------------------------------------------------------------
    print("--> Applying 1/3 power law rendering and saving outputs...")
    compressed_display = master_density_map.copy()
    
    # MATLAB uses a 1/3 power law for the Rat Brain to highlight fine capillaries
    compressed_display = np.power(compressed_display, 1/3)
    
    # Only blur if settings demand it (MATLAB set this to 0 for Rat Brain)
    if ULM_SETTINGS['GAUSSIAN_BLUR'] > 0:
        compressed_display = gaussian_filter(compressed_display, sigma=ULM_SETTINGS['GAUSSIAN_BLUR'])
        
    # Normalize for image saving
    max_val = np.max(compressed_display)
    if max_val > 0: 
        compressed_display /= max_val

    # Scale Bar (100 pixels wide)
    pos_x, pos_z = 59, compressed_display.shape[0] - 70
    compressed_display[pos_z-2:pos_z+3, pos_x+1:pos_x+101] = 1.0

    # Save raw array data
    sio.savemat(os.path.join(DATA_OUTPUT, f'Output_Data_{session_id}.mat'), {'MasterCanvas': master_density_map})
    
    # Save image with precise dpi mapping to prevent matplotlib resizing artifacts
    dpi = 200
    fig = plt.figure(figsize=(compressed_display.shape[1]/dpi, compressed_display.shape[0]/dpi), dpi=dpi, frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(compressed_display, cmap='hot', vmin=0.0, vmax=1.0, interpolation='bicubic')
    ax.set_axis_off()
    
    output_png = os.path.join(DATA_OUTPUT, f'Output_Map_CubeRoot_{session_id}.png')
    fig.savefig(output_png, dpi=dpi, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    
    print(f"[DONE] Images and Arrays saved to: {DATA_OUTPUT}")