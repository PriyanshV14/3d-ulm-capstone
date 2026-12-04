"""
3D ULM pipeline: volume stack -> bubble positions -> tracks -> vessel density -> STL mesh -> score vs ground truth.

Input  : vol_px.npy (frame, z, x, y) + grid.json   (made by tools/load_step3.py from the BUFF / Field II output)
Output : <out>/locs.npz, tracks.npz, density.npy, vessel.stl, metrics.json, overview.png

Stages (each is cached; use --redo locs|tracks|vessel to repeat from that stage):
  1 SVD clutter filter   same as the 2D code (remove the first singular values), done with the small
                         500x500 Gram matrix so it fits in 16 GB of RAM
  2 localisation         global threshold (mean + k*std) -> 3D local maxima -> 2D Gaussian curve fit on the x-z patch
                         (scipy curve_fit, as in the 2D Gaussian-fit code) -> y from a 3-plane fit (parabola on log amplitude;
                         --y-method gauss uses a 1D Gaussian fit over 5 planes instead)
  3 tracking             3D Hungarian assignment with constant-velocity prediction and short gap bridging
  4 density + STL        track points -> 3D density -> smooth -> threshold -> marching cubes -> .stl (metres)
  5 scoring              localisation precision/recall/RMSE, link precision/recall, J-map, velocity error,
                         mesh-to-mesh distance and Dice vs the ground truth
"""
import argparse, json, os, sys, time, warnings
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment, curve_fit
from scipy.signal import savgol_filter
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import multiprocessing as mp

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------------------------------------------
# 1. SVD clutter filter (Gram-matrix version of  S[0:r] = 0 )
# ----------------------------------------------------------------------------------------------------------------
def svd_projection(vol, r, chunk_elems=60_000_000):
    """Returns V (T x r) and P (r x Nz x Nx x Ny) so that filtered[f] = vol[f] - sum_k P[k] * V[f, k]."""
    T, Nz, Nx, Ny = vol.shape
    rows = max(1, int(chunk_elems // (T * Nx * Ny)))
    G = np.zeros((T, T))
    for z0 in range(0, Nz, rows):
        A = np.asarray(vol[:, z0:z0 + rows], dtype=np.float32).reshape(T, -1)
        G += (A @ A.T).astype(np.float64)
    w, V = np.linalg.eigh(G)
    V = V[:, np.argsort(w)[::-1][:r]].astype(np.float32)
    P = np.zeros((r, Nz, Nx, Ny), np.float32)
    for z0 in range(0, Nz, rows):
        A = np.asarray(vol[:, z0:z0 + rows], dtype=np.float32).reshape(T, -1)
        P[:, z0:z0 + rows] = (V.T @ A).reshape(r, -1, Nx, Ny)
    return V, P


# ----------------------------------------------------------------------------------------------------------------
# 2. localisation
# ----------------------------------------------------------------------------------------------------------------
def _gauss2d(coords, amplitude, z_center, x_center, sigma_z, sigma_x, offset):
    z, x = coords
    return (offset + amplitude * np.exp(-(((z - z_center) ** 2) / (2 * sigma_z ** 2) + ((x - x_center) ** 2) / (2 * sigma_x ** 2)))).ravel()


def gauss_xz(patch, r):
    """2D Gaussian fit of a (2r+1)^2 patch, same model and bounds as track_correction.py (centre within +-2 px, sigma 0.5..4 px,
    start sigma 1.5). Returns (dx, dz) px or None if the fit fails."""
    pmin, pmax = patch.min(), patch.max()
    if pmax == pmin:
        return None
    coords = np.mgrid[-r:r + 1, -r:r + 1]
    try:
        popt, _ = curve_fit(_gauss2d, coords, patch.ravel(), p0=(pmax - pmin, 0.0, 0.0, 1.5, 1.5, pmin),
                            bounds=((0, -2.0, -2.0, 0.5, 0.5, -np.inf), (np.inf, 2.0, 2.0, 4.0, 4.0, np.inf)), maxfev=1500)
    except (RuntimeError, ValueError):
        return None
    return popt[2], popt[1]                                                # x_center, z_center  (dx, dz)


def _gauss1d(t, amplitude, centre, sigma, offset):
    return offset + amplitude * np.exp(-((t - centre) ** 2) / (2 * sigma ** 2))


def gauss_y(profile, half):
    """1D Gaussian fit of the brightness across the 2*half+1 planes around the candidate plane (plane units, centre = 0).
    Same style as the x-z fit: free amplitude, centre, width, offset; centre within +-1 plane, sigma 0.3..4 planes.
    Returns dy in planes, or None if the fit fails."""
    pmin, pmax = profile.min(), profile.max()
    if pmax - pmin < 1e-6:
        return None
    t = np.arange(-half, half + 1, dtype=np.float64)
    try:
        popt, _ = curve_fit(_gauss1d, t, profile.astype(np.float64), p0=(pmax - pmin, 0.0, 1.2, pmin),
                            bounds=((0, -1.0, 0.3, -np.inf), (np.inf, 1.0, 4.0, np.inf)), maxfev=1500)
    except (RuntimeError, ValueError):
        return None
    return float(popt[1])


_W = {}


def _init_worker(vol_path, V, P, cfg):
    _W["vol"] = np.load(vol_path, mmap_mode="r")
    _W["V"], _W["P"], _W["cfg"] = V, P, cfg


def localize_frame(f):
    cfg, V, P = _W["cfg"], _W["V"], _W["P"]
    raw = np.asarray(_W["vol"][f], dtype=np.float32)                       # (z, x, y)
    for k in range(V.shape[1]):
        raw -= P[k] * V[f, k]                                              # SVD-filtered, unclipped
    F = np.maximum(raw, 0)                                                 # clipped like the 2D code
    Nz, Nx, Ny = F.shape
    D = ndi.gaussian_filter(F, cfg["det_sigma"]) if any(cfg["det_sigma"]) else F
    thr = D.mean() + cfg["k_sigma"] * D.std()
    mx = ndi.maximum_filter(D, size=cfg["nms_size"])
    cand = np.argwhere((D == mx) & (D > thr))
    r = cfg["patch_r"]
    out = []
    for z, x, y in cand:
        yh = cfg["y_half_planes"] if cfg["y_method"] == "gauss" else 1                 # planes each side used for the y fit
        if z < r or x < r or z + r + 1 > Nz or x + r + 1 > Nx or y < yh or y > Ny - 1 - yh:
            continue                                                       # edge planes: not enough neighbour planes for the y fit
        res = gauss_xz(F[z - r:z + r + 1, x - r:x + r + 1, y], r)
        if res is None:
            continue
        dx, dz = res
        if cfg["y_method"] == "gauss":
            # y: 1D Gaussian fit across 2*yh+1 planes (brightness averaged 3x3 in x,z per plane), like the x-z fit
            dy = gauss_y(raw[z - 1:z + 2, x - 1:x + 2, y - yh:y + yh + 1].mean(axis=(0, 1)), yh)
            if dy is None:
                continue
        else:
            # y: Gaussian 3-point fit (parabola on the log-compressed amplitude), 3x3 averaged in x,z per plane
            p = raw[z - 1:z + 2, x - 1:x + 2, y - 1:y + 2].mean(axis=(0, 1))
            den = p[0] - 2 * p[1] + p[2]
            dy = float(np.clip(0.5 * (p[0] - p[2]) / den, -0.5, 0.5)) if den < -1e-6 else 0.0
        out.append((f, x + dx, z + dz, y + dy, D[z, x, y]))
    return np.array(out, dtype=np.float64).reshape(-1, 5)


def run_localization(vol_path, grid, cfg, nproc, outdir):
    vol = np.load(vol_path, mmap_mode="r")
    T = vol.shape[0]
    t0 = time.time()
    print(f"[1/5] SVD clutter filter (remove first {cfg['svd_rank']} components) ...", flush=True)
    V, P = svd_projection(vol, cfg["svd_rank"])
    print(f"      done in {time.time() - t0:.0f} s", flush=True)
    print(f"[2/5] localising bubbles in {T} frames with {nproc} processes ...", flush=True)
    res = []
    with mp.Pool(nproc, initializer=_init_worker, initargs=(vol_path, V, P, cfg)) as pool:
        for i, a in enumerate(pool.imap(localize_frame, range(T), chunksize=2)):
            res.append(a)
            if (i + 1) % 25 == 0 or i + 1 == T:
                print(f"      frame {i + 1}/{T}  ({sum(len(r) for r in res)} candidate positions so far)", flush=True)
    L = np.concatenate(res)
    x_mm, y_mm, z_mm = (np.asarray(grid[k]) for k in ("x_mm", "y_mm", "z_mm"))
    pos = np.stack([np.interp(L[:, 1], np.arange(len(x_mm)), x_mm),
                    np.interp(L[:, 3], np.arange(len(y_mm)), y_mm),
                    np.interp(L[:, 2], np.arange(len(z_mm)), z_mm)], 1)
    np.savez(os.path.join(outdir, "locs.npz"), frame=L[:, 0].astype(int), pos_mm=pos, intensity=L[:, 4])
    print(f"      {len(L)} localisations ({len(L) / T:.0f} per frame)", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 3. tracking
# ----------------------------------------------------------------------------------------------------------------
def run_tracking(locs, cfg, T):
    fr, pos, inten = locs["frame"], locs["pos_mm"], locs["intensity"]
    order = np.argsort(fr, kind="stable")
    fr, pos, inten = fr[order], pos[order], inten[order]
    starts = np.searchsorted(fr, np.arange(T + 1))
    active, done = [], []
    gate_free, gate_pred, max_gap = cfg["gate_free_mm"], cfg["gate_pred_mm"], cfg["max_gap"]
    for f in range(T):
        sl = slice(starts[f], starts[f + 1])
        det = pos[sl]
        nd = len(det)
        # retire tracks that have been missing too long
        still = []
        for t in active:
            (still if f - t["last_f"] <= max_gap + 1 else done).append(t)
        active = still
        if nd == 0 or not active:
            for p in det:
                active.append(dict(pts=[p], fs=[f], last_f=f, vel=np.zeros(3)))
            continue
        pred = np.array([t["pts"][-1] + t["vel"] * (f - t["last_f"]) for t in active])
        gate = np.array([(gate_pred if len(t["pts"]) >= 3 else gate_free) * (1 + 0.5 * (f - t["last_f"] - 1)) for t in active])
        d = np.linalg.norm(pred[:, None, :] - det[None, :, :], axis=2)
        cost = np.where(d <= gate[:, None], d, 1e3)
        ri, ci = linear_sum_assignment(cost)
        matched = set()
        for r_, c_ in zip(ri, ci):
            if cost[r_, c_] >= 1e3:
                continue
            t = active[r_]
            gap = f - t["last_f"]
            v_new = (det[c_] - t["pts"][-1]) / gap
            t["vel"] = v_new if len(t["pts"]) == 1 else 0.5 * t["vel"] + 0.5 * v_new
            t["pts"].append(det[c_]); t["fs"].append(f); t["last_f"] = f
            matched.add(c_)
        for c_ in range(nd):
            if c_ not in matched:
                active.append(dict(pts=[det[c_]], fs=[f], last_f=f, vel=np.zeros(3)))
    done += active
    tracks = []
    for t in done:
        if len(t["pts"]) < cfg["min_len"]:
            continue
        fs, p = np.array(t["fs"]), np.array(t["pts"])
        # a real bubble moves smoothly; a chain of unrelated noise detections zig-zags
        resid = np.sqrt(((p - smooth_track(p, 7)) ** 2).sum(1).mean())
        disp = np.linalg.norm(p[-1] - p[0])
        if resid <= cfg["max_resid_mm"] and disp >= cfg["min_disp_mm"]:
            tracks.append((fs, p))
    return tracks


def run_tracking_2d_rules(locs, cfg, T):
    """The tracker of the 2D code, in 3D: Hungarian assignment on  cost = distance(predicted position, detection)
    + (1 - cos(angle between track direction and proposed step)) * MAX_JUMP, a pair is allowed only if the distance is
    <= MAX_JUMP; predicted position = last position + velocity; a track may miss MAX_DROPPED frames; every unassigned
    detection starts a new track; tracks shorter than MIN_TRAJECTORY are discarded. No other filters."""
    fr, pos = locs["frame"], locs["pos_mm"]
    order = np.argsort(fr, kind="stable")
    fr, pos = fr[order], pos[order]
    starts = np.searchsorted(fr, np.arange(T + 1))
    MJ, MAXD, MINL = cfg["gate_free_mm"], cfg["max_gap"], cfg["min_len"]
    act = []                                                                 # dicts: pts, fs, vel, pred, missed
    done = []
    for f in range(T):
        pts = pos[starts[f]:starts[f + 1]]
        nt, nd = len(act), len(pts)
        used_t, used_d = set(), set()
        if nt and nd:
            pred = np.array([t["pred"] for t in act]); last = np.array([t["pts"][-1] for t in act])
            vel = np.array([t["vel"] for t in act])
            # candidate pairs (distance <= MAX_JUMP) from a KD-tree: sparse instead of a dense tracks x detections matrix
            lists = cKDTree(pts).query_ball_point(pred, MJ)
            cnt = np.array([len(l) for l in lists])
            if cnt.sum():
                ri = np.repeat(np.arange(nt), cnt); ci = np.concatenate([np.asarray(l, dtype=int) for l in lists if len(l)])
                cost = np.linalg.norm(pred[ri] - pts[ci], axis=1)
                vn = np.linalg.norm(vel[ri], axis=1)
                prop = pts[ci] - last[ri]
                pn = np.linalg.norm(prop, axis=1) + 1e-9
                cosang = np.einsum("ij,ij->i", vel[ri] / (vn[:, None] + 1e-9), prop / pn[:, None])
                cost = cost + np.where(vn > 0, (1.0 - cosang) * MJ, 0.0)
                # independent groups of tracks and detections (connected components) are solved separately, each a small dense problem
                G = sparse.coo_matrix((np.ones(len(ri)), (ri, nt + ci)), shape=(nt + nd, nt + nd))
                lab = connected_components(G, directed=False)[1][ri]
                order = np.argsort(lab, kind="stable"); lab_s = lab[order]
                cuts = np.flatnonzero(np.diff(lab_s)) + 1
                for g in np.split(order, cuts):
                    ur, ir = np.unique(ri[g], return_inverse=True); uc, ic = np.unique(ci[g], return_inverse=True)
                    M = np.full((len(ur), len(uc)), 1e9); M[ir, ic] = cost[g]
                    a_, b_ = linear_sum_assignment(M)
                    for x_, y_ in zip(a_, b_):
                        if M[x_, y_] < 5e8:
                            t = act[ur[x_]]; c = uc[y_]
                            t["vel"] = (pts[c] - t["pts"][-1]) / (f - t["fs"][-1])
                            t["pts"].append(pts[c]); t["fs"].append(f)
                            t["pred"] = pts[c] + t["vel"]; t["missed"] = 0
                            used_t.add(int(ur[x_])); used_d.add(int(c))
        nxt = []
        for i, t in enumerate(act):
            if i in used_t:
                nxt.append(t)
            elif t["missed"] < MAXD:
                t["missed"] += 1; t["pred"] = t["pred"] + t["vel"]; nxt.append(t)
            else:
                done.append(t)
        for c in range(nd):
            if c not in used_d:
                nxt.append(dict(pts=[pts[c]], fs=[f], vel=np.zeros(3), pred=pts[c].copy(), missed=0))
        act = nxt
    done += act
    return [(np.array(t["fs"]), np.array(t["pts"])) for t in done if len(t["pts"]) >= MINL]


def smooth_track(p, win):
    n = len(p)
    w = min(win, n if n % 2 else n - 1)
    if w < 5:
        return p
    return savgol_filter(p, w, 2, axis=0, mode="interp")


# ----------------------------------------------------------------------------------------------------------------
# 4. density, vessel surface, STL
# ----------------------------------------------------------------------------------------------------------------
def build_density(tracks, grid, cfg):
    """3D density. 'unique' (as in the 2D code): every track adds 1 to each voxel it passes through, so slow bubbles
    do not count more than fast ones. 'length': every track step adds weight in proportion to the path length."""
    vox = cfg["voxel_mm"]
    lo = np.array([grid["x_mm"][0], grid["y_mm"][0], grid["z_mm"][0]]) - 0.2
    hi = np.array([grid["x_mm"][-1], grid["y_mm"][-1], grid["z_mm"][-1]]) + 0.2
    shape = np.ceil((hi - lo) / vox).astype(int) + 1
    H = np.zeros(shape, np.float32)
    for fs, p in tracks:
        ps = smooth_track(p, cfg["smooth_win"])
        q_all, w_all = [], []
        for a, b in zip(ps[:-1], ps[1:]):
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / (vox / 2))))
            q_all.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None]); w_all.append(np.full(n, 1.0 / n))
        if not q_all:
            continue
        q = np.concatenate(q_all); w = np.concatenate(w_all)
        idx = np.round((q - lo) / vox).astype(int)
        ok = np.all((idx >= 0) & (idx < shape), 1)
        if cfg.get("density", "length") == "unique":
            u = np.unique(idx[ok], axis=0)
            H[tuple(u.T)] += 1.0
        else:
            np.add.at(H, tuple(idx[ok].T), w[ok])
    return H, lo


def otsu(v, nbins=256):
    h, e = np.histogram(v, bins=nbins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def taubin_smooth(verts, faces, iters=15, lam=0.5, mu=-0.53):
    """Volume-preserving mesh smoothing (removes the voxel staircase without shrinking the tube)."""
    n = len(verts)
    ed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sparse.coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    W = sparse.diags(1.0 / np.maximum(deg, 1)) @ A
    v = verts.copy()
    for _ in range(iters):
        v += lam * (W @ v - v)
        v += mu * (W @ v - v)
    return v


def mesh_quality(verts, faces):
    ed = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(ed, axis=0, return_counts=True)
    n = len(verts)
    A = sparse.coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), shape=(n, n))
    ncomp = connected_components(A, directed=False)[0]
    t = verts[faces]
    vol = np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
    return dict(triangles=int(len(faces)), components=int(ncomp), open_edges=int((cnt == 1).sum()),
                non_manifold_edges=int((cnt > 2).sum()), enclosed_volume_mm3=float(vol))


def join_pieces(mask, vox, max_gap_mm, radius_vox=2):
    """If the vessel mask is in several pieces (typically the branches at a junction where the density thins out),
    connect each piece to the nearest one with a short tube, as long as the gap is below max_gap_mm.
    Returns the new mask and the list of gaps that were bridged (mm)."""
    lab, n = ndi.label(mask)                       # 6-connectivity: pieces that only touch at an edge or corner count as separate
    if n <= 1 or max_gap_mm <= 0:                  # (the smoothed surface would cut such a thin contact into two meshes)
        return mask, []
    sizes = np.bincount(lab.ravel())[1:]
    joined = {int(np.argmax(sizes)) + 1}
    gaps = []
    out = mask.copy()
    while len(joined) < n:
        J = np.argwhere(np.isin(lab, list(joined)))
        tree = cKDTree(J)
        best = None
        for c in range(1, n + 1):
            if c in joined:
                continue
            P = np.argwhere(lab == c)
            d, i = tree.query(P)
            k = int(np.argmin(d))
            if best is None or d[k] < best[0]:
                best = (d[k], c, P[k], J[i[k]])
        d, c, p, q = best
        if d * vox > max_gap_mm:
            break
        t = np.linspace(0, 1, int(np.ceil(d)) + 2)[:, None]
        line = np.zeros_like(mask)
        line[tuple(np.round(p + (q - p) * t).astype(int).T)] = True
        out |= ndi.binary_dilation(line, structure=np.ones((3, 3, 3)), iterations=radius_vox)
        joined.add(c); gaps.append(float(d * vox))
    return out, gaps


def surface_from_density(H, lo, cfg):
    """Smooth the track density, keep voxels brighter than a fraction of the LOCAL ridge value (so thin and busy
    branches get the same relative boundary), close small gaps (junctions), drop short stray pieces,
    marching cubes, smooth."""
    from skimage.measure import marching_cubes
    vox = cfg["voxel_mm"]
    S = ndi.gaussian_filter(H, cfg["dens_sigma_vox"])
    ridge = ndi.maximum_filter(S, size=cfg["ridge_win_vox"])
    floor = cfg["abs_frac"] * np.percentile(S[S > 0], 99.5)               # ignore the faint background
    mask = (S > cfg["ridge_frac"] * ridge) & (S > floor)
    if cfg["close_vox"] > 0:
        mask = ndi.binary_closing(mask, structure=np.ones((3, 3, 3)), iterations=cfg["close_vox"])
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3)))
    keep = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if max(s_.stop - s_.start for s_ in sl) * vox >= cfg["min_extent_mm"]:
            keep[i] = True
    if cfg["bridge_vox"] > 0 and keep.any():
        # a short piece right next to a kept piece is a branch end cut off at the junction: keep it, and join them
        near = ndi.binary_dilation(keep[lab], structure=np.ones((3, 3, 3)), iterations=cfg["bridge_vox"])
        for i in np.unique(lab[near & (lab > 0)]):
            keep[i] = True
        kept = keep[lab]
        mask = ndi.binary_closing(kept, structure=np.ones((3, 3, 3)), iterations=cfg["bridge_vox"], border_value=0) | kept
    else:
        mask = keep[lab]
    Sm = ndi.gaussian_filter(mask.astype(np.float32), 0.8)
    # work on the shape the mesh is really made from (smoothed mask > 0.5): drop tiny fragments, join separate pieces
    eff = Sm > 0.5
    lab, n = ndi.label(eff)
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if max(s_.stop - s_.start for s_ in sl) * vox < cfg.get("min_piece_mm", 1.0):
            mask &= ~ndi.binary_dilation(lab == i, iterations=2)
    eff, gaps = join_pieces(ndi.gaussian_filter(mask.astype(np.float32), 0.8) > 0.5, vox, cfg.get("join_mm", 0.0))
    cfg["_join_gaps"] = gaps
    if gaps:
        mask = mask | eff
    Sm = ndi.gaussian_filter(mask.astype(np.float32), 0.8)
    verts, faces, _, _ = marching_cubes(np.pad(Sm, 1), 0.5, spacing=(vox,) * 3)
    faces = faces[:, ::-1].copy()                                           # outward normals (see step 1)
    if cfg["mesh_smooth_iters"] > 0:
        verts = taubin_smooth(verts, faces, cfg["mesh_smooth_iters"])
    verts = verts + lo - vox                                                # padded by 1 voxel
    return verts, faces, Sm > 0.5, cfg["ridge_frac"], S


def write_stl(path, verts_mm, faces):
    from stl import mesh as stlmesh
    m = stlmesh.Mesh(np.zeros(len(faces), dtype=stlmesh.Mesh.dtype))
    m.vectors[:] = verts_mm[faces] * 1e-3                                  # metres, like gt_vessel.stl
    m.save(path)


# ----------------------------------------------------------------------------------------------------------------
# 5. scoring
# ----------------------------------------------------------------------------------------------------------------
def sample_surface(vectors_mm, n, rng):
    a, b, c = vectors_mm[:, 0], vectors_mm[:, 1], vectors_mm[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(area), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])


def _associate(P, Q, cfg, mode):
    """One-to-one matching of detections P to true bubbles Q (Hungarian). Returns (rows, cols, diffs) of the valid pairs.
    mode 'xyz' : the 2D rule extended to 3D - Euclidean distance in x, y, z <= match radius (default 0.106 mm)
    mode 'xz'  : the original 2D rule - Euclidean distance in x-z only (y ignored); optional, for comparison"""
    d = P[:, None, :] - Q[None, :, :]
    dxz = np.hypot(d[..., 0], d[..., 2])
    nd = (dxz if mode == "xz" else np.sqrt(dxz ** 2 + d[..., 1] ** 2)) / cfg["tol_xz_mm"]
    ri, ci = linear_sum_assignment(np.where(nd <= 1, nd, 1e3))
    ok = nd[ri, ci] <= 1
    return ri[ok], ci[ok], d[ri[ok], ci[ok]]


def score_localisation(locs, gt_csv, grid, T, cfg, fov, mode="xz"):
    """Same definitions as the 2D report: per frame TP = matched pairs, FP = detections - TP, FN = true bubbles - TP;
    precision = TP/(TP+FP), recall = TP/(TP+FN), AED = mean distance of the matched pairs."""
    G = np.loadtxt(gt_csv, delimiter=",", skiprows=1)
    gf, gp = G[:, 0].astype(int), G[:, 2:5] * 1e3
    inside = np.all((gp >= fov[0]) & (gp <= fov[1]), 1) & (gf < T)          # only the frames that were processed
    gf, gp = gf[inside], gp[inside]
    fr, pos = locs["frame"], locs["pos_mm"]
    tp = 0; n_det = 0; n_gt = len(gp); errs = []
    for f in range(T):
        P = pos[fr == f]; Q = gp[gf == f]
        P = P[np.all((P >= fov[0]) & (P <= fov[1]), 1)]
        n_det += len(P)
        if len(P) == 0 or len(Q) == 0:
            continue
        _, _, dd = _associate(P, Q, cfg, mode)
        tp += len(dd); errs.extend(dd)
    errs = np.array(errs).reshape(-1, 3)
    fp, fn = n_det - tp, n_gt - tp
    return dict(mode=mode, gt_bubbles_in_fov=int(n_gt), detections_in_fov=int(n_det), tp=int(tp), fp=int(fp), fn=int(fn),
                recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1), jaccard=tp / max(tp + fp + fn, 1),
                rmse_x_um=float(np.sqrt((errs[:, 0] ** 2).mean()) * 1e3) if tp else None,
                rmse_y_um=float(np.sqrt((errs[:, 1] ** 2).mean()) * 1e3) if tp else None,
                rmse_z_um=float(np.sqrt((errs[:, 2] ** 2).mean()) * 1e3) if tp else None,
                aed_xz_um=float(np.hypot(errs[:, 0], errs[:, 2]).mean() * 1e3) if tp else None,
                aed_3d_um=float(np.linalg.norm(errs, axis=1).mean() * 1e3) if tp else None,
                match_radius_mm=cfg["tol_xz_mm"])


def match_detections(locs, G, T, cfg, fov, mode="xz"):
    """Ground-truth bubble id of every detection (-1 = no match), by the same matching as score_localisation."""
    gf, gb, gp = G[:, 0].astype(int), G[:, 1].astype(int), G[:, 2:5] * 1e3
    fr, pos = locs["frame"], locs["pos_mm"]
    gid = -np.ones(len(fr), int)
    for f in range(T):
        ip = np.where(fr == f)[0]; ig = np.where(gf == f)[0]
        if len(ip) == 0 or len(ig) == 0:
            continue
        ri, ci, _ = _associate(pos[ip], gp[ig], cfg, mode)
        gid[ip[ri]] = gb[ig[ci]]
    return gid


def score_tracking(tracks, L, G, T, cfg, fov, frame_rate, mode="xz"):
    """Link-level tracking statistics, defined as in the 2D code: a link joins two consecutive-frame points of one track.
    TP = both points belong to the same true bubble; FP = they belong to two different true bubbles;
    FN = a true consecutive pair that was localised at both ends but not linked correctly.
    J-map = TP path length / (TP + FP + FN path length). Velocity error = |v_est - v_true| of the TP links.
    mode 'xz' measures distances and velocities in the x-z plane only (as in 2D), 'xyz' in 3D.
    'strict' precision also counts links that touch a false detection (these are ignored in the 2D definition)."""
    gid = match_detections(L, G, T, cfg, fov, mode)
    key = {(int(f), *np.round(p, 9)): i for i, (f, p) in enumerate(zip(L["frame"], L["pos_mm"]))}
    gf, gb, gp = G[:, 0].astype(int), G[:, 1].astype(int), G[:, 2:5] * 1e3
    gt_at = {(b, f): p for f, b, p in zip(gf, gb, gp)}
    sel = [0, 2] if mode == "xz" else [0, 1, 2]
    dt = 1.0 / frame_rate
    tp = fp = fn = fp_strict = 0; tp_d = fp_d = fn_d = 0.0
    matched_pairs = set(); verr = []
    for fs, p in tracks:
        ids = []
        for f, q in zip(fs, p):
            j = key.get((int(f), *np.round(q, 9)))
            ids.append(gid[j] if j is not None else -1)
        for k in range(len(fs) - 1):
            if fs[k + 1] != fs[k] + 1:
                continue
            a_, b_ = ids[k], ids[k + 1]
            step = np.linalg.norm((p[k + 1] - p[k])[sel])
            if a_ >= 0 and b_ >= 0:
                if a_ == b_:
                    tp += 1; tp_d += step; matched_pairs.add((a_, int(fs[k])))
                    q0, q1 = gt_at.get((a_, int(fs[k]))), gt_at.get((a_, int(fs[k + 1])))
                    if q0 is not None and q1 is not None:
                        verr.append(np.linalg.norm(((p[k + 1] - p[k]) - (q1 - q0))[sel]) / dt)
                else:
                    fp += 1; fp_d += step
            else:
                fp_strict += 1
    loc_nodes = set(zip(gid[gid >= 0].tolist(), L["frame"][gid >= 0].tolist()))
    for (b, f), q0 in gt_at.items():
        q1 = gt_at.get((b, f + 1))
        if q1 is not None and (b, f) in loc_nodes and (b, f + 1) in loc_nodes and (b, f) not in matched_pairs:
            fn += 1; fn_d += np.linalg.norm((q1 - q0)[sel])
    verr = np.array(verr)
    return dict(mode=mode, links_tp=tp, links_fp=fp, links_fn=fn, links_touching_false_detection=fp_strict,
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), precision_strict=tp / max(tp + fp + fp_strict, 1),
                j_map=tp_d / max(tp_d + fp_d + fn_d, 1e-9),
                vel_mae_mm_s=float(verr.mean()) if len(verr) else None,
                vel_rmse_mm_s=float(np.sqrt((verr ** 2).mean())) if len(verr) else None)


def score_centreline(tracks, gt_edges_csv, fov, cover_tol_mm=0.2):
    """Independent of the vessel-boundary threshold: track points vs the true centreline, and centreline coverage."""
    E = np.loadtxt(gt_edges_csv, delimiter=",", skiprows=1)
    pts = []
    for e in E:
        a, b = e[1:4] * 1e3, e[4:7] * 1e3
        n = max(2, int(np.linalg.norm(b - a) / 0.02))
        pts.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    C = np.concatenate(pts)
    C = C[np.all((C >= fov[0]) & (C <= fov[1]), 1)]
    P = np.concatenate([smooth_track(t[1], 9) for t in tracks])
    P = P[np.all((P >= fov[0]) & (P <= fov[1]), 1)]
    d = cKDTree(C).query(P)[0] * 1e3
    cov = (cKDTree(P).query(C)[0] <= cover_tol_mm).mean()
    return dict(track_to_centreline_median_um=float(np.median(d)), track_to_centreline_p95_um=float(np.percentile(d, 95)),
                track_points_within_0p2mm=float((d <= 200).mean()), centreline_covered=float(cov),
                centreline_length_mm=float(len(C) * 0.02))


def score_mesh(pred_vec_mm, gt_stl, gt_mask_npz, mask, lo, cfg, fov, seed=0):
    from stl import mesh as stlmesh
    rng = np.random.default_rng(seed)
    gvec = stlmesh.Mesh.from_file(gt_stl).vectors.astype(np.float64) * 1e3
    gs, ps = sample_surface(gvec, 200000, rng), sample_surface(pred_vec_mm, 200000, rng)
    gs = gs[np.all((gs >= fov[0]) & (gs <= fov[1]), 1)]
    ps = ps[np.all((ps >= fov[0]) & (ps <= fov[1]), 1)]
    d_pg = cKDTree(gs).query(ps)[0] * 1e3                                   # um, predicted -> GT
    d_gp = cKDTree(ps).query(gs)[0] * 1e3                                   # um, GT -> predicted
    # voxel overlap inside the FOV box
    M = np.load(gt_mask_npz); gm, glo, gh = M["mask"], M["origin"] * 1e3, float(M["voxel"]) * 1e3
    vox = cfg["voxel_mm"]
    ax = [np.arange(fov[0][i], fov[1][i], vox) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    pts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    gi = np.round((pts - glo) / gh).astype(int)
    ok = np.all((gi >= 0) & (gi < gm.shape), 1)
    g_in = np.zeros(len(pts), bool); g_in[ok] = gm[tuple(gi[ok].T)]
    pi = np.round((pts - lo) / vox).astype(int)
    ok = np.all((pi >= 0) & (pi < mask.shape), 1)
    p_in = np.zeros(len(pts), bool); p_in[ok] = mask[tuple(pi[ok].T)]
    inter = (g_in & p_in).sum()
    return dict(pred_to_gt_mean_um=float(d_pg.mean()), pred_to_gt_median_um=float(np.median(d_pg)),
                pred_to_gt_p95_um=float(np.percentile(d_pg, 95)),
                gt_to_pred_mean_um=float(d_gp.mean()), gt_to_pred_median_um=float(np.median(d_gp)),
                gt_to_pred_p95_um=float(np.percentile(d_gp, 95)),
                dice=float(2 * inter / max(g_in.sum() + p_in.sum(), 1)), iou=float(inter / max((g_in | p_in).sum(), 1)),
                gt_volume_mm3=float(g_in.sum() * vox ** 3), pred_volume_mm3=float(p_in.sum() * vox ** 3))


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vol", required=True, help="folder with vol_px.npy and grid.json")
    ap.add_argument("--gt", default=None, help="folder with gt_tracks.csv, gt_vessel.stl, gt_vessel_mask.npz (step 1 output)")
    ap.add_argument("--out", default="ulm3d_out")
    ap.add_argument("--frames", type=int, default=None, help="use only the first N frames (quick test)")
    ap.add_argument("--nproc", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--redo", choices=["locs", "tracks", "vessel"], default=None)
    # localisation
    ap.add_argument("--preset", choices=["tuned", "2d"], default="tuned",
                    help="'2d' = copy the steps and settings of the 2D code (threshold mean+2*std on the unsmoothed filtered frame, 5x5 maxima, "
                         "2D Gaussian fit on patch 3, the 2D tracker with a 10 px = 0.39 mm jump limit, 1 dropped frame, min trajectory 3, one count "
                         "per track and voxel). 'tuned' = settings tuned for the noisier 3D volumes")
    ap.add_argument("--density", choices=["length", "unique"], default=None, help="how tracks are accumulated into the density (default depends on preset)")
    ap.add_argument("--svd-rank", type=int, default=2)
    ap.add_argument("--k-sigma", type=float, default=6.0, help="detection threshold = frame mean + k * std of the smoothed frame; higher = fewer false detections")
    ap.add_argument("--det-sigma", type=float, nargs=3, default=[1.5, 1.0, 0.7], help="gaussian smoothing for detection (z x y), voxels")
    ap.add_argument("--nms", type=int, nargs=3, default=[7, 7, 3])
    ap.add_argument("--patch-r", type=int, default=3)
    ap.add_argument("--y-method", choices=["parab3", "gauss"], default="parab3",
                    help="y position: 'parab3' = 3-plane parabola on the log amplitude; 'gauss' = 1D Gaussian curve fit across 2*--y-half-planes+1 planes")
    ap.add_argument("--y-half-planes", type=int, default=2, help="planes on each side used by --y-method gauss (2 = 5 planes; the outer planes are then skipped)")
    # tracking
    ap.add_argument("--gate-free-mm", type=float, default=1.2)
    ap.add_argument("--gate-pred-mm", type=float, default=0.5)
    ap.add_argument("--max-gap", type=int, default=4)
    ap.add_argument("--min-len", type=int, default=8)
    ap.add_argument("--max-resid-mm", type=float, default=0.25, help="reject tracks that zig-zag more than this (rms, mm)")
    ap.add_argument("--min-disp-mm", type=float, default=0.8, help="a track must travel at least this far (start to end)")
    ap.add_argument("--smooth-win", type=int, default=9)
    # vessel
    ap.add_argument("--voxel-mm", type=float, default=0.05)
    ap.add_argument("--dens-sigma-vox", type=float, default=2.0, help="smoothing of the track density, in voxels")
    ap.add_argument("--ridge-frac", type=float, default=0.7, help="vessel boundary = this fraction of the local density ridge (0.5 = half maximum)")
    ap.add_argument("--ridge-win-vox", type=int, default=5, help="size of the neighbourhood that defines the local density ridge")
    ap.add_argument("--abs-frac", type=float, default=0.1, help="ignore density below this fraction of the 99.5th percentile")
    ap.add_argument("--min-extent-mm", type=float, default=2.0, help="drop separate pieces shorter than this")
    ap.add_argument("--bridge-vox", type=int, default=4, help="join pieces closer than about 2x this many voxels (branches at a junction)")
    ap.add_argument("--join-mm", type=float, default=1.0, help="connect separate vessel pieces closer than this (mm) with a short tube")
    ap.add_argument("--close-vox", type=int, default=2, help="close gaps up to about this many voxels (joins the branches at a junction)")
    ap.add_argument("--mesh-smooth-iters", type=int, default=15, help="Taubin smoothing iterations of the final mesh (0 = off)")
    # scoring
    ap.add_argument("--match-radius-mm", dest="tol_xz_mm", type=float, default=0.106,
                    help="a detection is correct if it is within this 3D distance of a true bubble (0.106 mm as in the 2D code)")
    ap.add_argument("--also-2d-style", action="store_true", help="also print the original x-z-only (y ignored) statistics")
    ap.add_argument("--fov-margin-mm", type=float, default=0.5)
    pre, _ = ap.parse_known_args()
    if pre.preset == "2d":                       # the 2D code's settings are the defaults; any option you give explicitly still wins
        ap.set_defaults(k_sigma=2.0, det_sigma=[0.0, 0.0, 0.0], nms=[5, 5, 3],
                        gate_free_mm=10 * 0.039139, max_gap=1, min_len=3,                # MAX_JUMP 10 px, MAX_DROPPED 1, MIN_TRAJECTORY 3
                        max_resid_mm=1e9, min_disp_mm=0.0, smooth_win=1, density="unique")  # no extra track filters, no track smoothing
    a = ap.parse_args()
    a.density = a.density or "unique"
    os.makedirs(a.out, exist_ok=True)
    cfg = dict(xz_method="gaussian", y_method=a.y_method, y_half_planes=a.y_half_planes, tracker=a.preset if a.preset == "2d" else "tuned", density=a.density, svd_rank=a.svd_rank, k_sigma=a.k_sigma, det_sigma=a.det_sigma, nms_size=tuple(a.nms), patch_r=a.patch_r,
               gate_free_mm=a.gate_free_mm, gate_pred_mm=a.gate_pred_mm, max_gap=a.max_gap, min_len=a.min_len, max_resid_mm=a.max_resid_mm, min_disp_mm=a.min_disp_mm,
               smooth_win=a.smooth_win, voxel_mm=a.voxel_mm, dens_sigma_vox=a.dens_sigma_vox, ridge_frac=a.ridge_frac,
               ridge_win_vox=a.ridge_win_vox, close_vox=a.close_vox, bridge_vox=a.bridge_vox, join_mm=a.join_mm, mesh_smooth_iters=a.mesh_smooth_iters, abs_frac=a.abs_frac, min_extent_mm=a.min_extent_mm, tol_xz_mm=a.tol_xz_mm)
    vol_path = os.path.join(a.vol, "vol_px.npy")
    grid = json.load(open(os.path.join(a.vol, "grid.json")))
    vol_shape = np.load(vol_path, mmap_mode="r").shape
    T = min(vol_shape[0], a.frames) if a.frames else vol_shape[0]
    f_locs, f_tracks = (os.path.join(a.out, n) for n in ("locs.npz", "tracks.npz"))
    stages = ["locs", "tracks", "vessel"]
    redo = stages.index(a.redo) if a.redo else 99
    print(f"volume {vol_shape}, using {T} frames, {grid['frame_rate_hz']} Hz", flush=True)

    if redo <= 0 or not os.path.exists(f_locs):
        if a.frames and a.frames < vol_shape[0]:
            vp = os.path.join(a.out, "_subset_vol.npy")                    # small test run: cut the first N frames
            np.save(vp, np.asarray(np.load(vol_path, mmap_mode="r")[:T]))
        else:
            vp = vol_path
        run_localization(vp, grid, cfg, a.nproc, a.out)
    L = dict(np.load(f_locs))

    if redo <= 1 or not os.path.exists(f_tracks):
        print("[3/5] tracking ...", flush=True)
        tracks = (run_tracking_2d_rules if cfg["tracker"] == "2d" else run_tracking)(L, cfg, T)
        lens = np.array([len(t[0]) for t in tracks])
        print(f"      {len(tracks)} tracks (min length {cfg['min_len']}), median length {np.median(lens):.0f} frames, "
              f"{lens.sum()} points of {len(L['frame'])} localisations", flush=True)
        np.savez(f_tracks, n=len(tracks), **{f"f{i}": t[0] for i, t in enumerate(tracks)}, **{f"p{i}": t[1] for i, t in enumerate(tracks)})
    Z = np.load(f_tracks)
    tracks = [(Z[f"f{i}"], Z[f"p{i}"]) for i in range(int(Z["n"]))]

    print("[4/5] density and vessel surface ...", flush=True)
    H, lo = build_density(tracks, grid, cfg)
    verts, faces, mask, level, S = surface_from_density(H, lo, cfg)
    np.save(os.path.join(a.out, "density.npy"), H)
    write_stl(os.path.join(a.out, "vessel.stl"), verts, faces)
    print(f"      vessel boundary at {level:.2f} x local density ridge; mesh: {len(faces)} triangles -> {a.out}/vessel.stl", flush=True)

    if cfg.get("_join_gaps"):
        print(f"      joined {len(cfg['_join_gaps'])} separate piece(s) of the vessel across gaps of "
              + ", ".join(f"{g_:.2f}" for g_ in cfg["_join_gaps"]) + " mm", flush=True)
    q = mesh_quality(verts, faces)
    print(f"      mesh check: {q['components']} piece(s), {q['open_edges']} open edges, {q['non_manifold_edges']} non-manifold edges, "
          f"enclosed volume {q['enclosed_volume_mm3']:.3f} mm3", flush=True)
    metrics = dict(config={k_: v_ for k_, v_ in cfg.items() if not k_.startswith('_')}, n_tracks=len(tracks), n_localisations=int(len(L["frame"])), mesh_quality=q)
    if a.gt:
        print("[5/5] scoring against the ground truth ...", flush=True)
        m = a.fov_margin_mm
        fov = np.array([[grid["x_mm"][0] + m, grid["y_mm"][0], grid["z_mm"][0] + m],
                        [grid["x_mm"][-1] - m, grid["y_mm"][-1], grid["z_mm"][-1] - m]])
        Gt = np.loadtxt(os.path.join(a.gt, "gt_tracks.csv"), delimiter=",", skiprows=1)
        gt_in = Gt[(Gt[:, 0] < T)]
        gtc = os.path.join(a.gt, "gt_tracks.csv")
        TP = dict(frame=np.concatenate([t[0] for t in tracks]), pos_mm=np.concatenate([t[1] for t in tracks]))
        cl_m = score_centreline(tracks, os.path.join(a.gt, "gt_edges.csv"), fov)
        mesh_m = score_mesh(verts[faces], os.path.join(a.gt, "gt_vessel.stl"), os.path.join(a.gt, "gt_vessel_mask.npz"), mask, lo, cfg, fov)
        by_mode = {}
        modes = ("xyz", "xz") if a.also_2d_style else ("xyz",)
        for mode in modes:
            by_mode[mode] = dict(
                localisation=score_localisation(L, gtc, grid, T, cfg, fov, mode),
                localisation_track_points=score_localisation(TP, gtc, grid, T, cfg, fov, mode),
                tracking_links=score_tracking(tracks, L, gt_in, T, cfg, fov, grid["frame_rate_hz"], mode))
        metrics.update(by_mode=by_mode, centreline=cl_m, mesh=mesh_m, fov_mm=fov.tolist())
        titles = {"xz": "FOR COMPARISON, 2D rule on x-z only (y ignored): a detection counts if it is within %.3f mm of a true bubble in x-z" % cfg["tol_xz_mm"],
                  "xyz": "2D RULES EXTENDED TO 3D: a detection counts if it is within %.3f mm of a true bubble in 3D (x, y, z)" % cfg["tol_xz_mm"]}
        for mode in modes:
            lm, pm, tl = (by_mode[mode][k] for k in ("localisation", "localisation_track_points", "tracking_links"))
            print(f"\n  ===== {titles[mode]} =====")
            print(f"  Localisation, all detections (before tracking): GT bubbles {lm['gt_bubbles_in_fov']}, detections {lm['detections_in_fov']}")
            print(f"    precision {lm['precision']*100:.1f}%  recall {lm['recall']*100:.1f}%  Jaccard {lm['jaccard']*100:.1f}%   (TP {lm['tp']}, FP {lm['fp']}, FN {lm['fn']})")
            print(f"    average error distance (AED): {lm['aed_xz_um']:.0f} um in x-z" + (f", {lm['aed_3d_um']:.0f} um in 3D" if mode == "xyz" else "")
                  + f";  RMSE x {lm['rmse_x_um']:.0f}, y {lm['rmse_y_um']:.0f}, z {lm['rmse_z_um']:.0f} um")
            print(f"  Localisation of the points kept by tracking (these build the vessel): {pm['detections_in_fov']} points")
            print(f"    precision {pm['precision']*100:.1f}%  recall {pm['recall']*100:.1f}%")
            print(f"  Tracking (links between consecutive frames):")
            print(f"    link precision {tl['precision']*100:.1f}%  link recall {tl['recall']*100:.1f}%  J-map {tl['j_map']*100:.1f}%   (TP {tl['links_tp']}, FP {tl['links_fp']}, FN {tl['links_fn']})")
            print(f"    strict link precision {tl['precision_strict']*100:.1f}%  (also counts {tl['links_touching_false_detection']} links that touch a false detection)")
            if tl["vel_rmse_mm_s"] is not None:
                print(f"    velocity error ({'x-z' if mode == 'xz' else '3D'}): MAE {tl['vel_mae_mm_s']:.1f} mm/s, RMSE {tl['vel_rmse_mm_s']:.1f} mm/s")
        print("\n  TRACKS vs TRUE CENTRELINE (does not depend on the vessel-boundary threshold)")
        print(f"    track points: median distance {cl_m['track_to_centreline_median_um']:.0f} um, 95% {cl_m['track_to_centreline_p95_um']:.0f} um, "
              f"{cl_m['track_points_within_0p2mm']*100:.0f}% within 0.2 mm")
        print(f"    centreline covered by tracks (within 0.2 mm): {cl_m['centreline_covered']*100:.0f}% of {cl_m['centreline_length_mm']:.0f} mm")
        print("\n  VESSEL MESH vs GROUND TRUTH (inside the field of view)")
        print(f"    predicted -> GT surface distance: mean {mesh_m['pred_to_gt_mean_um']:.0f} um, median {mesh_m['pred_to_gt_median_um']:.0f}, 95% {mesh_m['pred_to_gt_p95_um']:.0f}")
        print(f"    GT -> predicted surface distance: mean {mesh_m['gt_to_pred_mean_um']:.0f} um, median {mesh_m['gt_to_pred_median_um']:.0f}, 95% {mesh_m['gt_to_pred_p95_um']:.0f}")
        print(f"    volume overlap: Dice {mesh_m['dice']:.3f}, IoU {mesh_m['iou']:.3f}  (GT {mesh_m['gt_volume_mm3']:.3f} mm3, predicted {mesh_m['pred_volume_mm3']:.3f} mm3)")
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1, default=float)

    # overview picture
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ext = [lo[0], lo[0] + H.shape[0] * cfg["voxel_mm"]], [lo[1], lo[1] + H.shape[1] * cfg["voxel_mm"]], [lo[2], lo[2] + H.shape[2] * cfg["voxel_mm"]]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    Hs = ndi.gaussian_filter(H, 1.0)
    for k, (axes, nm) in enumerate([((0, 2), "x-z (depth view)"), ((0, 1), "x-y (top view)"), ((1, 2), "y-z (side view)")]):
        sumax = tuple(i for i in range(3) if i not in axes)
        img = Hs.sum(axis=sumax)
        if axes[0] > axes[1]:
            img = img.T
        e = [ext[axes[0]][0], ext[axes[0]][1], ext[axes[1]][1], ext[axes[1]][0]]
        ax[k].imshow(img.T, extent=e, cmap="gray", aspect="equal", vmax=np.percentile(img, 99.5))
        ax[k].set_title("track density, " + nm); ax[k].set_xlabel("xyz"[axes[0]] + " [mm]"); ax[k].set_ylabel("xyz"[axes[1]] + " [mm]")
        proj = verts[:, list(axes)]
        ax[k].plot(proj[::40, 0], proj[::40, 1], ",", color="tab:red", alpha=0.4)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "overview.png"), dpi=100)
    print(f"\nfiles in {a.out}: vessel.stl (metres), density.npy, tracks.npz, locs.npz, metrics.json, overview.png")


if __name__ == "__main__":
    main()
