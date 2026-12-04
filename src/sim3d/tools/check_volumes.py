import sys, json, numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
vd = sys.argv[1]; gt = sys.argv[2]
V = np.load(f"{vd}/vol_px.npy", mmap_mode="r"); g = json.load(open(f"{vd}/grid.json"))
x, y, z = (np.array(g[k]) * 1e-3 for k in ("x_mm", "y_mm", "z_mm"))
T = np.loadtxt(gt, delimiter=",", skiprows=1); f_all = T[:, 0].astype(int)
print("shape (frame,z,x,y):", V.shape, V.dtype, " disk %.2f GB" % (V.size * 2 / 1e9))
s = np.asarray(V[::50]).astype(np.float32)
print("value range %.1f..%.1f, NaN: %d, mean %.1f, fraction==0 %.3f, fraction>=255 %.5f" % (s.min(), s.max(), np.isnan(s).sum(), s.mean(), (s == 0).mean(), (s >= 255).mean()))
dx, dy = x[1] - x[0], y[1] - y[0]
errs = []; tp = fp = fn = 0; ydiff_b = []
for f in range(0, V.shape[0], 10):
    vol = np.asarray(V[f]).astype(np.float32)               # (z,x,y)
    m = f_all == f; gp = T[m, 2:5]                           # x,y,z
    inside = (gp[:, 0] > x[3]) & (gp[:, 0] < x[-4]) & (gp[:, 2] > z[3]) & (gp[:, 2] < z[-4]) & (np.abs(gp[:, 1]) < y[-2])
    gp = gp[inside]
    mx = (vol == maximum_filter(vol, size=(7, 7, 3))) & (vol > 100)
    zi, xi, yi = np.nonzero(mx)
    det = np.column_stack([x[xi], y[yi], z[zi]])
    if len(det) == 0: fn += len(gp); continue
    # parabolic sub-sample refinement across y (log-compressed gaussian PSF is exactly quadratic in y)
    yref = y[yi].copy()
    ok = (yi > 0) & (yi < len(y) - 1)
    a_, b_, c_ = vol[zi[ok], xi[ok], yi[ok] - 1], vol[zi[ok], xi[ok], yi[ok]], vol[zi[ok], xi[ok], yi[ok] + 1]
    den = (a_ - 2 * b_ + c_); den[den == 0] = -1e-6
    yref[ok] = y[yi[ok]] + 0.5 * (a_ - c_) / den * dy
    tree = cKDTree(det * [1, 1, 1]); used = set()
    d, j = tree.query(gp, distance_upper_bound=0.35e-3)
    matched = np.isfinite(d)
    # unique assignment (greedy by distance)
    for gi in np.argsort(d):
        if not matched[gi]: break
        if j[gi] in used: matched[gi] = False; continue
        used.add(j[gi])
    tp += matched.sum(); fn += (~matched).sum(); fp += len(det) - matched.sum()
    for gi in np.where(matched)[0]:
        e = det[j[gi]] - gp[gi]; errs.append([e[0], e[1], e[2], yref[j[gi]] - gp[gi, 1]])
errs = np.abs(np.array(errs)) * 1e6
print("\nCRUDE 3D PEAK FINDING (threshold px>100, 3D maxima, 0.35 mm match radius) on every 10th frame")
print("  recall %.3f  precision %.3f   (GT bubbles found / detections that are real)" % (tp / (tp + fn), tp / (tp + fp)))
print("  median |error| um:  x %.0f  z %.0f  y(argmax of planes) %.0f  y(parabola across planes) %.0f" % tuple(np.median(errs[:, [0, 2, 1, 3]], 0)))
print("  p90    |error| um:  x %.0f  z %.0f  y(argmax of planes) %.0f  y(parabola across planes) %.0f" % tuple(np.percentile(errs[:, [0, 2, 1, 3]], 90, axis=0)))
