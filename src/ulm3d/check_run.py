"""Sanity checks that the 3D pipeline really ran and the fast SVD matches the full SVD.
Usage:  python check_run.py VOL_DIR OUT_DIR        e.g.  python check_run.py vols_buff out_gauss
Needs only numpy."""
import sys, os, time, json
import numpy as np

vol_dir, out = sys.argv[1], sys.argv[2]
vol = np.load(os.path.join(vol_dir, "vol_px.npy"), mmap_mode="r")
print("1) INPUT  vol_px.npy shape (frame, z, x, y):", vol.shape, vol.dtype)
a = np.asarray(vol[0], np.float32); print(f"   frame 0 pixel range {a.min():.0f}..{a.max():.0f}, mean {a.mean():.1f}  (expect 0..255, mean about 20-35)")

print("2) OUTPUT files (modified time = when they were last written):")
for n in ("locs.npz", "tracks.npz", "density.npy", "vessel.stl", "metrics.json", "overview.png"):
    p = os.path.join(out, n)
    print(f"   {n:14s}", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p))) if os.path.exists(p) else "MISSING")
L = np.load(os.path.join(out, "locs.npz"))
fr = L["frame"]
print(f"   detections {len(fr)}, frames covered {fr.min()}..{fr.max()} ({len(np.unique(fr))} different), per frame mean {len(fr)/(fr.max()+1):.1f}")
print(f"   x {L['pos_mm'][:,0].min():.1f}..{L['pos_mm'][:,0].max():.1f} mm, y {L['pos_mm'][:,1].min():.1f}..{L['pos_mm'][:,1].max():.1f} mm, z {L['pos_mm'][:,2].min():.1f}..{L['pos_mm'][:,2].max():.1f} mm  (should lie inside the vessel region)")

print("3) FAST SVD vs FULL SVD on 60 frames x a crop of the volume (first 2 components removed):")
T = 60; crop = np.asarray(vol[:T, 20:100, 100:300, :], np.float32)       # (T, z, x, y) crop to keep the full SVD small
A = crop.reshape(T, -1).T.astype(np.float64)                              # pixels x frames, like the 2D Casorati matrix
U, S, Vt = np.linalg.svd(A, full_matrices=False)
full = A - (U[:, :2] * S[:2]) @ Vt[:2]
w, V = np.linalg.eigh(A.T @ A); V = V[:, np.argsort(w)[::-1][:2]]
fast = A - (A @ V) @ V.T
print(f"   largest difference {np.abs(full-fast).max():.2e} on data with std {A.std():.1f}  (should be about 1e-6 or smaller relative to the std)")
