import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
vd, gt, out = sys.argv[1], sys.argv[2], sys.argv[3]; f = int(sys.argv[4])
V = np.load(f"{vd}/vol_px.npy", mmap_mode="r"); g = json.load(open(f"{vd}/grid.json"))
x, y, z = (np.array(g[k]) for k in ("x_mm", "y_mm", "z_mm"))
T = np.loadtxt(gt, delimiter=",", skiprows=1); m = T[:, 0].astype(int) == f; gp = T[m, 2:5] * 1e3
vol = np.asarray(V[f]).astype(np.float32)          # z,x,y
ext = [x[0], x[-1], z[-1], z[0]]
fig, ax = plt.subplots(2, 3, figsize=(18, 8.5))
for a, yy in zip(ax[0], (0.0, 1.2, -1.8)):
    k = np.argmin(abs(y - yy)); a.imshow(vol[:, :, k], cmap="gray", vmin=0, vmax=200, extent=ext, aspect="equal")
    near = abs(gp[:, 1] - y[k]) < 0.15
    a.scatter(gp[near, 0], gp[near, 2], s=60, facecolors="none", edgecolors="r", lw=1)
    a.set_title(f"plane y = {y[k]:.1f} mm  (red = GT bubbles within 0.15 mm of this plane)"); a.set_xlabel("x [mm]"); a.set_ylabel("z [mm]")
mip = vol.max(axis=0)                               # x,y  (max over depth)
ax[1][0].imshow(mip.T, cmap="gray", vmin=0, vmax=200, extent=[x[0], x[-1], y[-1], y[0]], aspect="equal")
ax[1][0].scatter(gp[:, 0], gp[:, 1], s=40, facecolors="none", edgecolors="r"); ax[1][0].set_title("top view: max over depth (red = GT)"); ax[1][0].set_xlabel("x [mm]"); ax[1][0].set_ylabel("y [mm]")
mipz = vol.max(axis=1)                              # z,y
ax[1][1].imshow(mipz.T, cmap="gray", vmin=0, vmax=200, extent=[z[0], z[-1], y[-1], y[0]], aspect="auto")
ax[1][1].scatter(gp[:, 2], gp[:, 1], s=40, facecolors="none", edgecolors="r"); ax[1][1].set_title("side view: max over x (red = GT)"); ax[1][1].set_xlabel("z [mm]"); ax[1][1].set_ylabel("y [mm]")
# y-profile through isolated bubbles
d = np.linalg.norm((gp[:, None, [0, 2]] - gp[None, :, [0, 2]]), axis=2); np.fill_diagonal(d, 9)
iso = np.where(d.min(1) > 0.8)[0][:6]
for i in iso:
    xi = np.argmin(abs(x - gp[i, 0])); zi = np.argmin(abs(z - gp[i, 2]))
    ax[1][2].plot(y - gp[i, 1], vol[zi, xi, :], "-o", ms=3, label=f"bubble at y={gp[i,1]:.2f}")
ax[1][2].set_title("pixel value vs y offset through isolated bubbles"); ax[1][2].set_xlabel("y - y_bubble [mm]"); ax[1][2].set_ylabel("px"); ax[1][2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(out, dpi=90); print("saved", out)
