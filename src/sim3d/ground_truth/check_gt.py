import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stl import mesh as stlmesh

out = sys.argv[1]
mm = 1e-3
T = np.loadtxt(f"{out}/gt_tracks.csv", delimiter=",", skiprows=1)
E = np.loadtxt(f"{out}/gt_edges.csv", delimiter=",", skiprows=1)
M = np.load(f"{out}/gt_vessel_mask.npz")
mask, lo, h = M["mask"], M["origin"], float(M["voxel"])
P = json.load(open(f"{out}/params.json"))
f, bid = T[:, 0].astype(int), T[:, 1].astype(int)
pos, vel = T[:, 2:5], T[:, 5:8]

# 1. bubbles inside the vessel mask
idx = np.round((pos - lo) / h).astype(int)
ok = mask[idx[:, 0], idx[:, 1], idx[:, 2]]
print(f"1. bubble centres inside GT vessel mask: {ok.mean()*100:.2f}%  ({(~ok).sum()} outside)")

# 2. analytic velocity vs finite-difference of positions (same bubble, same edge)
order = np.lexsort((f, bid))
b, ff, p, v, e = bid[order], f[order], pos[order], vel[order], T[order, 8]
same = (b[1:] == b[:-1]) & (ff[1:] == ff[:-1] + 1) & (e[1:] == e[:-1])
dt = 1 / P["frame_rate_hz"]
fd = (p[1:] - p[:-1])[same] / dt
rel = np.linalg.norm(fd - v[:-1][same], axis=1) / np.linalg.norm(v[:-1][same])
print(f"2. velocity check: median rel. diff {np.median(rel)*100:.3f}%, max {rel.max()*100:.3f}% "
      f"({same.sum()} pairs)")

# 3. steady state: bubbles per frame
cnt = np.bincount(f, minlength=P["nframes"])
print(f"3. bubbles/frame: first 10 frames mean {cnt[:10].mean():.1f}, last 100 mean {cnt[-100:].mean():.1f}, "
      f"min {cnt.min()}, max {cnt.max()}")

# 4. speeds, extents
spd = np.linalg.norm(vel, axis=1) * 1e3
print(f"4. speed mm/s: min {spd.min():.2f}, median {np.median(spd):.2f}, max {spd.max():.2f}")
print("   bubble extents x [%.2f,%.2f] y [%.2f,%.2f] z [%.2f,%.2f] mm" % tuple(
    np.array([[pos[:, i].min(), pos[:, i].max()] for i in range(3)]).ravel() / mm))
print(f"   |y| <= 1 mm: {(np.abs(pos[:,1])<1e-3).mean()*100:.0f}% of events;  |y| > 2.5 mm: {(np.abs(pos[:,1])>2.5e-3).mean()*100:.0f}%")
rad = E[:, 7] * 2e6
print(f"   vessel diameters um: {sorted(set(np.round(rad).astype(int)))}  total centreline length {E[:,10].sum()/mm:.1f} mm")

# 5. STL
m = stlmesh.Mesh.from_file(f"{out}/gt_vessel.stl")
vol, cog, _ = m.get_mass_properties()
print(f"5. STL: {len(m.vectors)} triangles, enclosed volume {abs(vol)/mm**3:.4f} mm^3, "
      f"voxel-mask volume {mask.sum()*h**3/mm**3:.4f} mm^3")
print("   STL bbox mm:", np.round(m.vectors.reshape(-1, 3).min(0) / mm, 2), np.round(m.vectors.reshape(-1, 3).max(0) / mm, 2))

# plots
fig, ax = plt.subplots(2, 3, figsize=(16, 8))
for a, (i, j, nm) in zip(ax[0], [(0, 2, "x-z (what the probe sees)"), (0, 1, "x-y (top view)"), (1, 2, "y-z")]):
    for r in E:
        a.plot([r[1 + i], r[4 + i]], [r[1 + j], r[4 + j]], "-", color="tab:blue", lw=max(r[7] * 2e4 / 5, 0.5))
    s = f == 0
    a.scatter(pos[s, i], pos[s, j], s=6, c="r")
    a.set_title(nm + "  (red = frame-0 bubbles)")
    a.set_xlabel("xyz"[i] + " [m]"); a.set_ylabel("xyz"[j] + " [m]")
    if j == 2: a.invert_yaxis()
ax[1][0].plot(cnt); ax[1][0].set_title("bubbles in volume per frame"); ax[1][0].set_xlabel("frame")
ax[1][1].hist(spd, 60); ax[1][1].set_title("bubble speed [mm/s]")
sel = f == 0
ax[1][2].hist(pos[:, 1] / mm, 60); ax[1][2].set_title("bubble y position [mm] (elevation)")
plt.tight_layout(); plt.savefig(f"{out}/gt_overview.png", dpi=110)
print("plot saved")
