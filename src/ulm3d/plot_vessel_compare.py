"""Draw predicted vs true vessel meshes (x-z image plane on top, x-y side view below).
Usage:  python plot_vessel_compare.py PREDICTED.stl TRUE.stl OUT.png
Needs:  pip install numpy-stl matplotlib      (STL files are in metres)"""
import sys, numpy as np
from stl import mesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch

def tris(p): return mesh.Mesh.from_file(p).vectors * 1e3          # metres -> mm, (n,3,3) = x,y,z

def draw(ax, v, ix, iy, color, alpha):
    ax.add_collection(PolyCollection(v[:, :, [ix, iy]], facecolors=color,
                                     edgecolors=color, linewidths=0.2, alpha=alpha))

pred, true, out = sys.argv[1], sys.argv[2], sys.argv[3]
vt, vp = tris(true), tris(pred)
allv = np.concatenate([vt.reshape(-1, 3), vp.reshape(-1, 3)])
lo, hi = allv.min(0), allv.max(0)
fig, axs = plt.subplots(2, 1, figsize=(6.6, 4.4), dpi=220,
                        gridspec_kw={"height_ratios": [hi[2]-lo[2]+1, hi[1]-lo[1]+1]})
for ax, (ix, iy) in zip(axs, [(0, 2), (0, 1)]):
    draw(ax, vt, ix, iy, "#c0392b", 1.0)      # true: red, underneath
    draw(ax, vp, ix, iy, "#2471a3", 0.55)     # predicted: blue, on top
    ax.set_xlim(lo[0]-.5, hi[0]+.5); ax.set_aspect("equal")
    ax.tick_params(labelsize=7); ax.set_facecolor("#f6f6f4")
axs[0].set_ylim(hi[2]+.5, lo[2]-.5); axs[0].set_ylabel("depth z (mm)")
axs[1].set_ylim(lo[1]-.5, hi[1]+.5); axs[1].set_ylabel("y (mm)"); axs[1].set_xlabel("x (mm)")
axs[0].set_title("Predicted vs true vessel\ntop: image plane (x–z), as in 2D ULM;  bottom: sideways, the new 3rd axis y", fontsize=8)
axs[0].legend(handles=[Patch(color="#c0392b", label="true vessel"),
                       Patch(color="#2471a3", alpha=.55, label="predicted vessel")],
              fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(out); print("wrote", out)
