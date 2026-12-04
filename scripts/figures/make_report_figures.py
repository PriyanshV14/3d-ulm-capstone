"""
make_report_figures.py  --  builds every 3D figure the report needs and saves
it, with the right file name, straight into the report's  figures/  folder.

Just run (from anywhere):
    python make_report_figures.py

It finds the input files on its own: it looks in the usual places inside this
repository (src/sim3d/ground_truth, data/phantom3d, out_gauss_y) and, if a file
is not there, searches the repository and the current folder for it:
    gt_vessel.stl                  (ground-truth vessel mesh, step1 folder)
    out_vgauss_y/vessel.stl        (final-run reconstructed mesh)
    vol_px.npy                     (simulated volumes, 500 x 180 x 503 x 21)
    report_vgauss_y.txt  or  out_vgauss_y/report.txt   (final-run report)

To choose the files yourself:
    python make_report_figures.py --run out_gauss_y --gt src/sim3d/ground_truth/gt_vessel.stl
    python make_report_figures.py --vol data/phantom3d/vol_px.npy
    python make_report_figures.py --report out_gauss_y/report.txt

Figures written to  results/figures/ :
    fig_3d_bmode_plane.png     one phantom plane, raw and after SVD filter
    fig_3d_mesh_compare.png    predicted (blue) vs true (red) vessel, x-z and x-y views
    fig_3d_surface_error.png   predicted surface coloured by distance to the true wall
    fig_3d_junction.png        3D close-up of the Y junction
    fig_ss_mesh_viewer.png     shaded 3D view of the reconstructed vessel.stl
    fig_ss_terminal_report.png the final-run report printed as an image

Needs:  pip install numpy scipy matplotlib numpy-stl
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

try:
    from stl import mesh as stlmesh
except ImportError:
    sys.exit("numpy-stl is missing. Run:  pip install numpy-stl")
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "results", "figures"))

# ---------------------------------------------------------------- finding files
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
LIKELY = {
    "gt": [os.path.join(REPO, "src", "sim3d", "ground_truth", "gt_vessel.stl")],
    "run": [os.path.join(REPO, d) for d in ("out_gauss_y", "out_vgauss_y")]
           + [os.path.join(REPO, "src", "ulm3d", d) for d in ("out_gauss_y", "out_vgauss_y")]
           + [os.path.join(os.getcwd(), d) for d in ("out_gauss_y", "out_vgauss_y")],
    "vol": [os.path.join(REPO, "data", "phantom3d", "vol_px.npy"),
            os.path.join(REPO, "data", "phantom3d")],
}
SEARCH_ROOTS = [REPO, os.getcwd()]


def search(name, want_dir=False, max_depth=7):
    """Walk the search roots looking for a file (or folder) called `name`."""
    seen = set()
    for root in SEARCH_ROOTS:
        if not os.path.isdir(root) or root in seen:
            continue
        seen.add(root)
        base = root.rstrip("\\/").count(os.sep)
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath.count(os.sep) - base >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith(("$", ".")) and d not in ("Windows", "Program Files", "Program Files (x86)", "AppData")]
            if want_dir and name in dirnames:
                return os.path.join(dirpath, name)
            if not want_dir and name in filenames:
                return os.path.join(dirpath, name)
    return None


def find_gt(arg):
    if arg:
        return arg
    for p in LIKELY["gt"]:
        if os.path.isfile(p):
            return p
    return search("gt_vessel.stl")


def find_run(arg):
    if arg:
        return arg
    for p in LIKELY["run"]:
        if os.path.isfile(os.path.join(p, "vessel.stl")):
            return p
    return search("out_vgauss_y", want_dir=True)


def find_vol(arg):
    cands = [arg] if arg else LIKELY["vol"]
    for p in cands:
        if p and os.path.isfile(p):
            return p
        if p and os.path.isdir(p):
            f = os.path.join(p, "vol_px.npy")
            if os.path.isfile(f):
                return f
    return None if arg else search("vol_px.npy")


def find_report(arg, run):
    if arg:
        return arg
    cands = []
    if run:
        cands += [os.path.join(run, "report.txt"),
                  os.path.join(os.path.dirname(run), "report_vgauss_y.txt")]
        cands += glob.glob(os.path.join(run, "*report*.txt"))
    for p in cands:
        if os.path.isfile(p):
            return p
    return search("report_vgauss_y.txt")


# ---------------------------------------------------------------- mesh helpers
def load_tris(path):
    """Triangles in mm, shape (n, 3 vertices, 3 coords) with coords = x, y, z."""
    return stlmesh.Mesh.from_file(path).vectors.astype(np.float64) * 1e3


def surface_points(tris, n=4):
    """Dense points on every triangle (barycentric grid) for distance lookups."""
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            a, b = i / n, j / n
            c = 1 - a - b
            pts.append(a * tris[:, 0] + b * tris[:, 1] + c * tris[:, 2])
    return np.concatenate(pts)


def shade(tris, light=(0.4, -0.5, 0.77)):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    return 0.3 + 0.7 * np.abs(n @ L)


def equal_3d(ax, pts):
    lo, hi = pts.min(0), pts.max(0)
    mid, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(mid[0] - r, mid[0] + r)
    ax.set_ylim(mid[1] - r, mid[1] + r)
    ax.set_zlim(mid[2] - r, mid[2] + r)


# ---------------------------------------------------------------- figures
def fig_bmode_plane(vol_path, out, frame=100, plane=10):
    vol = np.load(vol_path, mmap_mode="r")             # (T, Z, X, Y)
    T, Z, X, Y = vol.shape
    frame, plane = min(frame, T - 1), min(plane, Y - 1)
    S = np.asarray(vol[:, :, :, plane], dtype=np.float32).reshape(T, Z * X).T
    w, V = np.linalg.eigh(S.T @ S)                     # Gram-matrix SVD, as in the pipeline
    Vr = V[:, np.argsort(w)[::-1][:2]]
    filt = np.clip((S - (S @ Vr) @ Vr.T)[:, frame].reshape(Z, X), 0, None)
    raw = np.asarray(vol[frame, :, :, plane], dtype=np.float32)
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.6), dpi=220)
    ax[0].imshow(raw, cmap="gray", aspect="auto")
    ax[0].set_title(f"(a) Raw B-mode, frame {frame}, plane {plane}", fontsize=9)
    ax[1].imshow(filt, cmap="gray", aspect="auto", vmax=np.percentile(filt, 99.9) + 1e-9)
    ax[1].set_title("(b) After SVD clutter filter (2 components removed)", fontsize=9)
    for a in ax:
        a.set_xlabel("lateral x (pixels)", fontsize=8)
        a.set_ylabel("depth z (pixels)", fontsize=8)
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_mesh_compare(vp, vt, out):
    allv = np.concatenate([vt.reshape(-1, 3), vp.reshape(-1, 3)])
    lo, hi = allv.min(0), allv.max(0)
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 4.4), dpi=220,
                            gridspec_kw={"height_ratios": [hi[2] - lo[2] + 1, hi[1] - lo[1] + 1]})
    for ax, (ix, iy) in zip(axs, [(0, 2), (0, 1)]):
        ax.add_collection(PolyCollection(vt[:, :, [ix, iy]], facecolors="#c0392b",
                                         edgecolors="#c0392b", linewidths=0.2))
        ax.add_collection(PolyCollection(vp[:, :, [ix, iy]], facecolors="#2471a3",
                                         edgecolors="#2471a3", linewidths=0.2, alpha=0.55))
        ax.set_xlim(lo[0] - .5, hi[0] + .5)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_facecolor("#f6f6f4")
    axs[0].set_ylim(hi[2] + .5, lo[2] - .5)
    axs[0].set_ylabel("depth z (mm)", fontsize=8)
    axs[1].set_ylim(lo[1] - .5, hi[1] + .5)
    axs[1].set_ylabel("elevation y (mm)", fontsize=8)
    axs[1].set_xlabel("lateral x (mm)", fontsize=8)
    axs[0].set_title("Top: image plane (x-z).  Bottom: side view (x-y)", fontsize=8)
    axs[0].legend(handles=[Patch(color="#c0392b", label="true vessel"),
                           Patch(color="#2471a3", alpha=.55, label="reconstructed vessel")],
                  fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_surface_error(vp, vt, out):
    tree = cKDTree(surface_points(vt))
    d_um = tree.query(vp.mean(1))[0] * 1e3              # triangle-centre distance, micrometres
    order = np.argsort(vp.mean(1)[:, 1])                 # draw back-to-front in y
    lo, hi = vp.reshape(-1, 3).min(0), vp.reshape(-1, 3).max(0)
    fig, ax = plt.subplots(figsize=(6.6, 2.9), dpi=220)
    vmax = np.percentile(d_um, 98)
    pc = PolyCollection(vp[order][:, :, [0, 2]], array=d_um[order], cmap="viridis",
                        edgecolors="none", clim=(0, vmax))
    ax.add_collection(pc)
    ax.set_xlim(lo[0] - .5, hi[0] + .5)
    ax.set_ylim(hi[2] + .5, lo[2] - .5)
    ax.set_aspect("equal")
    ax.set_xlabel("lateral x (mm)", fontsize=8)
    ax.set_ylabel("depth z (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_facecolor("#f6f6f4")
    cb = fig.colorbar(pc, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("distance to true wall (\u00b5m)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax.set_title(f"Mean {d_um.mean():.0f} \u00b5m, 95% within {np.percentile(d_um, 95):.0f} \u00b5m",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return d_um


def junction_centre(vt, r_in=0.8, r_out=1.2):
    """Find the bifurcation: the place where a shell around the point cuts the
    vessel in three separate pieces (trunk + two branches)."""
    from scipy.sparse.csgraph import connected_components
    c = vt.mean(1)
    tree = cKDTree(c)
    step = max(1, len(c) // 3000)
    hits = []
    for p in c[::step]:
        idx = np.array(tree.query_ball_point(p, r_out))
        if len(idx) < 3:
            continue
        sh = c[idx][np.linalg.norm(c[idx] - p, axis=1) > r_in]
        if len(sh) < 3:
            continue
        pairs = cKDTree(sh).query_pairs(0.3, output_type="ndarray")
        from scipy.sparse import coo_matrix
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(sh), len(sh)))
        n, lab = connected_components(g, directed=False)
        sizes = np.bincount(lab)
        if (sizes >= 5).sum() >= 3:
            hits.append(p)
    if hits:
        return np.median(np.array(hits), axis=0)
    return c[np.argmax([len(x) for x in tree.query_ball_point(c[::step], 1.0)]) * step]


def fig_junction(vp, vt, out, radius=1.0):
    jc = junction_centre(vt)
    P = vp[np.linalg.norm(vp.mean(1) - jc, axis=1) < radius]
    Tm = vt[np.linalg.norm(vt.mean(1) - jc, axis=1) < radius]
    if len(P) == 0:
        P = vp
    fig = plt.figure(figsize=(5.2, 3.8), dpi=220)
    ax = fig.add_subplot(111, projection="3d")
    if len(Tm):
        ax.add_collection3d(Poly3DCollection(Tm, facecolors="none",
                                             edgecolors=(0.75, 0.22, 0.17, 0.35), linewidths=0.15))
    ax.add_collection3d(Poly3DCollection(P, facecolors=np.outer(shade(P), [0.14, 0.45, 0.64]).clip(0, 1),
                                         edgecolors="none", alpha=0.9))
    equal_3d(ax, np.concatenate([P.reshape(-1, 3), Tm.reshape(-1, 3)]) if len(Tm) else P.reshape(-1, 3))
    ax.set_xlabel("x (mm)", fontsize=7)
    ax.set_ylabel("y (mm)", fontsize=7)
    ax.set_zlabel("z (mm)", fontsize=7)
    ax.invert_zaxis()
    ax.view_init(22, -62)
    ax.tick_params(labelsize=6)
    ax.set_title("Junction: reconstructed surface (blue), true wall (red mesh)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_mesh_view(vp, out):
    fig = plt.figure(figsize=(6.2, 3.8), dpi=220)
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(vp, facecolors=np.outer(shade(vp), [0.72, 0.74, 0.78]).clip(0, 1),
                                         edgecolors="none"))
    pts = vp.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 0.25 * (hi - lo).max()))   # true proportions, but keep thin axes visible
    ax.set_xlabel("x (mm)", fontsize=7)
    ax.set_ylabel("y (mm)", fontsize=7)
    ax.set_zlabel("z (mm)", fontsize=7)
    ax.invert_zaxis()
    ax.view_init(25, -55)
    ax.tick_params(labelsize=6)
    ax.set_title(f"vessel.stl  ({len(vp):,} triangles)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_report_text(report_path, out, max_lines=60):
    with open(report_path, encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip("\n") for ln in f][:max_lines]
    width = max([len(l) for l in lines] + [40])
    fig = plt.figure(figsize=(min(0.075 * width + 0.6, 11), 0.16 * len(lines) + 0.5), dpi=200)
    fig.patch.set_facecolor("#1e1e1e")
    fig.text(0.02, 0.98, "\n".join(lines), family="monospace", fontsize=7, color="#e6e6e6",
             va="top", ha="left")
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Make the 3D figures for the capstone report.")
    ap.add_argument("--run", help="final run folder (contains vessel.stl), e.g. ...\\out_vgauss_y")
    ap.add_argument("--gt", help="ground-truth mesh gt_vessel.stl")
    ap.add_argument("--vol", help="vol_px.npy (or the folder that contains it)")
    ap.add_argument("--report", help="text report of the final run")
    ap.add_argument("--frame", type=int, default=100)
    ap.add_argument("--plane", type=int, default=10)
    ap.add_argument("--out", default=FIG_DIR, help="where to save (default: results/figures)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("Looking for input files (this can take a minute if it has to search drive D:) ...")
    run = find_run(a.run)
    gt = find_gt(a.gt)
    vol = find_vol(a.vol)
    pred = os.path.join(run, "vessel.stl") if run else None
    rep = find_report(a.report, run)
    for k, v in [("final run", run), ("ground-truth mesh", gt), ("volumes", vol), ("report", rep)]:
        print(f"  {k:18s}: {v if v else 'NOT FOUND'}")
    print(f"  saving figures to : {a.out}\n")

    made, skipped = [], []

    def save(name, func, *args):
        path = os.path.join(a.out, name)
        try:
            func(*args, path)
            made.append(name)
            print("  wrote", name)
        except Exception as e:                      # keep going with the other figures
            skipped.append(f"{name}  ({type(e).__name__}: {e})")

    if vol:
        save("fig_3d_bmode_plane.png", lambda v, o: fig_bmode_plane(v, o, a.frame, a.plane), vol)
    else:
        skipped.append("fig_3d_bmode_plane.png  (vol_px.npy not found; use --vol)")

    if pred and os.path.isfile(pred) and gt and os.path.isfile(gt):
        vp, vt = load_tris(pred), load_tris(gt)
        save("fig_3d_mesh_compare.png", fig_mesh_compare, vp, vt)
        save("fig_3d_surface_error.png", fig_surface_error, vp, vt)
        save("fig_3d_junction.png", fig_junction, vp, vt)
        save("fig_ss_mesh_viewer.png", fig_mesh_view, vp)
    else:
        for n in ["fig_3d_mesh_compare.png", "fig_3d_surface_error.png", "fig_3d_junction.png",
                  "fig_ss_mesh_viewer.png"]:
            skipped.append(f"{n}  (vessel.stl or gt_vessel.stl not found; use --run / --gt)")

    if rep and os.path.isfile(rep):
        save("fig_ss_terminal_report.png", fig_report_text, rep)
    else:
        skipped.append("fig_ss_terminal_report.png  (report not found; use --report)")

    print(f"\nDone: {len(made)} figure(s) written.")
    if skipped:
        print("Not made:")
        for s in skipped:
            print("  -", s)
    print("\nNow recompile the report; the grey boxes are replaced by these images.")


if __name__ == "__main__":
    main()
