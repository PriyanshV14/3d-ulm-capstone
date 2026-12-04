"""
make_density_maps.py
All three density maps (Ground truth, Radial Symmetry, Gaussian Fitting) drawn by ONE renderer, so they
look like they were made the same way. It uses the Step-5 renderer of ulm2d_radial_symmetry.py / ulm2d_gaussian_fit.py:

    canvas (H*U+1, W*U+1) -> every track linearly interpolated (round(15*U*0.8) points per frame step)
    -> each canvas pixel counted once per track -> 1/3 power law -> optional Gaussian blur
    -> scaled to 0-1 -> 'hot' colormap, bicubic, borderless, dpi 200

Brightness scaling (the only change from the pipeline renderer):
  RS and GF : divided by the 99.5th percentile of the drawn pixels (never lower than median/0.4).
  GT        : the ground truth has a few extremely busy spots that made that rule far too dark, so its
              typical drawn pixel (the median) is placed at --gt-anchor (0.4 = clear red) instead.
Use --only gt to redraw just the ground truth and leave the RS and GF files exactly as they are.
The script prints the tracks-per-pixel statistics of each map.

Inputs
  ground truth : <data-folder>/gt_scat_inside.txt
  RS / GF tracks: <data-folder>/figures_2d/cache_rs.pkl and cache_gf.pkl  (written by make_figures.py)

Usage
    python make_density_maps.py --only gt   # only the ground truth (RS / GF files untouched)
    python make_density_maps.py             # all three; upsample 10 and blur 0 as in ulm_brain.py
Output (in <data-folder>/density_maps): GT_density.png, RS_density.png, GF_density.png
Add --axes for versions with Lateral / Depth (mm) axes around the same full-size map.
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter

# Values from ULM_SETTINGS in src/invivo/ulm_brain.py (the 2D pipeline uses the same defaults)
ULM_UPSAMPLE_RATIO = 10    # ULM_SETTINGS['UPSAMPLE_RATIO']
ULM_GAUSSIAN_BLUR = 0.0    # ULM_SETTINGS['GAUSSIAN_BLUR']  (display blur is off)

X_BOUNDS = (-10.0, 10.0)   # mm, lateral
Z_BOUNDS = (10.0, 30.0)    # mm, axial
MIN_TRK_LEN = 3            # same as the 2D pipeline


def read_gt(path):
    with open(path, "r") as fh:
        n_cols = len(fh.readline().strip().split(","))
    cols = ["frame", "bubble_id", "x_m", "y_m", "z_m", "radius_m"][:n_cols]
    df = pd.read_csv(path, sep=",", header=None, names=cols)
    df["x_mm"] = df["x_m"] * 1000.0
    df["z_mm"] = df["z_m"] * 1000.0
    df["frame"] = df["frame"].astype(int)
    df["bubble_id"] = df["bubble_id"].astype(int)
    return df


def gt_tracks_in_pixels(df, H, W, keep_gaps):
    """Ground-truth tracks as (n,2) arrays of [z_pix, x_pix] on the pipeline's pixel grid."""
    pw = (X_BOUNDS[1] - X_BOUNDS[0]) / (W - 1)
    ph = (Z_BOUNDS[1] - Z_BOUNDS[0]) / (H - 1)
    tracks = []
    for _, g in df.sort_values(["bubble_id", "frame"]).groupby("bubble_id"):
        f = g["frame"].values
        zz = (g["z_mm"].values - Z_BOUNDS[0]) / ph
        xx = (g["x_mm"].values - X_BOUNDS[0]) / pw
        cuts = [] if keep_gaps else np.where(np.diff(f) != 1)[0] + 1
        for zs, xs in zip(np.split(zz, cuts), np.split(xx, cuts)):
            if len(zs) >= MIN_TRK_LEN:
                tracks.append(np.column_stack((zs, xs)))
    return tracks


def accumulate(tracks, H, W, upsample):
    """Step-5 accumulation of the 2D pipeline, unchanged. Returns the raw per-pixel track counts."""
    canvas = (H * upsample + 1, W * upsample + 1)
    dens = np.zeros(canvas, dtype=np.float32)
    interp_factor = max(1, int(np.round(15.0 * upsample * 0.8)))
    for trk in tracks:
        if len(trk) < MIN_TRK_LEN:
            continue
        path_z, path_x = trk[:, 0], trk[:, 1]
        t = np.arange(len(path_z))
        dense_t = np.linspace(0, len(path_z) - 1, (len(path_z) - 1) * interp_factor + 1)
        pz = np.interp(dense_t, t, path_z)
        px = np.interp(dense_t, t, path_x)
        pixel_z = np.floor(((pz + 1.0) * upsample) + 0.5).astype(int) - 1
        pixel_x = np.floor(((px + 1.0) * upsample) + 0.5).astype(int) - 1
        ok = (pixel_z >= 0) & (pixel_z < canvas[0]) & (pixel_x >= 0) & (pixel_x < canvas[1])
        pixel_z, pixel_x = pixel_z[ok], pixel_x[ok]
        if len(pixel_z) == 0:
            continue
        uniq = np.unique(np.column_stack((pixel_z, pixel_x)), axis=0)
        dens[uniq[:, 0], uniq[:, 1]] += 1
    return dens


def to_display(dens, blur, pct, norm, anchor=0.4, pool=1, thick=1, ceiling=1.0):
    if pool > 1:   # only used for the small axes version: block maximum keeps thin lines visible
        hh, ww = (dens.shape[0] // pool) * pool, (dens.shape[1] // pool) * pool
        dens = dens[:hh, :ww].reshape(hh // pool, pool, ww // pool, pool).max(axis=(1, 3))
    if thick > 1:
        dens = maximum_filter(dens, size=thick)
    out = np.power(dens, 1 / 3)
    if blur > 0:
        out = gaussian_filter(out, sigma=blur)
    nz = out[out > 0]
    if nz.size == 0:
        return out
    if norm == "max":            # original pipeline rule
        top = out.max()
    elif norm == "pct":          # RS / GF rule, unchanged from before: percentile, never below median/0.4
        top = max(np.percentile(nz, pct), np.median(nz) / 0.4)
    else:                        # "median" (default): the typical drawn pixel always lands at `anchor`
        top = np.median(nz) / anchor
    return np.clip(out / top, 0.0, ceiling)


def count_summary(dens):
    c = dens[dens > 0]
    q = np.percentile(c, [50, 90, 99, 99.5])
    return (f"drawn pixels {c.size:,} | tracks per pixel: median {q[0]:.0f}, p90 {q[1]:.0f}, "
            f"p99 {q[2]:.0f}, p99.5 {q[3]:.0f}, max {c.max():.0f}")


def save_map(img, path, cmap, dpi, axes):
    try:
        _save_map(img, path, cmap, dpi, axes)
    except OSError as err:
        root, ext = os.path.splitext(path)
        alt = f"{root}_new{ext}"
        print(f"   !! could not write {path}\n      ({err})\n"
              f"      most likely the file is open in an image viewer (close it next time). "
              f"Saving to {alt} instead.")
        _save_map(img, alt, cmap, dpi, axes)


def _save_map(img, path, cmap, dpi, axes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if axes:
        # The map keeps its FULL resolution (1 image pixel = 1 output pixel); the axes are added around it,
        # so the picture is exactly the borderless one plus margins. Text is sized for a 5121 px map and scales
        # with the image: when the whole file is shrunk to ~2.3 in on the page, labels come out near 7 pt.
        import matplotlib as mpl
        k = img.shape[1] / 5121.0
        fs = 78 * k
        mpl.rcParams.update({"font.family": "serif",
                             "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
                             "font.size": fs, "axes.linewidth": 3.2 * k})
        map_w, map_h = img.shape[1] / dpi, img.shape[0] / dpi          # inches, exactly the image size
        ml, mr, mb, mt = 3.2 * k, 0.7 * k, 2.8 * k, 0.5 * k             # margins, inches
        W_in, H_in = map_w + ml + mr, map_h + mb + mt
        fig = plt.figure(figsize=(W_in, H_in), dpi=dpi)
        ax = fig.add_axes([ml / W_in, mb / H_in, map_w / W_in, map_h / H_in])
        ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest", aspect="auto",
                  extent=[X_BOUNDS[0], X_BOUNDS[1], Z_BOUNDS[1], Z_BOUNDS[0]])
        ax.set_xlabel("Lateral (mm)", labelpad=14 * k)
        ax.set_ylabel("Depth (mm)", labelpad=14 * k)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_yticks([10, 15, 20, 25, 30])
        ax.tick_params(length=26 * k, width=3.2 * k, pad=12 * k)
        fig.savefig(path, dpi=dpi)
    else:   # same as Step 5 of the pipeline
        fig = plt.figure(figsize=(img.shape[1] / dpi, img.shape[0] / dpi), dpi=dpi, frameon=False)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="bicubic")
        ax.set_axis_off()
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    px = fig.get_size_inches() * dpi
    plt.close(fig)
    print(f"   saved {path}  ({int(round(px[0]))} x {int(round(px[1]))} px)")


def make_colorbar(path, cmap, dpi, width_in=3.2, ceiling=1.0):
    """Slim horizontal colour bar (separate file) for the density figure. Deliberately qualitative: every
    map is scaled to its own intensity range, so the bar says Low -> High, not a shared numeric scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
                         "font.size": 7})
    grad = np.linspace(0, 1, 512)[None, :]
    fig, ax = plt.subplots(figsize=(width_in, 0.42), dpi=dpi)
    ax.imshow(grad, cmap=cmap, vmin=0, vmax=1, aspect="auto", extent=[0, 1, 0, 1])
    ax.set_yticks([])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Low", "High"])
    ax.tick_params(axis="x", length=2.5, width=0.6, pad=1.5)
    ax.set_xlabel("Relative track density", labelpad=1.5)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
    fig.tight_layout(pad=0.25)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("   saved", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-folder", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "ultrasr_hf"))
    ap.add_argument("--gt-name", default="gt_scat_inside.txt")
    ap.add_argument("--cache-dir", default=None, help="where cache_rs.pkl / cache_gf.pkl are "
                    "(default: <data-folder>/figures_2d)")
    ap.add_argument("--out-dir", default=None, help="default: <data-folder>/density_maps")
    ap.add_argument("--size", type=int, default=512, help="video height = width in pixels")
    ap.add_argument("--upsample", type=int, default=ULM_UPSAMPLE_RATIO, help="ULM_SETTINGS['UPSAMPLE_RATIO'] (10)")
    ap.add_argument("--blur", type=float, default=ULM_GAUSSIAN_BLUR, help="ULM_SETTINGS['GAUSSIAN_BLUR'] (0.0 = none)")
    ap.add_argument("--norm", choices=["median", "pct", "max"], default="pct",
                    help="brightness rule for the RS and GF maps (default pct = the rule they were drawn with, "
                         "unchanged); max = original pipeline rule")
    ap.add_argument("--pct", type=float, default=99.5, help="percentile used by --norm pct")
    ap.add_argument("--gt-norm", choices=["median", "pct", "max"], default="median",
                    help="brightness rule for the GROUND TRUTH map only. median (default) = the typical drawn "
                         "pixel gets brightness --gt-anchor, which stops a few very busy spots from darkening it")
    ap.add_argument("--gt-thick", type=int, default=3,
                    help="ground truth map only: line width in canvas pixels (1 = thinnest). The ground-truth "
                         "tracks are smooth 1-pixel lines, which fade to almost nothing when the 5121 px image is "
                         "shown or printed small; the noisy RS / GF tracks do not have this problem")
    ap.add_argument("--gt-ceiling", type=float, default=0.55,
                    help="ground truth map only: brightest allowed colour, 0-1 (0.55 = orange, 0.65 = amber; keeps the map in "
                         "the red-orange band like RS / GF; 1 = no limit, busy vessels go yellow and white)")
    ap.add_argument("--gt-anchor", type=float, default=0.4,
                    help="ground-truth map only: brightness of the typical drawn pixel (0.4 = clear red, "
                         "0.5 brighter, 0.3 dimmer)")
    ap.add_argument("--cmap", default="hot")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--axes", action="store_true",
                    help="also write <name>_density_axes.png: the same full-resolution map with Lateral / Depth (mm) axes added around it")
    ap.add_argument("--keep-gaps", action="store_true", help="do not split GT tracks where frames are missing")
    ap.add_argument("--only", nargs="+", choices=["gt", "rs", "gf"], help="render only these")
    ap.add_argument("--colorbar", action="store_true", help="also write density_colorbar.png (slim horizontal bar)")
    ap.add_argument("--colorbar-only", action="store_true", help="write only the colour bar and nothing else")
    args = ap.parse_args()

    if args.colorbar or args.colorbar_only:
        _od = args.out_dir or os.path.join(args.data_folder, "density_maps")
        os.makedirs(_od, exist_ok=True)
        make_colorbar(os.path.join(_od, "density_colorbar.png"), args.cmap, 600)
        if args.colorbar_only:
            return

    cache_dir = args.cache_dir or os.path.join(args.data_folder, "figures_2d")
    out_dir = args.out_dir or os.path.join(args.data_folder, "density_maps")
    os.makedirs(out_dir, exist_ok=True)
    H = W = args.size
    wanted = args.only or ["gt", "rs", "gf"]

    sources = {}
    if "gt" in wanted:
        df = read_gt(os.path.join(args.data_folder, args.gt_name))
        sources["gt"] = gt_tracks_in_pixels(df, H, W, args.keep_gaps)
        print(f"ground truth: {len(df)} rows -> {len(sources['gt'])} tracks")
    for key in ("rs", "gf"):
        if key not in wanted:
            continue
        cpath = os.path.join(cache_dir, f"cache_{key}.pkl")
        if not os.path.exists(cpath):
            print(f"[skip {key.upper()}] {cpath} not found - run make_figures.py first")
            continue
        with open(cpath, "rb") as fh:
            sources[key] = pickle.load(fh)["track_paths"]
        print(f"{key.upper()}: {len(sources[key])} tracks from cache")

    names = {"gt": "GT", "rs": "RS", "gf": "GF"}
    for key, tracks in sources.items():
        print(f"rendering {names[key]} ...")
        dens = accumulate(tracks, H, W, args.upsample)
        print('   ' + count_summary(dens))
        norm = args.gt_norm if key == 'gt' else args.norm
        img = to_display(dens, args.blur, args.pct, norm, args.gt_anchor,
                         thick=args.gt_thick if key == 'gt' else 1,
                         ceiling=args.gt_ceiling if key == 'gt' else 1.0)
        save_map(img, os.path.join(out_dir, f"{names[key]}_density.png"), args.cmap, args.dpi, axes=False)
        if args.axes:
            save_map(img, os.path.join(out_dir, f"{names[key]}_density_axes.png"), args.cmap, args.dpi, axes=True)
    print("done:", out_dir)


if __name__ == "__main__":
    main()
