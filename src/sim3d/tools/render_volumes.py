"""
Step 2: render noisy 3D ultrasound volumes from the ground-truth bubble tracks.

Stand-in for the BUFF/Field II RF simulation (step 3): same bubble tracks, but the image is made with a
calibrated point-spread-function + noise model instead of simulating bubble physics and beamforming.
Calibrated against the ULTRA-SR net_003 video (see calib/ and calib.json).

Output (in --out):
    vol_px.npy   float16 memmap, shape (T, Nz, Nx, Ny), values 0..255 (log-compressed like the 2D video)
    grid.json    coordinates: x_mm, y_mm, z_mm of every voxel index, frame rate, model parameters
Axis order (Nz, Nx, Ny) means vol[f, :, :, k] is a plane that looks exactly like one frame of the 2D video.

Usage:  python3 -I render_volumes.py --gt out/gt_tracks.csv --params out/params.json --out vols
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from render_core import noise_field, render_complex, to_pixels

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True)
ap.add_argument("--params", required=True, help="params.json written by make_gt_vessel.py")
ap.add_argument("--calib", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.json"))
ap.add_argument("--out", default="vols")
ap.add_argument("--frames", type=int, nargs=2, default=None, help="first and last+1 frame to render")
ap.add_argument("--dy-mm", type=float, default=0.2, help="spacing between planes in y")
ap.add_argument("--y-half-mm", type=float, default=3.0)
ap.add_argument("--sigma-y-mm", type=float, default=0.35,
                help="ASSUMED elevation PSF sigma (L11-4V, 5 mm aperture, 25 mm focus -> FWHM ~0.8 mm). "
                     "Replace with the value measured from the BUFF stack in step 3.")
ap.add_argument("--noise-sigma-y-planes", type=float, default=0.0,
                help="noise correlation across planes (0 = independent planes, like a stack of 2D scans)")
ap.add_argument("--margin-mm", type=float, default=0.6, help="crop margin around the vessel in x and z")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

mm = 1e-3
C = json.load(open(args.calib)); P = json.load(open(args.params))
T = np.loadtxt(args.gt, delimiter=",", skiprows=1)
f_all = T[:, 0].astype(int); pos_all = T[:, 2:5]       # x, y, z (m)
nfr = P["nframes"]
f0, f1 = args.frames if args.frames else (0, nfr)

dx = C["pixel_um"] * 1e-6                              # 39.139 um, same pixel grid as the 2D data
# crop to the vessel bounding box (+margin), snapped to the 2D pixel grid
lo = pos_all.min(0) - args.margin_mm * mm; hi = pos_all.max(0) + args.margin_mm * mm
ix0 = max(int(np.floor((lo[0] + 10 * mm) / dx)), 0); ix1 = min(int(np.ceil((hi[0] + 10 * mm) / dx)), 511)
iz0 = max(int(np.floor((lo[2] - 10 * mm) / dx)), 0); iz1 = min(int(np.ceil((hi[2] - 10 * mm) / dx)), 511)
x = -10 * mm + dx * np.arange(ix0, ix1 + 1)
z = 10 * mm + dx * np.arange(iz0, iz1 + 1)
ny = int(round(2 * args.y_half_mm / args.dy_mm)) + 1
y = np.linspace(-args.y_half_mm, args.y_half_mm, ny) * mm
Nz, Nx, Ny = len(z), len(x), len(y)
print(f"volume per frame: Nz={Nz} x Nx={Nx} x Ny={Ny} = {Nz*Nx*Ny/1e6:.2f} M voxels; "
      f"x {x[0]/mm:.2f}..{x[-1]/mm:.2f} mm, y {y[0]/mm:.2f}..{y[-1]/mm:.2f} mm, z {z[0]/mm:.2f}..{z[-1]/mm:.2f} mm")

os.makedirs(args.out, exist_ok=True)
vol = np.lib.format.open_memmap(os.path.join(args.out, "vol_px.npy"), mode="w+", dtype=np.float16,
                                shape=(f1 - f0, Nz, Nx, Ny))
sx, sz = C["psf_sigma_x_px"] * dx, C["psf_sigma_z_px"] * dx
sy = args.sigma_y_mm * mm
s_tot = C["amp_logspread"]; s_b = 0.45 * s_tot / 0.63 * 1.0; s_f = np.sqrt(max(s_tot**2 - s_b**2, 0))
# persistent per-bubble amplitude (size) + per-frame fluctuation
ids = T[:, 1].astype(int)
bub_amp = np.random.default_rng(args.seed + 99991).standard_normal(ids.max() + 1) * s_b
axes = [z, x, y]
sig_noise = (C["noise_sigma_z_px"], C["noise_sigma_x_px"], args.noise_sigma_y_planes)
t0 = time.time()
for k, f in enumerate(range(f0, f1)):
    rng = np.random.default_rng(args.seed * 1000003 + f)
    m = np.where(f_all == f)[0]
    p = np.column_stack([pos_all[m, 2], pos_all[m, 0], pos_all[m, 1]])        # z, x, y
    amp = C["amp_median"] * np.exp(bub_amp[ids[m]] + s_f * rng.standard_normal(len(m)))
    ph = rng.uniform(0, 2 * np.pi, len(m))
    cx = render_complex(p, amp, ph, axes, (sz, sx, sy), None)
    cx += noise_field((Nz, Nx, Ny), sig_noise, rng)
    vol[k] = to_pixels(np.abs(cx), C["a"], C["b"]).astype(np.float16)
    if k % 25 == 0:
        print(f"frame {f} ({k+1}/{f1-f0})  {time.time()-t0:.0f}s", flush=True)
vol.flush()
json.dump(dict(x_mm=(x / mm).tolist(), y_mm=(y / mm).tolist(), z_mm=(z / mm).tolist(),
               frame_rate_hz=P["frame_rate_hz"], first_frame=f0, axis_order=["frame", "z", "x", "y"],
               pixel_um=C["pixel_um"], sigma_y_mm_assumed=args.sigma_y_mm, calib=C,
               noise_independent_across_planes=args.noise_sigma_y_planes == 0),
          open(os.path.join(args.out, "grid.json"), "w"))
print("done", time.time() - t0, "s")
