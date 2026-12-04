"""
Convert the MATLAB step-3 output (frame_XXXX.mat files) into the same layout as the step-2 volumes:
    vol_px.npy   float16 (frame, z, x, y), 0..255, log-compressed like the 2D video
    grid.json    x_mm, y_mm, z_mm, frame_rate_hz, ...
so the same 3D pipeline can read either dataset.

    python3 load_step3.py --in step3_out --calib calib.json --out vols_buff

The log compression is the one measured on net_003:  px = a*ln(env/noise_rms) + b  (a, b from calib.json,
noise_rms from step3_calibrate_noise.m), so the BUFF noise floor sits where the real data's noise floor sits.
"""
import argparse, glob, json, os, re
import numpy as np
from scipy.io import loadmat

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--calib", required=True)
ap.add_argument("--out", default="vols_buff")
ap.add_argument("--frames", type=int, nargs=2, default=None, help="first and last+1 frame (default: all found)")
args = ap.parse_args()

C = json.load(open(args.calib))
cal = loadmat(os.path.join(args.inp, "noise_cal.mat"))
noise_rms = float(np.squeeze(cal["noise_rms"]))
g = loadmat(os.path.join(args.inp, "grid.mat"))
x, y, z = (np.squeeze(g[k]).astype(float) for k in ("x", "y", "z"))
fr = float(np.squeeze(g["frame_rate_hz"]))

files = sorted(f for f in glob.glob(os.path.join(args.inp, "frame_*.mat")) if re.search(r"frame_(\d+)\.mat$", f))
ids = [int(re.search(r"frame_(\d+)\.mat", f).group(1)) for f in files]
if args.frames:
    keep = [i for i, k in enumerate(ids) if args.frames[0] <= k < args.frames[1]]
    files = [files[i] for i in keep]; ids = [ids[i] for i in keep]
assert ids == list(range(ids[0], ids[0] + len(ids))), f"missing frames in the range {ids[0]}..{ids[-1]}"
print(f"{len(files)} frames ({ids[0]}..{ids[-1]}), noise_rms {noise_rms:.4g}")

os.makedirs(args.out, exist_ok=True)
Nx, Nz, Ny = len(x), len(z), len(y)
vol = np.lib.format.open_memmap(os.path.join(args.out, "vol_px.npy"), mode="w+", dtype=np.float16,
                                shape=(len(files), Nz, Nx, Ny))
for k, f in enumerate(files):
    env = np.squeeze(loadmat(f)["env"])                    # MATLAB [Nx, Nz, Ny]
    assert env.shape == (Nx, Nz, Ny), (env.shape, (Nx, Nz, Ny))
    px = np.clip(C["a"] * np.log(np.maximum(env, 1e-30) / noise_rms) + C["b"], 0, 255)
    vol[k] = px.transpose(1, 0, 2).astype(np.float16)      # -> (z, x, y)
vol.flush()
json.dump(dict(x_mm=(x * 1e3).tolist(), y_mm=(y * 1e3).tolist(), z_mm=(z * 1e3).tolist(), frame_rate_hz=fr,
               first_frame=ids[0], axis_order=["frame", "z", "x", "y"], pixel_um=C["pixel_um"],
               source="BUFF + Field II multi-plane stack", calib=C, noise_rms=noise_rms),
          open(os.path.join(args.out, "grid.json"), "w"))
print("wrote", os.path.join(args.out, "vol_px.npy"), vol.shape)
