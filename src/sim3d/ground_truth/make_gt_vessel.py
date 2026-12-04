"""
Step 1 of the 3D ULM ground-truth dataset (BUFF net_gen based).

Generates
  * a branching 3D vessel tree (Murray's-law radii, Poiseuille flow),
  * moving microbubble tracks with exact per-frame ground truth,
  * a ground-truth vessel surface (STL) + voxel mask.

Coordinates follow the BUFF/Field II convention used in cross_tube.m:
  x = lateral, y = elevation (out of the imaging plane), z = depth.   All SI units.

Run:  python3 -I make_gt_vessel.py --buff-netgen <.../buff/net_gen> --out out
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--buff-netgen", required=True,
                help="folder that CONTAINS the inner 'net_gen' python package")
ap.add_argument("--out", default="out")
ap.add_argument("--seed", type=int, default=1)
# geometry (defaults: sized for the L11-4V, around the 25 mm elevation focus)
ap.add_argument("--center-mm", type=float, nargs=3, default=[0.0, 0.0, 25.0])
ap.add_argument("--half-size-mm", type=float, nargs=3, default=[8.0, 3.0, 7.0])
ap.add_argument("--trunk-diameter-um", type=float, default=210.0,
                help="210 um matches the tubes in cross_tube.m")
ap.add_argument("--max-level", type=int, default=4)
# flow / bubbles
ap.add_argument("--peak-vel-mm-s", type=float, default=30.0,
                help="peak (centre-line) velocity in the trunk; cross_tube.m uses 30 mm/s")
ap.add_argument("--frame-rate-hz", type=float, default=100.0)
ap.add_argument("--nframes", type=int, default=500)
ap.add_argument("--preroll-s", type=float, default=6.0,
                help="bubbles are injected this long before frame 0 so the tree starts filled")
ap.add_argument("--inject-rate", type=float, default=100.0,
                help="bubbles per second entering the inlet (sets concentration)")
# mesh
ap.add_argument("--voxel-um", type=float, default=25.0)
args = ap.parse_args()

sys.path.insert(0, args.buff_netgen)
from net_gen.BaseVesselTree import BaseVesselTree          # noqa: E402
from net_gen.flow import solve                              # noqa: E402
from net_gen.network import get_track_prob                  # noqa: E402

rng = np.random.default_rng(args.seed)
np.random.seed(args.seed)           # BUFF's tree code uses the global numpy RNG
import random                       # noqa: E402
random.seed(args.seed)

mm, um = 1e-3, 1e-6
center = np.array(args.center_mm) * mm
half = np.array(args.half_size_mm) * mm
dt = 1.0 / args.frame_rate_hz
os.makedirs(args.out, exist_ok=True)


# --------------------------------------------------------------------------
# 1. Vessel tree
# --------------------------------------------------------------------------
class Tree(BaseVesselTree):
    """Trunk running mostly along +x (lateral), branching into y and z."""

    def __init__(self):
        super().__init__()
        self.angle_span = 3.0                 # deg, per-step tortuosity
        self.bif_ang1 = (10.0, 35.0)          # deg
        self.bif_ang2 = (10.0, 35.0)
        self.edge_len = 100 * um
        self.target_d = np.array([1.0, 0.0, 0.0])
        self.factor = 0.5                     # pull of branches back toward +x
        self.steps_per_mm = int(round(mm / self.edge_len))

    def edge_step_f(self, n, d, e1, e2, r, lvl):
        return self.edge_len

    def inside_f(self, n, d, e1, e2, r, lvl):
        return bool(np.all(np.abs(n.pos - center) < half)) and r > 5 * um \
            and lvl <= args.max_level

    def bif_occurs_f(self, n, d, e1, e2, r, lvl):
        if lvl == 0:
            return n.id == 3 * self.steps_per_mm        # first split 3 mm in
        return np.random.rand() <= 0.25 / self.steps_per_mm  # ~0.25 splits / mm

    def r_decay_f(self, n, d, e1, e2, r, lvl):
        return r

    def rot_f(self, n, d, e1, e2, r, lvl):
        a1 = (np.random.rand() - 0.5) * self.angle_span
        a2 = (np.random.rand() - 0.5) * self.angle_span
        d, e2 = self.rotate(d, e1, a1), self.rotate(e2, e1, a1)
        d, e1 = self.rotate(d, e2, a2), self.rotate(e1, e2, a2)
        # gentle pull toward the target direction so the tree stays in the box
        b_e1, b_e2, b_d = (np.dot(self.target_d, v) for v in (e1, e2, d))
        g1 = -np.arctan2(b_e2, b_d) * self.factor * 0.02
        d, e2 = self.rotate(d, e1, np.rad2deg(g1)), self.rotate(e2, e1, np.rad2deg(g1))
        b_e1, b_d = np.dot(self.target_d, e1), np.dot(self.target_d, d)
        g2 = np.arctan2(b_e1, b_d) * self.factor * 0.02
        d, e1 = self.rotate(d, e2, np.rad2deg(g2)), self.rotate(e1, e2, np.rad2deg(g2))
        return d, e1, e2

    def bif_r_decay_f(self, n, d, e1, e2, r, lvl):
        bif_r = r / 2 ** (1 / 3)        # Murray's law, symmetric split
        return bif_r, bif_r

    def bif_rot_f(self, n, d, e1, e2, r, lvl):
        s = lambda: (-1) ** (np.random.rand() > 0.5)
        a1 = np.random.uniform(*self.bif_ang1) * s()
        a2 = np.random.uniform(*self.bif_ang2) * s()
        # branch
        bd, be2 = self.rotate(d, e1, a1), self.rotate(e2, e1, a1)
        bd, be1 = self.rotate(bd, be2, a2), self.rotate(e1, be2, a2)
        # parent continues, tilted the opposite way (keeps the pair symmetric)
        od, oe2 = self.rotate(d, e1, -a1), self.rotate(e2, e1, -a1)
        od, oe1 = self.rotate(od, oe2, -a2), self.rotate(e1, oe2, -a2)
        return od, oe1, oe2, bd, be1, be2


tree = Tree()
d0 = np.array([1.0, 0.0, 0.0])
e1_0 = np.array([0.0, 1.0, 0.0])
e2_0 = np.array([0.0, 0.0, 1.0])
inlet = center - np.array([half[0] * 0.95, 0.0, 0.0])
net = tree.generate(inlet, d0, e1_0, e2_0, args.trunk_diameter_um / 2 * um)

assert all(n.id == i for i, n in enumerate(net.nodes)), "node id != index"
assert all(e.id == i for i, e in enumerate(net.edges)), "edge id != index"
print(f"tree: {len(net.nodes)} nodes, {len(net.edges)} edges")

# --------------------------------------------------------------------------
# 2. Flow (Hagen-Poiseuille network solve), then scale to the requested speed
# --------------------------------------------------------------------------
inout = [n.id for n in net.nodes if len(n.edges) == 1]
p = np.zeros(len(net.nodes))
p[0] = 10.0
solve(net, preset_p=p, preset_idx=inout, visc=4e-3)

trunk = net.edges[0]
scale = (args.peak_vel_mm_s * mm / 2.0) / trunk.vel       # mean = peak / 2
for e in net.edges:
    e.vel *= scale          # mean axial velocity [m/s]
    e.q *= scale
print(f"trunk mean velocity {trunk.vel*1e3:.2f} mm/s (peak {2*trunk.vel*1e3:.1f})")
assert all(e.vel > 0 for e in net.edges), "flow direction problem"

# --------------------------------------------------------------------------
# 3. Bubble tracks with exact ground truth
# --------------------------------------------------------------------------
tracks = net.tracks()
w = np.array([get_track_prob(t) for t in tracks])
print(f"{len(tracks)} inlet-to-outlet tracks, probability sum {w.sum():.4f}")
w = w / w.sum()

unit_dir = {e.id: e.dir / e.length for e in net.edges}
n_pre = int(round(args.preroll_s / dt))
n_total = n_pre + args.nframes

# Poisson injection times (in frames, relative to the start of pre-roll)
t, inj = 0.0, []
while True:
    t += rng.exponential(1.0 / args.inject_rate)
    if t / dt >= n_total:
        break
    inj.append(t / dt)

rows = []   # f_id, bub_id, x,y,z, vx,vy,vz, edge_id, rho, theta
for bid, tinj in enumerate(inj):
    tr = tracks[rng.choice(len(tracks), p=w)]
    rho = 0.9 * math.sqrt(rng.random())        # uniform over the lumen area
    theta = 2 * math.pi * rng.random()
    # first frame at/after the injection time, relative to frame 0; by then the bubble
    # has already travelled for (1-frac) of a frame
    f = int(math.floor(tinj)) + 1 - n_pre
    frac = tinj - math.floor(tinj)
    k = 0
    s = (1.0 - frac) * 2.0 * tr[0].vel * (1.0 - rho ** 2) * dt
    while True:
        # move onto the correct edge first (the starting offset can span several 100 um edges)
        while k < len(tr) and s >= tr[k].length:
            ratio = tr[k + 1].vel / tr[k].vel if k + 1 < len(tr) else 1.0
            s = (s - tr[k].length) * ratio
            k += 1
        if k >= len(tr) or f >= args.nframes:
            break
        e = tr[k]
        u = unit_dir[e.id]
        c, sn = math.cos(theta), math.sin(theta)
        r_off = e.r * rho * (c * e.e1 + sn * e.e2)
        pos = e.nodes[0].pos + s * u + r_off
        v_ax = 2.0 * e.vel * (1.0 - rho ** 2)
        if f >= 0 and f < args.nframes:
            vel = v_ax * u
            rows.append((f, bid, *pos, *vel, e.id, rho, theta))
        s += v_ax * dt
        f += 1

tab = np.array(rows)
tab = tab[np.lexsort((tab[:, 1], tab[:, 0]))]
# make bubble ids contiguous
_, inv = np.unique(tab[:, 1], return_inverse=True)
tab[:, 1] = inv
print(f"{len(np.unique(tab[:,1]))} bubbles appear in frames 0..{args.nframes-1}, "
      f"{len(tab)} localisation events, {len(tab)/args.nframes:.1f} bubbles/frame")

np.savetxt(
    os.path.join(args.out, "gt_tracks.csv"), tab,
    delimiter=",", comments="",
    header="f_id,bubble_id,x,y,z,vx,vy,vz,edge_id,rho,theta",
    fmt=["%d", "%d"] + ["%.9e"] * 6 + ["%d", "%.6f", "%.6f"],
)

# vessel structure table
est = np.array([[e.id, *e.nodes[0].pos, *e.nodes[1].pos, e.r, e.vel, e.q, e.length]
                for e in net.edges])
np.savetxt(os.path.join(args.out, "gt_edges.csv"), est, delimiter=",", comments="",
           header="edge_id,x0,y0,z0,x1,y1,z1,radius,mean_vel,flow,length",
           fmt=["%d"] + ["%.9e"] * 10)

# --------------------------------------------------------------------------
# 4. Ground-truth vessel surface: analytic field -> voxel mask + marching cubes
# --------------------------------------------------------------------------
from skimage.measure import marching_cubes   # noqa: E402
from stl import mesh as stlmesh              # noqa: E402

h = args.voxel_um * um
P0 = est[:, 1:4]
P1 = est[:, 4:7]
R = est[:, 7]
lo = np.minimum(P0, P1).min(0) - R.max() - 4 * h
hi = np.maximum(P0, P1).max(0) + R.max() + 4 * h
shape = np.ceil((hi - lo) / h).astype(int) + 1
print(f"voxel grid {tuple(shape)} = {np.prod(shape)/1e6:.0f} M voxels at {args.voxel_um} um")
field = np.full(shape, -1e-3, dtype=np.float32)    # = max_over_edges(r - dist_to_axis)

for a, b, r in zip(P0, P1, R):
    bb_lo = np.floor((np.minimum(a, b) - r - 2 * h - lo) / h).astype(int)
    bb_hi = np.ceil((np.maximum(a, b) + r + 2 * h - lo) / h).astype(int) + 1
    bb_lo = np.maximum(bb_lo, 0)
    bb_hi = np.minimum(bb_hi, shape)
    gx, gy, gz = (lo[i] + h * np.arange(bb_lo[i], bb_hi[i]) for i in range(3))
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    ab = b - a
    L2 = ab @ ab
    tt = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1] + (Z - a[2]) * ab[2]) / L2, 0, 1)
    dist = np.sqrt((X - a[0] - tt * ab[0]) ** 2 + (Y - a[1] - tt * ab[1]) ** 2
                   + (Z - a[2] - tt * ab[2]) ** 2)
    sl = tuple(slice(bb_lo[i], bb_hi[i]) for i in range(3))
    field[sl] = np.maximum(field[sl], (r - dist).astype(np.float32))

mask = field > 0
np.savez_compressed(os.path.join(args.out, "gt_vessel_mask.npz"),
                    mask=mask, origin=lo, voxel=h)

verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(h, h, h))
verts += lo
m = stlmesh.Mesh(np.zeros(faces.shape[0], dtype=stlmesh.Mesh.dtype))
m.vectors[:] = verts[faces[:, ::-1]]      # flip winding -> outward-facing normals
m.save(os.path.join(args.out, "gt_vessel.stl"))
print(f"STL: {len(faces)} triangles")

with open(os.path.join(args.out, "params.json"), "w") as fh:
    json.dump({**vars(args), "n_nodes": len(net.nodes), "n_edges": len(net.edges),
               "n_tracks": len(tracks), "frames_zero_based": True,
               "units": "SI (m, s, m/s)", "axes": "x lateral, y elevation, z depth"},
              fh, indent=2)
print("done")
