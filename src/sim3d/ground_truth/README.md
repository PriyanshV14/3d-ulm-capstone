# 3D ULM ground truth — step 1 (simple Y-shaped vessel + bubble tracks)

Coordinates (SI units: m, s, m/s). BUFF convention, same as cross_tube.m / ULTRA-SR:
x = lateral, y = elevation (out of the imaging plane), z = depth.
Frames are 0-based, 50 Hz, 500 frames (matches ULTRA-SR net_003 metadata).
Note: the 2D file gt_scat_inside.txt is 1-based; this one is 0-based.

Vessel: one trunk (210 um dia) that splits once into two branches (167 um dia), ~24 mm total
centre-line length. Upper branch rises toward +x/+y/-z, lower branch heads to -y/+z.
Everything lies in x [-9, 9.6], y [-2.6, 2.4], z [18, 23.8] mm, inside the 2D field of view
(x +-10 mm, z 10..30 mm) and inside the L11-4V elevation aperture (+-2.5 mm).

| file | contents |
|---|---|
| gt_tracks.csv | one row per bubble per frame: f_id, bubble_id, x, y, z, vx, vy, vz, edge_id, rho, theta |
| gt_edges.csv | vessel segments: edge_id, x0,y0,z0, x1,y1,z1, radius, mean_vel, flow, length |
| gt_vessel.stl | ground-truth vessel surface (marching cubes, outward normals, metres) |
| gt_vessel_mask.npz | boolean voxel mask (mask, origin, voxel) — 25 um voxels |
| params.json | all generation parameters |
| gt_overview.png | sanity plots |

* vx,vy,vz = exact instantaneous velocity (parabolic Poiseuille profile: 2*mean*(1-rho^2) along the vessel).
* rho = radial position / vessel radius (0 = centre line, bubbles kept within 0.9).
* bubble_id is stable across frames -> tracking ground truth.
* Trunk peak speed 50 mm/s; branches can be faster/slower depending on flow split.
* Injection 30 bubbles/s -> ~22 bubbles in the vessel per frame (~0.9 per mm of vessel).

Regenerate: python3 -I make_gt_vessel.py --buff-netgen <path to buff/net_gen> --out out
            (--seed, --inject-rate, --deeper-bif-per-mm for more branching, --half-size-mm ...)
Checks:     python3 -I check_gt.py out
