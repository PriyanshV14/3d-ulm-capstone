import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

# =============================================================================
# ULM VISUALIZATION — REPRESENTATIVE MODERATE ROI
# =============================================================================
# This version uses a 4 x 4 mm ROI (less zoomed) and deliberately selects a
# region whose local precision/recall is reasonably representative of the
# whole-frame result, rather than simply selecting the region with the highest
# local F1. This avoids a visually misleading "perfect" ROI.
#
# The search is mildly biased toward a preferred area (PREFERRED_CENTER_X/Z).
# =============================================================================

# Folder with gt_scat_inside.txt
DATA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "ultrasr_hf")

# "radial" or "gaussian"; file names as written by ulm2d_radial_symmetry.py / ulm2d_gaussian_fit.py
METHOD = "gaussian"
PICKLE_NAMES = {"radial": "simu2_tracking_state_radial.pkl", "gaussian": "simu2_tracking_gaussian.pkl"}
# .pkl files written by the 2D pipeline scripts to out_2d/
RESULTS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "out_2d")
PICKLE_PATH = os.path.join(RESULTS_FOLDER, PICKLE_NAMES[METHOD])
GT_PATH = os.path.join(DATA_FOLDER, "gt_scat_inside.txt")
OUTPUT_FOLDER = os.path.join(RESULTS_FOLDER, "visualizations")

FRAME_NUMBER = 127
FRAME_INDEX = FRAME_NUMBER - 1

# Less zoomed than before.
ROI_WIDTH_MM = 4.0
ROI_HEIGHT_MM = 4.0

SEARCH_RADIUS_MM = 0.106
ROI_GRID_STEP_MM = 0.25

MIN_MATCHES = 10
MIN_GT = 12
MIN_DETECTED = 10

# Preferred ROI centre (mm).
PREFERRED_CENTER_X = -2.2
PREFERRED_CENTER_Z = 20.8

# How strongly to prefer a region near the preferred centre.
LOCATION_SIGMA_MM = 2.0


def load_gt(gt_path):
    with open(gt_path, "r") as f:
        ncols = len(f.readline().strip().split(","))

    cols = ["frame", "bubble_id", "x_m", "y_m", "z_m", "extra_m"][:ncols]
    gt = pd.read_csv(gt_path, sep=",", header=None, names=cols)

    gt["x_mm"] = gt["x_m"] * 1000.0
    gt["z_mm"] = gt["z_m"] * 1000.0
    gt["frame"] = gt["frame"].astype(int) - 1
    gt["bubble_id"] = gt["bubble_id"].astype(int)
    return gt


def display_limits(img):
    vals = img[np.isfinite(img)]
    if vals.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(vals, [1, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def one_to_one_matches(pred_x, pred_z, gt_x, gt_z, radius_mm):
    if len(pred_x) == 0 or len(gt_x) == 0:
        return []

    pred = np.column_stack((pred_x, pred_z))
    gt = np.column_stack((gt_x, gt_z))

    cost = cdist(pred, gt)
    LARGE = 1e9
    cost[cost > radius_mm] = LARGE

    rows, cols = linear_sum_assignment(cost)

    matches = []
    for r, c in zip(rows, cols):
        if cost[r, c] <= radius_mm:
            matches.append((r, c, cost[r, c]))

    return matches


def score_roi(cx, cz, pred_x, pred_z, gt_x, gt_z, global_p, global_r):
    half_w = ROI_WIDTH_MM / 2.0
    half_h = ROI_HEIGHT_MM / 2.0

    x0, x1 = cx - half_w, cx + half_w
    z0, z1 = cz - half_h, cz + half_h

    pred_inside = (
        (pred_x >= x0) & (pred_x <= x1) &
        (pred_z >= z0) & (pred_z <= z1)
    )
    gt_inside = (
        (gt_x >= x0) & (gt_x <= x1) &
        (gt_z >= z0) & (gt_z <= z1)
    )

    pxi = pred_x[pred_inside]
    pzi = pred_z[pred_inside]
    gxi = gt_x[gt_inside]
    gzi = gt_z[gt_inside]

    matches = one_to_one_matches(pxi, pzi, gxi, gzi, SEARCH_RADIUS_MM)

    n_pred = len(pxi)
    n_gt = len(gxi)
    n_match = len(matches)

    if n_pred == 0 or n_gt == 0 or n_match < MIN_MATCHES:
        return None

    precision = n_match / n_pred
    recall = n_match / n_gt
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    # Prefer local statistics reasonably close to the whole-frame result.
    metric_distance = (
        2.0 * abs(precision - global_p)
        + 2.0 * abs(recall - global_r)
        + 1.0 * abs(f1 - (2*global_p*global_r/(global_p+global_r)))
    )

    # Prefer the preferred centre slightly, without forcing it.
    spatial_distance = np.sqrt(
        (cx - PREFERRED_CENTER_X)**2 +
        (cz - PREFERRED_CENTER_Z)**2
    )
    spatial_score = np.exp(
        -(spatial_distance ** 2) / (2.0 * LOCATION_SIGMA_MM ** 2)
    )

    # Mild preference for more actual matched pairs.
    match_score = min(n_match, 20) / 20.0

    # High metric representativeness + reasonable number of matches + desired
    # location. Lower metric_distance is better.
    score = (
        -5.0 * metric_distance
        + 0.8 * match_score
        + 0.7 * spatial_score
    )

    return {
        "cx": cx,
        "cz": cz,
        "x0": x0,
        "x1": x1,
        "z0": z0,
        "z1": z1,
        "n_pred": n_pred,
        "n_gt": n_gt,
        "n_match": n_match,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "score": score,
        "metric_distance": metric_distance,
        "spatial_score": spatial_score,
        "pred_inside": pred_inside,
        "gt_inside": gt_inside,
    }


def choose_roi(pred_x, pred_z, gt_x, gt_z):
    global_matches = one_to_one_matches(
        pred_x, pred_z, gt_x, gt_z, SEARCH_RADIUS_MM
    )
    global_p = len(global_matches) / len(pred_x)
    global_r = len(global_matches) / len(gt_x)
    global_f1 = (
        2.0 * global_p * global_r / (global_p + global_r)
        if global_p + global_r > 0 else 0.0
    )

    x_min = -10.0 + ROI_WIDTH_MM / 2.0
    x_max = 10.0 - ROI_WIDTH_MM / 2.0
    z_min = 10.0 + ROI_HEIGHT_MM / 2.0
    z_max = 30.0 - ROI_HEIGHT_MM / 2.0

    candidates = []

    xs = np.arange(x_min, x_max + 1e-9, ROI_GRID_STEP_MM)
    zs = np.arange(z_min, z_max + 1e-9, ROI_GRID_STEP_MM)

    for cx in xs:
        for cz in zs:
            r = score_roi(
                cx, cz,
                pred_x, pred_z,
                gt_x, gt_z,
                global_p, global_r
            )
            if r is not None:
                candidates.append(r)

    if not candidates:
        raise RuntimeError(
            "No representative ROI found. Lower MIN_MATCHES/MIN_GT/"
            "MIN_DETECTED or enlarge the ROI."
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)

    print("\nRepresentative ROI candidates:")
    for i, r in enumerate(candidates[:10], 1):
        print(
            f"{i:>2}. center=({r['cx']:.2f}, {r['cz']:.2f}) | "
            f"GT={r['n_gt']:>2} | Det={r['n_pred']:>2} | "
            f"Match={r['n_match']:>2} | "
            f"P={100*r['precision']:.1f}% | "
            f"R={100*r['recall']:.1f}% | "
            f"F1={100*r['f1']:.1f}% | "
            f"score={r['score']:.2f}"
        )

    return candidates[0], global_p, global_r, global_f1


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    if not os.path.exists(PICKLE_PATH):
        raise FileNotFoundError(f"Pickle not found:\n{PICKLE_PATH}")

    with open(PICKLE_PATH, "rb") as f:
        state = pickle.load(f)

    gt = load_gt(GT_PATH)

    H = int(state["H"])
    W = int(state["W"])
    localized_pts = np.asarray(state["localized_pts"])

    if FRAME_NUMBER == 127:
        raw = state["raw_frame_127"]
        svd = state["svd_frame_127"]
    elif FRAME_NUMBER == 200:
        raw = state["raw_frame_200"]
        svd = state["svd_frame_200"]
    else:
        raise ValueError("Only saved frames 127 and 200 are available.")

    pixel_width_mm = 20.0 / (W - 1)
    pixel_height_mm = 20.0 / (H - 1)

    pred_mask = localized_pts[:, 3].astype(int) == FRAME_INDEX
    pred_pts = localized_pts[pred_mask]

    pred_x_mm = pred_pts[:, 2] * pixel_width_mm - 10.0
    pred_z_mm = pred_pts[:, 1] * pixel_height_mm + 10.0

    gt_f = gt[gt["frame"] == FRAME_INDEX]
    gt_x_mm = gt_f["x_mm"].to_numpy()
    gt_z_mm = gt_f["z_mm"].to_numpy()

    roi, global_p, global_r, global_f1 = choose_roi(
        pred_x_mm, pred_z_mm, gt_x_mm, gt_z_mm
    )

    print("\n" + "=" * 80)
    print(f"{METHOD.upper()} VISUALIZATION - FRAME {FRAME_NUMBER}")
    print("=" * 80)
    print(f"Detected/localized points : {len(pred_pts):,}")
    print(f"Ground-truth points       : {len(gt_f):,}")
    print(
        f"Global P / R / F1        : "
        f"{100*global_p:.2f}% / {100*global_r:.2f}% / {100*global_f1:.2f}%"
    )
    print(
        f"Selected ROI center       : "
        f"X={roi['cx']:.2f} mm, Z={roi['cz']:.2f} mm"
    )
    print(
        f"Selected ROI size         : "
        f"{ROI_WIDTH_MM:.1f} x {ROI_HEIGHT_MM:.1f} mm"
    )
    print(
        f"ROI GT / Det / Matches    : "
        f"{roi['n_gt']} / {roi['n_pred']} / {roi['n_match']}"
    )
    print(
        f"ROI P / R / F1            : "
        f"{100*roi['precision']:.1f}% / "
        f"{100*roi['recall']:.1f}% / "
        f"{100*roi['f1']:.1f}%"
    )

    pred_roi = roi["pred_inside"]
    gt_roi = roi["gt_inside"]

    extent = [-10.0, 10.0, 10.0, 30.0]
    raw_lo, raw_hi = display_limits(raw)
    svd_lo, svd_hi = display_limits(svd)

    # -------------------------------------------------------------------------
    # 1. RAW VS SVD
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    axes[0].imshow(
        raw, cmap="gray",
        vmin=raw_lo, vmax=raw_hi,
        extent=extent, aspect="auto", origin="lower"
    )
    axes[0].set_title(f"Raw Frame {FRAME_NUMBER}")
    axes[0].set_xlabel("X (mm)")
    axes[0].set_ylabel("Z (mm)")

    axes[1].imshow(
        svd, cmap="gray",
        vmin=svd_lo, vmax=svd_hi,
        extent=extent, aspect="auto", origin="lower"
    )
    axes[1].set_title(f"SVD-Filtered Frame {FRAME_NUMBER}")
    axes[1].set_xlabel("X (mm)")
    axes[1].set_ylabel("Z (mm)")

    fig.suptitle(f"ULM Pre-processing — {METHOD.capitalize()}", fontsize=14)
    fig.tight_layout()

    out1 = os.path.join(
        OUTPUT_FOLDER, f"{METHOD}_Raw_vs_SVD_Frame_{FRAME_NUMBER}.png"
    )
    fig.savefig(out1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 2. FULL FRAME WITH ROI
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(
        svd, cmap="gray",
        vmin=svd_lo, vmax=svd_hi,
        extent=extent, aspect="auto", origin="lower"
    )

    ax.scatter(
        pred_x_mm, pred_z_mm,
        s=14, c="lime", edgecolors="none", alpha=0.8,
        label=f"Detected ({len(pred_x_mm):,})"
    )
    ax.scatter(
        gt_x_mm, gt_z_mm,
        s=20, facecolors="none", edgecolors="red",
        linewidths=0.9, alpha=0.85,
        label=f"Ground Truth ({len(gt_x_mm):,})"
    )

    ax.add_patch(
        Rectangle(
            (roi["x0"], roi["z0"]),
            ROI_WIDTH_MM, ROI_HEIGHT_MM,
            fill=False, edgecolor="red", linewidth=2.0
        )
    )

    ax.set_xlim(-10, 10)
    ax.set_ylim(10, 30)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Z (mm)")
    ax.set_title(
        f"Frame {FRAME_NUMBER}: Detection vs Ground Truth — "
        f"{METHOD.capitalize()}"
    )
    ax.legend(loc="upper right")
    fig.tight_layout()

    out2 = os.path.join(
        OUTPUT_FOLDER, f"{METHOD}_Detection_vs_GT_Frame_{FRAME_NUMBER}.png"
    )
    fig.savefig(out2, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 3. MODERATE REPRESENTATIVE ROI
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(
        svd, cmap="gray",
        vmin=svd_lo, vmax=svd_hi,
        extent=extent, aspect="equal", origin="lower"
    )

    ax.scatter(
        pred_x_mm[pred_roi], pred_z_mm[pred_roi],
        s=42, c="lime", edgecolors="black", linewidths=0.35,
        label="Detected", zorder=3
    )
    ax.scatter(
        gt_x_mm[gt_roi], gt_z_mm[gt_roi],
        s=52, facecolors="none", edgecolors="red",
        linewidths=1.2, label="Ground Truth", zorder=4
    )

    ax.set_xlim(roi["x0"], roi["x1"])
    ax.set_ylim(roi["z0"], roi["z1"])
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Z (mm)")
    ax.set_title(
        f"Representative ROI — Frame {FRAME_NUMBER}\n"
        f"GT={roi['n_gt']}, Det={roi['n_pred']}, Match={roi['n_match']} | "
        f"ROI P={100*roi['precision']:.1f}%, "
        f"R={100*roi['recall']:.1f}%"
    )
    ax.legend(loc="upper right")
    fig.tight_layout()

    out3 = os.path.join(
        OUTPUT_FOLDER,
        f"{METHOD}_Representative_ROI_Frame_{FRAME_NUMBER}.png"
    )
    fig.savefig(out3, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved:")
    print(out1)
    print(out2)
    print(out3)
    print("=" * 80)


if __name__ == "__main__":
    main()
