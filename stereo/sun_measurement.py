"""
Distance, diameter & surface velocity estimation for the sun globe
using stereo cameras.

For each stereo frame: rectify, find the sun in both images (adaptive HSV),
compute depth from centre disparity, then measure:
  - Distance to sun bottom (Z - R)
  - Diameter from ellipse axes (trig projection, averaged L+R)
  - 10-axis radii from mask contour (radius consistency / circularity)
  - 3D sphere fit diameter
  - (--velocity) Angular velocity from optical flow, surface linear velocity
    at various latitudes

Run:
  python -m stereo.sun_measurement --left left.mp4 --right right.mp4
  python -m stereo.sun_measurement --left left.mp4 --right right.mp4 --velocity
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from stereo.depth import (rectify_pair, compute_disparity, segment_globe,
                          fit_sphere, T, IMG_SIZE)


# ---------------------------------------------------------------------------
# 10-axis ray-cast measurement
# ---------------------------------------------------------------------------

def _walk_ray(binary, cx, cy, theta, w, h, max_steps=1000):
    """Walk outward from (cx, cy) along angle theta until mask goes 0."""
    dx = np.cos(theta)
    dy = np.sin(theta)
    r = 0
    for step in range(1, max_steps):
        px = int(round(cx + step * dx))
        py = int(round(cy + step * dy))
        if px < 0 or px >= w or py < 0 or py >= h:
            break
        if binary[py, px] == 0:
            break
        r = step
    return r


def measure_radii(mask, center, n_axes=10):
    """Cast rays at n_axes angles from center, measure radius in both directions.

    Returns list of dicts: angle_deg, r_pos, r_neg, diameter.
    """
    h, w = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    cx, cy = center
    results = []
    for i in range(n_axes):
        theta = np.pi * i / n_axes
        r_pos = _walk_ray(binary, cx, cy, theta, w, h)
        r_neg = _walk_ray(binary, cx, cy, theta + np.pi, w, h)
        results.append(dict(
            angle_deg=np.degrees(theta),
            r_pos=r_pos, r_neg=r_neg,
            diameter=r_pos + r_neg,
        ))
    return results


# ---------------------------------------------------------------------------
# Per-frame processing
# ---------------------------------------------------------------------------

def bottom_distance(img_l, img_r):
    """Process a single stereo pair. Returns dict of measurements or None."""
    if img_l.shape[:2][::-1] != IMG_SIZE:
        img_l = cv2.resize(img_l, IMG_SIZE)
        img_r = cv2.resize(img_r, IMG_SIZE)

    rect_l, rect_r, Q, P1, _ = rectify_pair(img_l, img_r)
    f = P1[0, 0]

    # Segment sun in both rectified images
    ell_l, mask_l = segment_globe(rect_l, sun_mode=True)
    ell_r, _ = segment_globe(rect_r, sun_mode=True)
    if ell_l is None or ell_r is None:
        return None

    # Trigonometric depth & size from ellipse centres
    centre_disp = ell_l[0][0] - ell_r[0][0]
    if centre_disp <= 0:
        return None
    Z = f * np.linalg.norm(T) / centre_disp
    r_px = (sum(ell_l[1]) + sum(ell_r[1])) / 8
    R = Z * np.sin(np.arctan(r_px / f))
    ax1_px = (ell_l[1][0] + ell_r[1][0]) / 2
    ax2_px = (ell_l[1][1] + ell_r[1][1]) / 2
    A1 = 2 * Z * np.sin(np.arctan(ax1_px / 2 / f))
    A2 = 2 * Z * np.sin(np.arctan(ax2_px / 2 / f))

    # 10-axis radii from left mask contour
    M = cv2.moments((mask_l > 0).astype(np.uint8))
    if M["m00"] > 0:
        centroid = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
    else:
        centroid = (int(ell_l[0][0]), int(ell_l[0][1]))
    radii_px = measure_radii(mask_l, centroid, n_axes=10)

    # Convert pixel radii to mm using averaged L+R scale
    avg_r_px = (ax1_px + ax2_px) / 4
    avg_r_mm = Z * np.sin(np.arctan(avg_r_px / f))
    mm_per_px = avg_r_mm / avg_r_px if avg_r_px > 0 else Z / f

    radii_mm = []
    for r in radii_px:
        radii_mm.append(dict(
            angle_deg=r['angle_deg'],
            r_pos_mm=r['r_pos'] * mm_per_px,
            r_neg_mm=r['r_neg'] * mm_per_px,
            diameter_mm=r['diameter'] * mm_per_px,
        ))

    diameters_mm = np.array([r['diameter_mm'] for r in radii_mm])
    mean_d = diameters_mm.mean()
    circularity = 1 - (diameters_mm.std() / mean_d) if mean_d > 0 else 0

    # 3D sphere fitting via disparity map
    disparity = compute_disparity(rect_l, rect_r)
    points_3d = cv2.reprojectImageTo3D(disparity, Q)
    sphere = fit_sphere(points_3d, mask_l, disparity)
    sph_R = sphere[1] if sphere is not None else None

    return dict(
        bottom_dist=Z - R, diameter=2 * R, A1=A1, A2=A2, sph_R=sph_R,
        Z=Z, radii_px=radii_px, radii_mm=radii_mm,
        mean_diameter_mm=float(mean_d), circularity=float(circularity),
        centroid=centroid, mask=mask_l, rect_l=rect_l, ell_l=ell_l,
    )


def frames(path):
    if path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
        yield cv2.imread(path)
        return
    cap = cv2.VideoCapture(path)
    while True:
        ok, img = cap.read()
        if not ok:
            return
        yield img


# ---------------------------------------------------------------------------
# Visualisation (saved to file, not shown)
# ---------------------------------------------------------------------------

def _save_single_vis(result, out_path):
    """Save image with 10 diameter lines + polar plot."""
    img_bgr = result['rect_l']
    mask = result['mask']
    ell = result['ell_l']
    radii = result['radii_px']
    centroid = result['centroid']
    (cx, cy) = centroid

    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122, polar=True)

    # Left: image with diameter lines
    vis = img_bgr.copy()
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 1)

    cmap = plt.cm.hsv
    for i, r in enumerate(radii):
        color_rgb = cmap(i / len(radii))[:3]
        color_bgr = tuple(int(c * 255) for c in reversed(color_rgb))
        theta = np.radians(r['angle_deg'])
        p1 = (int(cx + r['r_pos'] * np.cos(theta)),
              int(cy + r['r_pos'] * np.sin(theta)))
        p2 = (int(cx - r['r_neg'] * np.cos(theta)),
              int(cy - r['r_neg'] * np.sin(theta)))
        cv2.line(vis, p1, p2, color_bgr, 2)
    cv2.circle(vis, centroid, 4, (0, 0, 255), -1)

    ax1.imshow(vis[:, :, ::-1])
    ax1.set_title(f"10-axis diameters — circ={result['circularity']:.3f}")
    ax1.axis("off")

    # Right: polar plot
    angles_pos = [np.radians(r['angle_deg']) for r in radii]
    angles_neg = [np.radians(r['angle_deg']) + np.pi for r in radii]
    r_pos = [r['r_pos'] for r in radii]
    r_neg = [r['r_neg'] for r in radii]
    all_angles = angles_pos + angles_neg + [angles_pos[0]]
    all_radii = r_pos + r_neg + [r_pos[0]]

    ax2.plot(all_angles, all_radii, 'b-o', markersize=4)
    ax2.fill(all_angles, all_radii, alpha=0.15)
    mean_r = np.mean(r_pos + r_neg)
    theta_circle = np.linspace(0, 2 * np.pi, 100)
    ax2.plot(theta_circle, [mean_r] * 100, 'r--', alpha=0.5,
             label=f"mean r={mean_r:.0f}px")
    ax2.set_title("Radii polar plot")
    ax2.legend(loc='lower right', fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out_path}")


def _save_video_summary(all_results, out_path):
    """Save averaged 10-axis polar plot + per-frame diameter time series."""
    n_axes = 10
    n_frames = len(all_results)

    # Collect all radii_mm across frames into (n_frames, n_axes) arrays
    all_diams = np.array([[r['diameter_mm'] for r in res['radii_mm']]
                          for res in all_results])  # (n_frames, n_axes)
    angles_deg = np.array([all_results[0]['radii_mm'][i]['angle_deg']
                           for i in range(n_axes)])

    mean_diams = all_diams.mean(axis=0)
    std_diams = all_diams.std(axis=0)
    mean_radii = mean_diams / 2  # for polar plot

    # Also collect per-axis r_pos and r_neg averaged in mm
    all_r_pos = np.array([[r['r_pos_mm'] for r in res['radii_mm']]
                          for res in all_results])
    all_r_neg = np.array([[r['r_neg_mm'] for r in res['radii_mm']]
                          for res in all_results])
    mean_r_pos = all_r_pos.mean(axis=0)
    mean_r_neg = all_r_neg.mean(axis=0)

    fig = plt.figure(figsize=(18, 6))
    fig.suptitle(f"Multi-axis Diameter — Averaged over {n_frames} frames",
                 fontsize=14, fontweight='bold')

    # 1. Polar plot of averaged radii
    ax1 = fig.add_subplot(131, polar=True)
    angles_pos = np.radians(angles_deg)
    angles_neg = angles_pos + np.pi
    all_ang = list(angles_pos) + list(angles_neg) + [angles_pos[0]]
    all_r = list(mean_r_pos) + list(mean_r_neg) + [mean_r_pos[0]]

    ax1.plot(all_ang, all_r, 'b-o', markersize=4)
    ax1.fill(all_ang, all_r, alpha=0.15)
    overall_mean_r = np.mean(list(mean_r_pos) + list(mean_r_neg))
    theta_circle = np.linspace(0, 2 * np.pi, 100)
    ax1.plot(theta_circle, [overall_mean_r] * 100, 'r--', alpha=0.5,
             label=f"mean r={overall_mean_r:.0f}mm")
    overall_circ = np.mean([r['circularity'] for r in all_results])
    ax1.set_title(f"Mean radii (circ={overall_circ:.3f})")
    ax1.legend(loc='lower right', fontsize=8)

    # 2. Per-axis diameter bar chart with error bars
    ax2 = fig.add_subplot(132)
    x = np.arange(n_axes)
    ax2.bar(x, mean_diams / 1000, yerr=std_diams / 1000, capsize=3,
            color='steelblue', alpha=0.8)
    ax2.axhline(mean_diams.mean() / 1000, color='r', ls='--', alpha=0.5,
                label=f"mean={mean_diams.mean()/1000:.2f}m")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{a:.0f}\u00b0" for a in angles_deg])
    ax2.set_ylabel("Diameter (m)")
    ax2.set_title("Per-axis diameter")
    ax2.legend()

    # 3. Per-frame mean diameter time series
    ax3 = fig.add_subplot(133)
    per_frame_mean = [r['mean_diameter_mm'] / 1000 for r in all_results]
    ax3.plot(per_frame_mean, 'b.-', markersize=3)
    ax3.axhline(np.mean(per_frame_mean), color='r', ls='--', alpha=0.5,
                label=f"mean={np.mean(per_frame_mean):.2f}m")
    ax3.set_xlabel("Frame index")
    ax3.set_ylabel("Mean diameter (m)")
    ax3.set_title("Diameter over time")
    ax3.legend()
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Angular velocity & surface linear velocity (Task 4b)
# ---------------------------------------------------------------------------

_PATCH = 256   # crop size for SIFT matching
_sift = cv2.SIFT_create(nfeatures=800)
_matcher = cv2.BFMatcher()

# SIFT centre mask — ignore the squashed limb
_centre_mask = np.zeros((_PATCH, _PATCH), np.uint8)
cv2.circle(_centre_mask, (_PATCH // 2, _PATCH // 2), int(_PATCH * 0.38), 255, -1)


def _sun_patch(frame, ellipse):
    """Crop and resize the globe region to a fixed square patch."""
    (cx, cy), (w, h), _ = ellipse
    r = max(w, h) / 2
    padded = cv2.copyMakeBorder(frame, _PATCH, _PATCH, _PATCH, _PATCH,
                                cv2.BORDER_CONSTANT)
    x0 = int(cx - r) + _PATCH
    y0 = int(cy - r) + _PATCH
    crop = padded[y0:y0 + int(2 * r), x0:x0 + int(2 * r)]
    return cv2.cvtColor(cv2.resize(crop, (_PATCH, _PATCH)), cv2.COLOR_BGR2GRAY)


def _to_ball(pts, focal, D):
    """Project 2D patch pixels onto the front surface of a unit sphere.

    Parameters
    ----------
    pts : (N, 2) array — pixel coords in the PATCH-sized crop.
    focal : float — focal length rescaled to the crop.
    D : float — camera-to-sphere distance in sphere-radii.

    Returns (N, 3) array of 3D points on the unit sphere.
    """
    rays = np.column_stack([pts - _PATCH / 2, np.full(len(pts), focal)])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    b = rays[:, 2] * D
    dist = b - np.sqrt(np.clip(b ** 2 - (D ** 2 - 1), 0, None))
    return dist[:, None] * rays - np.array([0, 0, D])


def _good_matches(des1, des2):
    """Lowe-ratio filtered SIFT matches."""
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return []
    return [m for m, n in _matcher.knnMatch(des1, des2, k=2)
            if m.distance < 0.75 * n.distance]


def _rotation_angle(old_pts, old_des, new_pts, new_des, focal, D):
    """Kabsch rotation angle (degrees) between two frames on the sphere."""
    good = _good_matches(old_des, new_des)
    if len(good) < 10:
        return None
    A = _to_ball(old_pts[[m.queryIdx for m in good]], focal, D)
    B = _to_ball(new_pts[[m.trainIdx for m in good]], focal, D)
    U, _, Vt = np.linalg.svd(A.T @ B)
    rot = Vt.T @ U.T
    return np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1)))


def estimate_angular_velocity(left_video, right_video, step=1, fps=30.0,
                              max_frames=200):
    """Estimate angular velocity of the sun globe using SIFT + Kabsch rotation.

    For consecutive sampled frames:
      - Rectify stereo pair, segment sun, extract SIFT features on a globe patch
      - Project matched features onto a unit sphere (camera geometry)
      - Use Kabsch SVD to find the 3D rotation angle between frame pairs
      - omega = angle / dt

    Also runs bottom_distance on each frame to get R (mm) from stereo.

    Returns
    -------
    omegas : list of float
        Per-pair angular velocity in deg/s.
    R_mm_values : list of float
        Per-pair sphere radius in mm (from stereo).
    frame_indices : list of int
        Frame index of the first frame in each pair.
    flow_vis : np.ndarray or None
        Last frame with SIFT matches drawn (for visualisation).
    """
    cap_l = cv2.VideoCapture(left_video)
    cap_r = cv2.VideoCapture(right_video)

    omegas = []
    R_mm_values = []
    frame_indices = []
    flow_vis = None

    # State for the previous processed frame
    prev_pts = None
    prev_des = None
    prev_idx = None
    prev_res = None
    # Sphere geometry (computed once from first successful segmentation)
    focal = None
    D = None

    frame_i = 0
    while True:
        ok_l, img_l = cap_l.read()
        ok_r, img_r = cap_r.read()
        if not ok_l or not ok_r:
            break

        if frame_i >= max_frames:
            break

        if frame_i % step != 0:
            frame_i += 1
            continue

        print(f"\r  velocity: frame {frame_i}/{max_frames}...", end="", flush=True)

        if img_l.shape[:2][::-1] != IMG_SIZE:
            img_l = cv2.resize(img_l, IMG_SIZE)
            img_r = cv2.resize(img_r, IMG_SIZE)

        rect_l, rect_r, Q, P1, _ = rectify_pair(img_l, img_r)
        f_px = P1[0, 0]  # rectified focal length
        ell, mask = segment_globe(rect_l, sun_mode=True)

        if ell is None:
            prev_pts = None
            prev_des = None
            frame_i += 1
            continue

        r_px = max(ell[1]) / 2

        # Compute sphere geometry once
        if focal is None:
            D = np.sqrt(1 + (f_px / r_px) ** 2)
            focal = (_PATCH / 2) * f_px / r_px
            print(f"\n  Sun r={r_px:.0f}px, D={D:.2f} radii, "
                  f"crop focal={focal:.0f}")

        # Extract SIFT features on the globe patch
        patch = _sun_patch(rect_l, ell)
        kp, des = _sift.detectAndCompute(patch, _centre_mask)
        pts = np.float32([k.pt for k in kp]).reshape(-1, 2)

        if prev_pts is not None and prev_des is not None:
            dt = (frame_i - prev_idx) / fps
            angle = _rotation_angle(prev_pts, prev_des, pts, des, focal, D)

            if angle is not None and dt > 0:
                omega = angle / dt  # deg/s
                omegas.append(omega)
                frame_indices.append(prev_idx)

                if prev_res is not None:
                    R_mm_values.append(prev_res['diameter'] / 2)
                else:
                    R_mm_values.append(np.nan)

                # Build visualisation: draw SIFT matches on the full frame
                good = _good_matches(prev_des, des)
                vis = rect_l.copy()
                cv2.ellipse(vis, ell, (255, 0, 0), 2)
                for m in good[:50]:
                    x1, y1 = kp[m.trainIdx].pt
                    # Map patch coords back to image coords
                    (cx, cy), (w, h), _ = ell
                    r = max(w, h) / 2
                    ix = int(cx - r + x1 * 2 * r / _PATCH)
                    iy = int(cy - r + y1 * 2 * r / _PATCH)
                    cv2.circle(vis, (ix, iy), 3, (0, 255, 0), -1)
                flow_vis = vis

        # Run bottom_distance for stereo R
        res = bottom_distance(img_l, img_r)

        prev_pts = pts
        prev_des = des
        prev_idx = frame_i
        prev_res = res
        frame_i += 1

    cap_l.release()
    cap_r.release()
    print()  # newline after progress
    return omegas, R_mm_values, frame_indices, flow_vis


def surface_velocity_table(omega_rad_s, R_mm):
    """Compute surface linear velocity at latitudes from -90 to +90.

    Parameters
    ----------
    omega_rad_s : float
        Angular velocity in rad/s.
    R_mm : float
        Sphere radius in mm.

    Returns
    -------
    table : list of (lat_deg, v_mm_s)
    """
    latitudes = np.arange(-90, 91, 10)
    table = []
    for lat in latitudes:
        v = abs(omega_rad_s) * R_mm * np.cos(np.radians(lat))
        table.append((int(lat), v))
    return table


def _save_velocity_vis(omegas, R_mm_values, frame_indices, flow_vis,
                       fps, out_path):
    """Save velocity visualisation: flow image + omega over time + v(lat) curve."""
    n_plots = 2 + (1 if flow_vis is not None else 0)
    fig = plt.figure(figsize=(6 * n_plots, 5))
    fig.suptitle("Sun Globe Surface Velocity (Task 4b)", fontsize=14,
                 fontweight='bold')

    plot_i = 1

    # 1. Optical flow visualisation
    if flow_vis is not None:
        ax = fig.add_subplot(1, n_plots, plot_i)
        ax.imshow(flow_vis[:, :, ::-1])
        ax.set_title("SIFT matches on globe")
        ax.axis("off")
        plot_i += 1

    omegas = np.array(omegas)
    R_mm_arr = np.array(R_mm_values)

    # 2. omega over time (omegas already in deg/s)
    ax2 = fig.add_subplot(1, n_plots, plot_i)
    time_s = np.array(frame_indices) / fps
    ax2.plot(time_s, omegas, 'b.-', markersize=3)
    med_omega = np.median(omegas)
    med_omega_rad = np.radians(med_omega)
    ax2.axhline(med_omega, color='r', ls='--', alpha=0.6,
                label=f"median = {med_omega:.2f} \u00b0/s "
                      f"({med_omega_rad:.4f} rad/s)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Angular velocity (\u00b0/s)")
    ax2.set_title("\u03c9 over time")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    plot_i += 1

    # 3. Surface velocity vs latitude
    med_R = np.nanmedian(R_mm_arr)
    table = surface_velocity_table(med_omega_rad, med_R)
    lats = [t[0] for t in table]
    vs_m_s = [t[1] / 1000 for t in table]  # mm/s -> m/s

    v_eq = abs(med_omega_rad) * med_R / 1000
    ax3 = fig.add_subplot(1, n_plots, plot_i)
    ax3.plot(lats, vs_m_s, 'g-o', markersize=4)
    ax3.axhline(v_eq, color='r', ls='--', alpha=0.5,
                label=f"equator = {v_eq:.3f} m/s")
    ax3.set_xlabel("Latitude (\u00b0)")
    ax3.set_ylabel("Surface velocity (m/s)")
    ax3.set_title("v(lat) = \u03c9 \u00d7 R \u00d7 cos(lat)")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True, help="left video or image")
    parser.add_argument("--right", required=True, help="right video or image")
    parser.add_argument("--step", type=int, default=10, help="use every n-th frame")
    parser.add_argument("--gt-bottom", type=float, default=21.181,
                        help="ground-truth bottom distance in metres (default 21.181)")
    parser.add_argument("--velocity", action="store_true",
                        help="estimate angular & surface linear velocity (Task 4b)")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="video frame rate (default 30)")
    parser.add_argument("--max-frames", type=int, default=200,
                        help="max frames to read for velocity estimation (default 200)")
    args = parser.parse_args()

    # ----- Task 4b: velocity estimation -----
    if args.velocity:
        print("=== Task 4b: Surface Linear Velocity ===\n")
        omegas, R_mm_values, frame_indices, flow_vis = \
            estimate_angular_velocity(args.left, args.right,
                                      step=args.step, fps=args.fps,
                                      max_frames=args.max_frames)
        if not omegas:
            print("Could not estimate angular velocity (no tracked features)")
            return

        omegas_arr = np.array(omegas)
        R_arr = np.array(R_mm_values)

        # IQR filtering: remove outlier omega values
        q1, q3 = np.percentile(omegas_arr, [25, 75])
        iqr = q3 - q1
        mask_ok = (omegas_arr >= q1 - 1.5 * iqr) & (omegas_arr <= q3 + 1.5 * iqr)
        n_before = len(omegas_arr)
        omegas_arr = omegas_arr[mask_ok]
        R_arr = R_arr[mask_ok]

        med_omega = np.median(omegas_arr)
        med_R = np.nanmedian(R_arr)

        print(f"Processed {n_before} frame pairs (step={args.step}), "
              f"kept {len(omegas_arr)} after IQR filter")
        print(f"Angular velocity \u03c9:")
        print(f"  median = {med_omega:.3f} \u00b0/s  "
              f"({np.radians(med_omega):.4f} rad/s)")
        print(f"  std    = {omegas_arr.std():.3f} \u00b0/s")
        print(f"Sphere radius R = {med_R / 1000:.3f} m  "
              f"(diameter {2 * med_R / 1000:.3f} m)")

        # Convert to rad/s for velocity calculation
        med_omega_rad = np.radians(med_omega)

        # Velocity table
        table = surface_velocity_table(med_omega_rad, med_R)
        print(f"\nSurface linear velocity at various latitudes:")
        print(f"  {'Latitude':>10s}  {'v (m/s)':>10s}  {'v (mm/s)':>10s}")
        print(f"  {'-' * 10}  {'-' * 10}  {'-' * 10}")
        for lat, v in table:
            print(f"  {lat:>+10d}\u00b0  {v / 1000:>10.4f}  {v:>10.1f}")

        # Sanity check
        v_eq = abs(med_omega_rad) * med_R / 1000
        print(f"\nEquatorial velocity: {v_eq:.4f} m/s")
        period = 360.0 / abs(med_omega) if abs(med_omega) > 0 else float('inf')
        print(f"Implied rotation period: {period:.1f} s "
              f"({period / 60:.1f} min)")

        # Visualisation
        _save_velocity_vis(omegas, R_mm_values, frame_indices,
                           flow_vis, args.fps, "sun_velocity.png")
        return

    all_results = []
    dists, diams, axes1, axes2, sph_radii = [], [], [], [], []
    for i, (img_l, img_r) in enumerate(zip(frames(args.left), frames(args.right))):
        if i % args.step == 0:
            res = bottom_distance(img_l, img_r)
            if res is not None:
                all_results.append(res)
                dists.append(res['bottom_dist'])
                diams.append(res['diameter'])
                axes1.append(res['A1'])
                axes2.append(res['A2'])
                sph_str = ""
                if res['sph_R'] is not None:
                    sph_radii.append(res['sph_R'])
                    sph_str = f", sph_diam {2 * res['sph_R'] / 1000:.2f} m"
                print(f"frame {i}: bottom {res['bottom_dist'] / 1000:.2f} m, "
                      f"diameter {res['diameter'] / 1000:.2f} m, "
                      f"axes {res['A1'] / 1000:.2f}x{res['A2'] / 1000:.2f} m, "
                      f"10ax_diam {res['mean_diameter_mm'] / 1000:.2f} m, "
                      f"circ {res['circularity']:.3f}{sph_str}")

    if not dists:
        print("Sun not found")
        return

    dists, diams = np.array(dists) / 1000, np.array(diams) / 1000
    axes1, axes2 = np.array(axes1) / 1000, np.array(axes2) / 1000
    print(f"\nDistance to sun bottom: {np.median(dists):.2f} m "
          f"(median of {len(dists)} frames, std {dists.std():.2f} m)")
    print(f"Sun diameter:           {np.median(diams):.2f} m (std {diams.std():.2f} m)")
    print(f"Sun axes:               {np.median(axes1):.2f} x {np.median(axes2):.2f} m "
          f"(std {axes1.std():.2f}, {axes2.std():.2f} m)")

    # 10-axis summary
    all_circ = np.array([r['circularity'] for r in all_results])
    all_10ax_d = np.array([r['mean_diameter_mm'] for r in all_results]) / 1000
    print(f"\n10-axis diameter:       {np.median(all_10ax_d):.2f} m "
          f"(std {all_10ax_d.std():.2f} m)")
    print(f"Circularity:            {np.median(all_circ):.4f} "
          f"(std {all_circ.std():.4f})")

    if sph_radii:
        sph_radii = np.array(sph_radii) / 1000
        print(f"\nSphere fit ({len(sph_radii)}/{len(dists)} frames):")
        print(f"  Diameter: {np.median(2 * sph_radii):.2f} m "
              f"(std {(2 * sph_radii).std():.2f} m)")
        print(f"  Radius:   {np.median(sph_radii):.2f} m (std {sph_radii.std():.2f} m)")

    # Accuracy analysis against ground truth
    gt = args.gt_bottom
    med_dist = np.median(dists)
    mean_dist = np.mean(dists)
    avg_err = np.mean(np.abs(dists - gt))
    pct_err = avg_err / gt * 100
    med_diam = np.median(diams)
    diam_err = med_diam * pct_err / 100

    print(f"\n{'=' * 50}")
    print(f"  ACCURACY (ground truth bottom = {gt:.3f} m)")
    print(f"{'=' * 50}")
    print(f"Median bottom dist:  {med_dist:.3f} m  "
          f"(error {med_dist - gt:+.3f} m, {(med_dist - gt) / gt * 100:+.1f}%)")
    print(f"Mean bottom dist:    {mean_dist:.3f} m  "
          f"(error {mean_dist - gt:+.3f} m, {(mean_dist - gt) / gt * 100:+.1f}%)")
    print(f"Mean |error|:        {avg_err:.3f} m  ({pct_err:.1f}%)")
    print(f"Std of bottom dist:  {dists.std():.3f} m")
    print(f"\nExtrapolated to diameter ({med_diam:.2f} m):")
    print(f"  +/- {pct_err:.1f}%  =>  {med_diam:.2f} +/- {diam_err:.2f} m")
    print(f"  Range: {med_diam - diam_err:.2f} — {med_diam + diam_err:.2f} m")
    if len(sph_radii):
        med_sph_diam = np.median(2 * sph_radii)
        sph_diam_err = med_sph_diam * pct_err / 100
        print(f"\nExtrapolated to sphere-fit diameter ({med_sph_diam:.2f} m):")
        print(f"  +/- {pct_err:.1f}%  =>  {med_sph_diam:.2f} +/- {sph_diam_err:.2f} m")
        print(f"  Range: {med_sph_diam - sph_diam_err:.2f} — {med_sph_diam + sph_diam_err:.2f} m")

    # Save visualisations
    # Single-frame vis (use last successful frame)
    _save_single_vis(all_results[-1], "sun_diameter_axes.png")

    # Video summary (averaged over all frames)
    if len(all_results) > 1:
        _save_video_summary(all_results, "sun_diameter_video.png")


if __name__ == "__main__":
    main()
