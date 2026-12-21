"""
Task 4a: Stereo depth estimation for globe size measurement.

Captures or loads a stereo pair, rectifies, computes disparity,
and reprojects to 3D to measure:
  - Depth from camera to globe center
  - Globe real-world diameter
  - Height from ground (if camera height is known)

Usage:
  python -m stereo.depth left.png right.png
  python -m stereo.depth left.png right.png --cam-height 1.5   # camera 1.5m above ground
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from segmentation.segmentation import SEGMENTERS

# ============== Calibration Data ==============
IMG_SIZE = (640, 480)

# Left camera (A02)
K1 = np.array([
    [539.73089264,   0.,         342.10261451],
    [  0.,         540.76362207, 215.89952341],
    [  0.,           0.,           1.        ],
])
D1 = np.array([0.02682036, -0.04257946, 0.00098828, 0.00100457, 0.])

# Right camera (A20)
K2 = np.array([
    [548.86730437,   0.,         357.37639707],
    [  0.,         548.80714119, 224.32007942],
    [  0.,           0.,           1.        ],
])
D2 = np.array([0.03377806, -0.05361794, 0.00100256, 0.00084911, 0.])

# Stereo extrinsics
R = np.array([
    [ 9.99546763e-01,  2.07270409e-02, -2.18325179e-02],
    [-2.07028836e-02,  9.99784785e-01,  1.33195171e-03],
    [ 2.18554266e-02, -8.79351944e-04,  9.99760755e-01],
])
T = np.array([[-1154.47268362], [11.76332194], [35.24658503]])  # mm, column vector


def rectify_pair(img_left, img_right):
    """Rectify a stereo pair. Returns rectified images and Q matrix."""
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, IMG_SIZE, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
    )
    map1x, map1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, IMG_SIZE, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, IMG_SIZE, cv2.CV_32FC1)

    rect_left = cv2.remap(img_left, map1x, map1y, cv2.INTER_LINEAR)
    rect_right = cv2.remap(img_right, map2x, map2y, cv2.INTER_LINEAR)
    return rect_left, rect_right, Q, P1, P2


def compute_disparity(rect_left, rect_right):
    """Compute disparity map using StereoSGBM."""
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=128,       # must be divisible by 16
        blockSize=5,
        P1=8 * 3 * 5 ** 2,       # smoothness penalty
        P2=32 * 3 * 5 ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
    )
    disparity = stereo.compute(
        cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY),
    )
    # disparity is in fixed-point (pixels * 16)
    return disparity.astype(np.float32) / 16.0


def segment_globe(img, sun_mode=False):
    """Run adaptive HSV segmentation to find the globe ellipse."""
    if sun_mode:
        h_low, h_high = 10, 35
        v_low, v_high = 100, 255
    else:
        h_low, h_high = 80, 130
        v_low, v_high = 20, 240

    seg = SEGMENTERS['adaptive_hsv'](
        h_low=h_low, h_high=h_high,
        v_low=v_low, v_high=v_high,
        morph_close_ksize=31,
        s_candidates=list(range(5, 50, 3)),
    )
    img_float = img.astype(np.float32) / 255.0
    mask = seg.segment(img_float)
    return seg.ellipse_fit, mask


def _lstsq_sphere(pts):
    """Fit a sphere to 3D points using linear least-squares.

    Returns (center, radius) or None.
    """
    # (x-a)^2 + (y-b)^2 + (z-c)^2 = R^2
    # Rearrange: 2ax + 2by + 2cz + (R^2 - a^2 - b^2 - c^2) = x^2 + y^2 + z^2
    A = np.column_stack([2 * pts, np.ones(len(pts))])
    rhs = np.sum(pts ** 2, axis=1)
    result, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
    a, b, c, d = result
    center = np.array([a, b, c])
    R_sq = d + a**2 + b**2 + c**2
    if R_sq <= 0:
        return None
    return center, np.sqrt(R_sq)


def fit_sphere(points_3d, mask, disparity, max_samples=5000,
               ransac_iter=1500, ransac_thresh_factor=0.05):
    """Fit a sphere to 3D points within the segmentation mask using RANSAC.

    RANSAC rejects outlier 3D points (noise, background leakage) that would
    inflate the fitted radius.

    Returns (center, radius, residual_std, n_inliers) or None.
    """
    # Get valid 3D points inside the mask
    valid = (disparity > 0) & (mask > 0)
    ys, xs = np.where(valid)
    if len(ys) < 20:
        return None

    pts = points_3d[ys, xs]  # (N, 3) in mm

    # Filter out points at infinity or with unreasonable Z
    z_vals = pts[:, 2]
    z_median = np.median(z_vals)
    keep = np.abs(z_vals - z_median) < 0.5 * z_median
    pts = pts[keep]
    if len(pts) < 20:
        return None

    # Subsample for speed
    if len(pts) > max_samples:
        idx = np.random.default_rng(42).choice(len(pts), max_samples, replace=False)
        pts = pts[idx]

    # RANSAC sphere fit
    rng = np.random.default_rng(42)
    best_inliers = 0
    best_center = None
    best_radius = None

    for _ in range(ransac_iter):
        # 4 points determine a sphere
        sample_idx = rng.choice(len(pts), 4, replace=False)
        sample = pts[sample_idx]
        result = _lstsq_sphere(sample)
        if result is None:
            continue
        center, radius = result

        # Reject degenerate fits (radius too large or negative)
        if radius > z_median * 2 or radius < 10:
            continue

        # Count inliers: points within threshold of the sphere surface
        thresh = radius * ransac_thresh_factor
        dists = np.abs(np.linalg.norm(pts - center, axis=1) - radius)
        n_inliers = np.sum(dists < thresh)

        if n_inliers > best_inliers:
            best_inliers = n_inliers
            best_center = center
            best_radius = radius

    if best_center is None or best_inliers < 20:
        # Fallback to plain least-squares
        result = _lstsq_sphere(pts)
        if result is None:
            return None
        center, radius = result
        dists = np.abs(np.linalg.norm(pts - center, axis=1) - radius)
        return center, radius, np.std(dists), len(pts)

    # Refit on inliers
    thresh = best_radius * ransac_thresh_factor
    dists = np.abs(np.linalg.norm(pts - best_center, axis=1) - best_radius)
    inlier_mask = dists < thresh
    inlier_pts = pts[inlier_mask]

    result = _lstsq_sphere(inlier_pts)
    if result is None:
        return best_center, best_radius, 0.0, best_inliers
    center, radius = result

    dists = np.abs(np.linalg.norm(inlier_pts - center, axis=1) - radius)
    return center, radius, np.std(dists), len(inlier_pts)


def process_single_frame(img_left, img_right, sun_mode=False):
    """Process a single stereo pair. Returns dict of measurements or None."""
    if img_left.shape[:2][::-1] != IMG_SIZE:
        img_left = cv2.resize(img_left, IMG_SIZE)
        img_right = cv2.resize(img_right, IMG_SIZE)

    rect_left, rect_right, Q, P1, P2 = rectify_pair(img_left, img_right)
    disparity = compute_disparity(rect_left, rect_right)
    points_3d = cv2.reprojectImageTo3D(disparity, Q)

    ellipse, mask = segment_globe(rect_left, sun_mode=sun_mode)
    if ellipse is None:
        return None

    (cx, cy), (ew, eh), angle = ellipse
    cx, cy = int(cx), int(cy)

    # Depth at globe center
    for r in [10, 30, 50, 100]:
        y_lo, y_hi = max(0, cy - r), min(IMG_SIZE[1], cy + r)
        x_lo, x_hi = max(0, cx - r), min(IMG_SIZE[0], cx + r)
        roi_disp = disparity[y_lo:y_hi, x_lo:x_hi]
        valid = roi_disp > 0
        if valid.any():
            break

    if not valid.any():
        return None

    median_disp = np.median(roi_disp[valid])
    focal = P1[0, 0]
    baseline = np.linalg.norm(T)
    depth_mm = focal * baseline / median_disp

    real_w_mm = ew * depth_mm / focal
    real_h_mm = eh * depth_mm / focal

    # Sphere fitting on 3D surface points
    sphere = fit_sphere(points_3d, mask, disparity)
    sphere_radius = None
    sphere_center = None
    sphere_residual = None
    if sphere is not None:
        sphere_center, sphere_radius, sphere_residual, n_pts = sphere

    return dict(
        cx=cx, cy=cy, ew=ew, eh=eh, angle=angle,
        depth_mm=depth_mm, disparity=median_disp,
        real_w_mm=real_w_mm, real_h_mm=real_h_mm,
        sphere_radius=sphere_radius, sphere_center=sphere_center,
        sphere_residual=sphere_residual,
        focal=focal, baseline=baseline,
        rect_left=rect_left, rect_right=rect_right,
        disparity_map=disparity, points_3d=points_3d,
        ellipse=ellipse,
    )


def process_video(left_video, right_video, step=10, sun_mode=False):
    """Process every step-th frame from stereo videos, return averaged measurements."""
    cap_l = cv2.VideoCapture(left_video)
    cap_r = cv2.VideoCapture(right_video)
    fps = cap_l.get(cv2.CAP_PROP_FPS)
    total = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {total} frames, {fps:.1f} FPS, sampling every {step} frames")

    # Auto-calculate step to get ~max_frames samples
    max_frames = 100
    if step is None:
        step = max(1, total // max_frames)
    print(f"Sampling every {step} frames (~{total // step} samples)")

    measurements = []
    idx = 0
    while True:
        ok_l, frame_l = cap_l.read()
        ok_r, frame_r = cap_r.read()
        if not ok_l or not ok_r:
            break
        idx += 1
        if idx % step:
            continue

        result = process_single_frame(frame_l, frame_r, sun_mode=sun_mode)
        if result is not None:
            measurements.append(result)
            sph = f"  sph_R={result['sphere_radius']:.0f}" if result['sphere_radius'] else ""
            print(f"  frame {idx:>5d}: depth={result['depth_mm']:.0f}mm  "
                  f"axes={result['real_w_mm']:.0f}x{result['real_h_mm']:.0f}mm  "
                  f"disp={result['disparity']:.1f}px{sph}")
        else:
            print(f"  frame {idx:>5d}: no detection")

    cap_l.release()
    cap_r.release()

    if not measurements:
        print("No valid detections!")
        return None

    # Filter outliers: keep only frames with ellipse major axis in expected range
    DIAM_MIN_MM = 7000   # 8m
    DIAM_MAX_MM = 11000  # 10m
    major_axes = np.array([max(m['real_w_mm'], m['real_h_mm']) for m in measurements])
    keep = (major_axes >= DIAM_MIN_MM) & (major_axes <= DIAM_MAX_MM)
    n_before = len(measurements)
    measurements = [m for m, k in zip(measurements, keep) if k]
    print(f"\nOutlier filter: kept {len(measurements)}/{n_before} frames "
          f"(major axis {DIAM_MIN_MM/1000:.0f}-{DIAM_MAX_MM/1000:.0f}m)")

    if not measurements:
        print("All frames rejected as outliers!")
        return None

    # Average results
    depths = np.array([m['depth_mm'] for m in measurements])
    widths = np.array([m['real_w_mm'] for m in measurements])
    heights = np.array([m['real_h_mm'] for m in measurements])

    # Sphere fitting results
    sphere_radii = np.array([m['sphere_radius'] for m in measurements
                             if m['sphere_radius'] is not None])

    print(f"\n{'=' * 60}")
    print(f"  AVERAGED over {len(measurements)} frames")
    print(f"{'=' * 60}")
    print(f"Depth:      {depths.mean():.0f} +/- {depths.std():.0f} mm  ({depths.mean()/1000:.2f} m)")
    print(f"Major axis: {np.maximum(widths, heights).mean():.0f} +/- {np.maximum(widths, heights).std():.0f} mm  "
          f"({np.maximum(widths, heights).mean()/10:.1f} cm)")
    print(f"Minor axis: {np.minimum(widths, heights).mean():.0f} +/- {np.minimum(widths, heights).std():.0f} mm  "
          f"({np.minimum(widths, heights).mean()/10:.1f} cm)")
    print(f"Axis W:     {widths.mean():.0f} +/- {widths.std():.0f} mm")
    print(f"Axis H:     {heights.mean():.0f} +/- {heights.std():.0f} mm")
    if len(sphere_radii):
        print(f"\nSphere fit ({len(sphere_radii)}/{len(measurements)} frames):")
        print(f"  Radius:   {sphere_radii.mean():.0f} +/- {sphere_radii.std():.0f} mm  "
              f"({sphere_radii.mean()/10:.1f} cm)")
        print(f"  Diameter: {2*sphere_radii.mean():.0f} +/- {2*sphere_radii.std():.0f} mm  "
              f"({2*sphere_radii.mean()/10:.1f} cm)")

    # Plot measurements over time
    frames = np.arange(len(measurements)) * step
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle("Stereo Measurements Over Time", fontsize=14, fontweight='bold')

    ax1.plot(frames, depths / 1000, 'b.-')
    ax1.axhline(depths.mean() / 1000, color='b', ls='--', alpha=0.5, label=f"mean={depths.mean()/1000:.2f}m")
    ax1.set_ylabel("Depth (m)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(frames, widths / 10, '.-', label="W axis (cm)")
    ax2.plot(frames, heights / 10, '.-', label="H axis (cm)")
    ax2.axhline(widths.mean() / 10, ls='--', alpha=0.5)
    ax2.axhline(heights.mean() / 10, ls='--', alpha=0.5)
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Size (cm)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("stereo_depth_video.png", dpi=150, bbox_inches='tight')
    print(f"\nSaved stereo_depth_video.png")
    plt.show()

    return measurements


def main():
    parser = argparse.ArgumentParser(description="Stereo depth for globe measurement")
    parser.add_argument("left", help="Left camera image or video path")
    parser.add_argument("right", help="Right camera image or video path")
    parser.add_argument("--cam-height", type=float, default=None,
                        help="Camera height above ground in mm (for height estimation)")
    parser.add_argument("--sun", action="store_true", help="Use sun/yellow globe HSV params")
    parser.add_argument("--step", type=int, default=None, help="Frame step for video mode (default: auto for ~100 samples)")
    args = parser.parse_args()

    # Detect if inputs are videos
    is_video = args.left.endswith(('.mp4', '.avi', '.mov', '.mkv'))

    if is_video:
        process_video(args.left, args.right, step=args.step, sun_mode=args.sun)
        return

    img_left = cv2.imread(args.left)
    img_right = cv2.imread(args.right)
    if img_left is None or img_right is None:
        print("Failed to load images")
        sys.exit(1)

    # Resize if needed
    if img_left.shape[:2][::-1] != IMG_SIZE:
        img_left = cv2.resize(img_left, IMG_SIZE)
        img_right = cv2.resize(img_right, IMG_SIZE)

    print("Rectifying stereo pair...")
    rect_left, rect_right, Q, P1, P2 = rectify_pair(img_left, img_right)

    print("Computing disparity...")
    disparity = compute_disparity(rect_left, rect_right)

    print("Reprojecting to 3D...")
    points_3d = cv2.reprojectImageTo3D(disparity, Q)  # (H, W, 3) in mm

    # Segment globe in left (rectified) image
    print("Segmenting globe...")
    ellipse, mask = segment_globe(rect_left, sun_mode=args.sun)

    if ellipse is not None:
        (cx, cy), (ew, eh), angle = ellipse
        cx, cy = int(cx), int(cy)
        print(f"Globe ellipse: center=({cx}, {cy}), axes=({ew:.0f}, {eh:.0f}), angle={angle:.1f}")
    else:
        print("No globe detected — using image center")
        cx, cy = IMG_SIZE[0] // 2, IMG_SIZE[1] // 2
        ew, eh, angle = 0, 0, 0

    # --- Depth at globe center ---
    # Use median depth in a region around center, expand search if needed
    for r in [10, 30, 50, 100]:
        y_lo, y_hi = max(0, cy - r), min(IMG_SIZE[1], cy + r)
        x_lo, x_hi = max(0, cx - r), min(IMG_SIZE[0], cx + r)
        roi_disp = disparity[y_lo:y_hi, x_lo:x_hi]
        valid = roi_disp > 0
        if valid.any():
            break

    # Also report depth at image center for reference
    img_cx, img_cy = IMG_SIZE[0] // 2, IMG_SIZE[1] // 2
    for r_c in [10, 30, 50, 100]:
        y_lo_c, y_hi_c = max(0, img_cy - r_c), min(IMG_SIZE[1], img_cy + r_c)
        x_lo_c, x_hi_c = max(0, img_cx - r_c), min(IMG_SIZE[0], img_cx + r_c)
        roi_center = disparity[y_lo_c:y_hi_c, x_lo_c:x_hi_c]
        valid_center = roi_center > 0
        if valid_center.any():
            break

    focal = P1[0, 0]
    baseline = np.linalg.norm(T)  # mm

    if valid_center.any():
        center_disp = np.median(roi_center[valid_center])
        center_depth_mm = focal * baseline / center_disp
        print(f"\nImage center depth: {center_depth_mm:.0f} mm  ({center_depth_mm/1000:.2f} m)  "
              f"(disparity={center_disp:.1f} px)")

    if not valid.any():
        print("No valid disparity at globe center, using image center disparity")
        # Fallback: estimate from image center
        if valid_center.any():
            median_disp = center_disp
        else:
            print("No valid disparity anywhere!")
            sys.exit(1)
    else:
        median_disp = np.median(roi_disp[valid])
    # Depth from disparity: Z = f * baseline / disparity
    focal = P1[0, 0]  # focal length from rectified projection matrix
    baseline = np.linalg.norm(T)  # mm
    depth_mm = focal * baseline / median_disp
    depth_m = depth_mm / 1000.0

    print(f"\nDisparity at target: {median_disp:.1f} px")
    print(f"Depth: {depth_mm:.0f} mm  ({depth_m:.2f} m)")

    # --- Globe real size (only if detected) ---
    real_diameter_mm = 0
    if ellipse is not None:
        real_w_mm = ew * depth_mm / focal
        real_h_mm = eh * depth_mm / focal
        real_diameter_mm = max(real_w_mm, real_h_mm)
        print(f"Ellipse axes (px): {ew:.0f} x {eh:.0f}, angle={angle:.1f}")
        print(f"Ellipse axes (mm): {real_w_mm:.0f} x {real_h_mm:.0f}  "
              f"({real_w_mm/10:.1f} x {real_h_mm/10:.1f} cm)")
        print(f"Major axis: {real_diameter_mm:.0f} mm  ({real_diameter_mm/10:.1f} cm)")
        print(f"Minor axis: {min(real_w_mm, real_h_mm):.0f} mm  "
              f"({min(real_w_mm, real_h_mm)/10:.1f} cm)")

    # --- Sphere fitting ---
    sphere_radius_mm = 0
    sphere_residual = 0
    sphere = fit_sphere(points_3d, mask, disparity)
    if sphere is not None:
        _, sphere_radius_mm, sphere_residual, n_pts = sphere
        print(f"\nSphere fit ({n_pts} surface points):")
        print(f"  Radius: {sphere_radius_mm:.0f} mm  ({sphere_radius_mm/10:.1f} cm)")
        print(f"  Diameter: {2*sphere_radius_mm:.0f} mm  ({2*sphere_radius_mm/10:.1f} cm)")
        print(f"  Residual std: {sphere_residual:.1f} mm")
    else:
        print("\nSphere fit: not enough valid 3D points in mask")

    # --- Height from ground ---
    if args.cam_height is not None:
        # Y in camera coords (positive = down in image)
        globe_3d = points_3d[cy, cx]
        Y_mm = globe_3d[1]
        height_from_ground = args.cam_height - Y_mm
        print(f"\nGlobe Y in camera frame: {Y_mm:.0f} mm")
        print(f"Globe height from ground: {height_from_ground:.0f} mm  ({height_from_ground/1000:.2f} m)")

    # --- Visualisation ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Stereo Depth — Globe Measurement", fontsize=14, fontweight='bold')

    # Row 1: rectified pair + disparity
    axes[0, 0].imshow(rect_left[:, :, ::-1])
    axes[0, 0].set_title("Left (rectified)")

    axes[0, 1].imshow(rect_right[:, :, ::-1])
    axes[0, 1].set_title("Right (rectified)")

    disp_vis = disparity.copy()
    disp_vis[disp_vis <= 0] = np.nan
    im = axes[0, 2].imshow(disp_vis, cmap='plasma')
    axes[0, 2].set_title("Disparity map")
    fig.colorbar(im, ax=axes[0, 2], shrink=0.7, label="px")

    # Row 2: segmentation + depth at globe + 3D point cloud slice
    # Overlay ellipse on left image
    overlay = rect_left.copy()
    cv2.ellipse(overlay, ellipse, (0, 255, 0), 2)
    cv2.circle(overlay, (cx, cy), 5, (0, 0, 255), -1)
    axes[1, 0].imshow(overlay[:, :, ::-1])
    axes[1, 0].set_title(f"Globe detected — d={real_diameter_mm:.0f}mm")

    # Depth map (from 3D)
    depth_map = points_3d[:, :, 2].copy()
    depth_map[disparity <= 0] = np.nan
    depth_map = np.clip(depth_map, 0, depth_mm * 2)
    im2 = axes[1, 1].imshow(depth_map, cmap='inferno')
    axes[1, 1].plot(cx, cy, 'g+', markersize=15, markeredgewidth=2)
    axes[1, 1].set_title(f"Depth map — globe at {depth_m:.2f} m")
    fig.colorbar(im2, ax=axes[1, 1], shrink=0.7, label="mm")

    # Summary text
    axes[1, 2].axis('off')
    sep = '\u2500' * 30
    summary = (
        f"Globe Measurements\n"
        f"{sep}\n"
        f"Depth:       {depth_m:.2f} m\n"
        f"Ellipse dia: {real_diameter_mm:.0f} mm\n"
        f"{sep}\n"
    )
    if sphere_radius_mm:
        summary += (
            f"Sphere fit\n"
            f"  Radius:  {sphere_radius_mm:.0f} mm\n"
            f"  Diam:    {2*sphere_radius_mm:.0f} mm\n"
            f"  Resid:   {sphere_residual:.0f} mm\n"
        )
    else:
        summary += "(no sphere fit data)\n"
    if args.cam_height is not None:
        summary += f"\nHeight:    {height_from_ground/1000:.2f} m\n"
    axes[1, 2].text(0.1, 0.5, summary, fontsize=14, fontfamily='monospace',
                    va='center', transform=axes[1, 2].transAxes,
                    bbox=dict(boxstyle='round', facecolor='#f0f4f8'))

    for ax in axes.flat:
        if ax != axes[1, 2]:
            ax.axis('off')

    plt.tight_layout()
    plt.savefig("stereo_depth.png", dpi=150, bbox_inches='tight')
    print(f"\nSaved stereo_depth.png")
    plt.show()


if __name__ == "__main__":
    main()
