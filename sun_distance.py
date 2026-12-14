"""
Distance from the stereo cameras to the bottom of the sun (cameras looking up).

For each stereo frame: rectify, find the sun in both images (adaptive HSV on every frame),
take the shift of its centre (disparity), then  centre distance Z = f * B / disparity
and  bottom = Z - sun radius.

Run: python sun_distance.py --left left.mp4 --right right.mp4
     python sun_distance.py --left left_001.png --right right_001.png   (single images work too)
"""
import argparse
import cv2
import numpy as np
from stereo_depth import (rectify_pair, compute_disparity, segment_globe,
                          fit_sphere, T, IMG_SIZE)


def bottom_distance(img_l, img_r):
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
    Z = f * np.linalg.norm(T) / (ell_l[0][0] - ell_r[0][0])     # distance to the sun centre
    r_px = (sum(ell_l[1]) + sum(ell_r[1])) / 8                  # sun radius in pixels
    R = Z * np.sin(np.arctan(r_px / f))                         # real radius
    ax1_px = (ell_l[1][0] + ell_r[1][0]) / 2                   # avg axis 1 in pixels
    ax2_px = (ell_l[1][1] + ell_r[1][1]) / 2                   # avg axis 2 in pixels
    A1 = 2 * Z * np.sin(np.arctan(ax1_px / 2 / f))             # real axis 1
    A2 = 2 * Z * np.sin(np.arctan(ax2_px / 2 / f))             # real axis 2

    # 3D sphere fitting via disparity map
    disparity = compute_disparity(rect_l, rect_r)
    points_3d = cv2.reprojectImageTo3D(disparity, Q)
    sphere = fit_sphere(points_3d, mask_l, disparity)
    sph_R = sphere[1] if sphere is not None else None            # sphere radius in mm

    return Z - R, 2 * R, A1, A2, sph_R                          # bottom dist, diameter, axes, sphere radius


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


parser = argparse.ArgumentParser()
parser.add_argument("--left", required=True, help="left video or image")
parser.add_argument("--right", required=True, help="right video or image")
parser.add_argument("--step", type=int, default=10, help="use every n-th frame")
parser.add_argument("--gt-bottom", type=float, default=21.181,
                    help="ground-truth bottom distance in metres (default 21.181)")
args = parser.parse_args()

dists, diams, axes1, axes2, sph_radii = [], [], [], [], []
for i, (img_l, img_r) in enumerate(zip(frames(args.left), frames(args.right))):
    if i % args.step == 0:
        res = bottom_distance(img_l, img_r)
        if res is not None:
            dists.append(res[0])
            diams.append(res[1])
            axes1.append(res[2])
            axes2.append(res[3])
            sph_str = ""
            if res[4] is not None:
                sph_radii.append(res[4])
                sph_str = f", sph_diam {2 * res[4] / 1000:.2f} m"
            print(f"frame {i}: bottom {res[0] / 1000:.2f} m, diameter {res[1] / 1000:.2f} m, "
                  f"axes {res[2] / 1000:.2f}x{res[3] / 1000:.2f} m{sph_str}")

if dists:
    dists, diams = np.array(dists) / 1000, np.array(diams) / 1000
    axes1, axes2 = np.array(axes1) / 1000, np.array(axes2) / 1000
    print(f"\nDistance to sun bottom: {np.median(dists):.2f} m (median of {len(dists)} frames, std {dists.std():.2f} m)")
    print(f"Sun diameter:           {np.median(diams):.2f} m (std {diams.std():.2f} m)")
    print(f"Sun axes:               {np.median(axes1):.2f} x {np.median(axes2):.2f} m (std {axes1.std():.2f}, {axes2.std():.2f} m)")
    if sph_radii:
        sph_radii = np.array(sph_radii) / 1000
        print(f"\nSphere fit ({len(sph_radii)}/{len(dists)} frames):")
        print(f"  Diameter: {np.median(2 * sph_radii):.2f} m (std {(2 * sph_radii).std():.2f} m)")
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
    print(f"Median bottom dist:  {med_dist:.3f} m  (error {med_dist - gt:+.3f} m, {(med_dist - gt) / gt * 100:+.1f}%)")
    print(f"Mean bottom dist:    {mean_dist:.3f} m  (error {mean_dist - gt:+.3f} m, {(mean_dist - gt) / gt * 100:+.1f}%)")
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
else:
    print("Sun not found")
