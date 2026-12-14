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
from stereo_depth import rectify_pair, segment_globe, T


def bottom_distance(img_l, img_r):
    rect_l, rect_r, _, P1, _ = rectify_pair(img_l, img_r)
    f = P1[0, 0]
    ell_l, _ = segment_globe(rect_l, sun_mode=True)
    ell_r, _ = segment_globe(rect_r, sun_mode=True)
    if ell_l is None or ell_r is None:
        return None
    Z = f * np.linalg.norm(T) / (ell_l[0][0] - ell_r[0][0])     # distance to the sun centre
    r_px = (sum(ell_l[1]) + sum(ell_r[1])) / 8                  # sun radius in pixels
    R = Z * np.sin(np.arctan(r_px / f))                         # real radius
    return Z - R, 2 * R                                         # distance to the bottom, diameter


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
args = parser.parse_args()

dists, diams = [], []
for i, (img_l, img_r) in enumerate(zip(frames(args.left), frames(args.right))):
    if i % args.step == 0:
        res = bottom_distance(img_l, img_r)
        if res is not None:
            dists.append(res[0])
            diams.append(res[1])
            print(f"frame {i}: bottom {res[0] / 1000:.2f} m, diameter {res[1] / 1000:.2f} m")

if dists:
    dists, diams = np.array(dists) / 1000, np.array(diams) / 1000
    print(f"Distance to sun bottom: {np.median(dists):.2f} m (median of {len(dists)} frames, std {dists.std():.2f} m)")
    print(f"Sun diameter:           {np.median(diams):.2f} m (std {diams.std():.2f} m)")
else:
    print("Sun not found")
