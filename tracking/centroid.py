"""Track globe centroid across a video and plot its trajectory.

Usage: python track_centroid.py <video_path> [frame_step]

Example:
    python track_centroid.py videos/sun1.mov 100
    python track_centroid.py videos/sun1.mov         # defaults to every 100 frames
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import matplotlib.pyplot as plt
from segmentation.segmentation import SEGMENTERS

video_path = sys.argv[1]
frame_step = int(sys.argv[2]) if len(sys.argv) > 2 else 100

# ---- Config: set hue range for your globe colour ----
SUN_MODE = True  # True = yellow/orange, False = blue
if SUN_MODE:
    HSV_PARAMS = dict(h_low=10, h_high=35, v_low=100, v_high=255)
else:
    HSV_PARAMS = dict(h_low=80, h_high=130, v_low=20, v_high=240)

cap = cv2.VideoCapture(video_path)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Video: {video_path}")
print(f"Total frames: {total}, FPS: {fps:.1f}, Duration: {total/fps:.1f}s")
print(f"Sampling every {frame_step} frames ({total // frame_step} samples)")

centroids = []  # (frame_num, cx, cy)
START_FRAME = 200
frame_num = START_FRAME

while True:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    if not ret:
        break

    img_float = frame.astype(np.float32) / 255.0

    # Adaptive HSV with RANSAC (accurate, picks best S threshold per frame)
    seg = SEGMENTERS['adaptive_hsv'](
        morph_close_ksize=31,
        ransac_iter=500, ransac_thresh=2.0,
        s_candidates=list(range(5, 50, 3)),
        **HSV_PARAMS,
    )
    seg.segment(img_float)

    if seg.ellipse_fit is not None:
        cx, cy = seg.ellipse_fit[0]
        # Filter: ellipse must be reasonably large (>2% of image area)
        ew, eh = seg.ellipse_fit[1]
        ellipse_area = np.pi * (ew / 2) * (eh / 2)
        h_img, w_img = frame.shape[:2]
        area_ratio = ellipse_area / (h_img * w_img)
        if area_ratio < 0.02:
            print(f"  Frame {frame_num:>6d}: ellipse too small ({area_ratio:.3f}), skipping")
        # Filter: reject jumps > 100px from previous centroid
        elif centroids and np.hypot(cx - centroids[-1][1], cy - centroids[-1][2]) > 100:
            print(f"  Frame {frame_num:>6d}: centroid jumped too far ({cx:.1f}, {cy:.1f}), skipping")
        else:
            centroids.append((frame_num, cx, cy))
            print(f"  Frame {frame_num:>6d}: centroid ({cx:.1f}, {cy:.1f})  ellipse {ew:.0f}x{eh:.0f}")
    else:
        print(f"  Frame {frame_num:>6d}: no ellipse found")

    frame_num += frame_step
    if frame_num >= total:
        break

cap.release()

if not centroids:
    print("No centroids found!")
    sys.exit(1)

frames, cxs, cys = zip(*centroids)
frames = np.array(frames)
cxs = np.array(cxs)
cys = np.array(cys)
times = frames / fps

# ---- Plot 1: Centroid trajectory on the start frame ----
cap2 = cv2.VideoCapture(video_path)
cap2.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
ret, first_frame = cap2.read()
cap2.release()

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(f"Centroid Tracking — {video_path}", fontsize=14, fontweight='bold')

# Trajectory overlay on first frame
axes[0].imshow(first_frame[:, :, ::-1])
axes[0].plot(cxs, cys, 'r.-', markersize=8, linewidth=1.5)
axes[0].plot(cxs[0], cys[0], 'go', markersize=12, label='Start')
axes[0].plot(cxs[-1], cys[-1], 'rs', markersize=12, label='End')
axes[0].set_title("Centroid Trajectory")
axes[0].legend()
axes[0].axis('off')

# X position over time
axes[1].plot(times, cxs, 'b.-')
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("X (px)")
axes[1].set_title("Centroid X over Time")
axes[1].grid(alpha=0.3)

# Y position over time
axes[2].plot(times, cys, 'r.-')
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Y (px)")
axes[2].set_title("Centroid Y over Time")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("centroid_track.png", dpi=150, bbox_inches='tight')
print(f"\nSaved centroid_track.png")
plt.show()
