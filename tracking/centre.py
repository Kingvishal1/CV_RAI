"""
Task 2a/2b: centre of the AO and how much it swings (static camera).

2a: segment the AO and fit an ellipse, the centre is the ellipse centre (cx, cy).
2b: do this through the whole video, then see how far the centre moves from its average position
    and how often the movement repeats.

Run: python -m tracking.centre   (Q to stop early, nothing is saved then)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import matplotlib.pyplot as plt
from segmentation.segmentation import SEGMENTERS

VIDEO = "Dataset_25/sunbottom.mp4"
SHOW = True             # live window, set to False to run faster
STEP = 20               # use every 20th frame, adaptive HSV is slow
START_FRAME = 200       # skip the start and end of the recording
TRIM_END_S = 15
AO_DIAMETER = 9.0       # metres, used to turn pixels into metres
OUT = "report_figures/sunbottom"

# adaptive HSV on every processed frame: tries several saturation thresholds,
# fits an ellipse to each with RANSAC and keeps the best fit
segmenter = SEGMENTERS['adaptive_hsv'](h_low=10, h_high=35, v_low=200, v_high=255,
                                       s_candidates=list(range(5, 50, 3)), morph_close_ksize=31,
                                       ransac_iter=1500, ransac_thresh=2.0)


def draw_centre(frame, ellipse):
    view = frame.copy()
    cx, cy = ellipse[0]
    cv2.ellipse(view, ellipse, (0, 255, 0), 3)
    cv2.circle(view, (int(round(cx)), int(round(cy))), 8, (0, 0, 255), -1)
    cv2.putText(view, f"centre: ({cx:.1f}, {cy:.1f}) px", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return view


# ---- 2a: centre (cx, cy) in each processed frame ----
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
end_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) - TRIM_END_S * fps)
cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

times, centres, sizes = [], [], []
example, stopped = None, False
for i in range(START_FRAME, end_frame):
    if not cap.grab():
        break
    if (i - START_FRAME) % STEP:
        continue
    ok, frame = cap.retrieve()
    if not ok:
        break
    segmenter.segment(frame)
    ellipse = segmenter.ellipse_fit
    if ellipse is None:
        continue
    times.append(i / fps)
    centres.append(ellipse[0])
    sizes.append(np.mean(ellipse[1]))       # diameter in pixels
    if example is None:
        example = draw_centre(frame, ellipse)
    if len(times) % 20 == 0:
        print(f"frame {i}/{end_frame}  centre ({ellipse[0][0]:.1f}, {ellipse[0][1]:.1f})")
    if SHOW:
        cv2.imshow("Centre of the AO - press Q to stop", draw_centre(frame, ellipse))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            stopped = True
            break
cap.release()
cv2.destroyAllWindows()

times, centres = np.array(times), np.array(centres)
mean = centres.mean(axis=0)
print(f"\n2a: mean centre ({mean[0]:.1f}, {mean[1]:.1f}) px over {len(centres)} frames")

# ---- 2b: how far the centre moves from its average position ----
dx, dy = (centres - mean).T
dist = np.hypot(dx, dy)
cm = 100 * AO_DIAMETER / np.mean(sizes)     # cm per pixel

# swing period: the strongest frequency in the horizontal movement
power = np.abs(np.fft.rfft(dx * np.hanning(len(dx)), 2 ** 18)) ** 2     # padded for a finer frequency step
freq = np.fft.rfftfreq(2 ** 18, STEP / fps)
period = 1 / freq[1 + power[1:].argmax()]

print(f"2b: horizontal range {np.ptp(dx):.1f} px ({np.ptp(dx) * cm:.0f} cm)")
print(f"    vertical range   {np.ptp(dy):.1f} px ({np.ptp(dy) * cm:.0f} cm)")
print(f"    max displacement {dist.max():.1f} px ({dist.max() * cm:.0f} cm)")
print(f"    swing period     {period:.1f} s")

# ---- plots: displacement over time and the path of the centre ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), width_ratios=[2, 1])
ax1.plot(times, dx, label="horizontal")
ax1.plot(times, dy, label="vertical")
ax1.set(xlabel="time (s)", ylabel="displacement from mean (px)")
ax1.legend(loc="upper right")
ax2.plot(centres[:, 0], centres[:, 1], lw=0.7, color="tab:green")
ax2.plot(*mean, "r+", ms=12, label="mean centre")
ax2.set(xlabel="x (px)", ylabel="y (px)", aspect="equal")
ax2.invert_yaxis()
ax2.legend(loc="upper right")
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
fig.tight_layout()

if not stopped:
    cv2.imwrite(f"{OUT}_centre.png", example)
    fig.savefig(f"{OUT}_swing.png", dpi=200, bbox_inches="tight")
    print(f"Saved {OUT}_centre.png and {OUT}_swing.png")
plt.show()
