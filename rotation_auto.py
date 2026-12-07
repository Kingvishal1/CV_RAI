"""
Task 3c: automatic rotation period with SIFT.

Each frame: find the sun (fast HSV) -> crop it -> SIFT -> count matches with the first frame.
The match count peaks every time the sun is back at its starting side,
so the time between peaks is the rotation period.

Run:  python rotation_auto.py      (Q to stop early)
"""
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from segmentation.segmentation import SEGMENTERS

VIDEO = "Dataset_25/sun1.mp4"
STEP = 40             # process every 40th frame
PATCH = 256           # cropped sun size
MIN_PERIOD_S = 20     # peaks closer than this = same rotation
SHOW = True           # live window

sift = cv2.SIFT_create(nfeatures=800)
matcher = cv2.BFMatcher()

# only use the middle of the sun (the edge is squashed)
centre_mask = np.zeros((PATCH, PATCH), np.uint8)
cv2.circle(centre_mask, (PATCH // 2, PATCH // 2), int(PATCH * 0.38), 255, -1)


# Calibrate once: run adaptive HSV on the first frame to pick s_low
_cap = cv2.VideoCapture(VIDEO)
_ok, _first = _cap.read()
_cap.release()
adaptive = SEGMENTERS['adaptive_hsv'](
    h_low=8, h_high=35,       # orange
    v_low=40, v_high=255,     # sun core is ~255 bright, don't cut at 240
    morph_close_ksize=31,
    ransac_iter=1500, ransac_thresh=3.0,
)
adaptive.segment(_first)
S_LOW = adaptive._chosen_s_low
print(f"Adaptive HSV on frame 0 chose s_low = {S_LOW}")

# Every frame: fast HSV with that s_low (fixed thresholds, plain fitEllipse, no RANSAC)
segmenter = SEGMENTERS['hsv_ellipse'](
    blur_ksize=5, blur_sigma=2.0,
    h_low=8, h_high=35,
    s_low=S_LOW, s_high=255,
    v_low=40, v_high=255,
    morph_close_ksize=31,
)


def segment_sun(frame):
    segmenter.segment(frame)          # cv2 frame is uint8 BGR, which it expects
    return segmenter.ellipse_fit


def sun_patch(frame, ellipse):
    (cx, cy), (w, h), _ = ellipse
    r = max(w, h) / 2
    padded = cv2.copyMakeBorder(frame, PATCH, PATCH, PATCH, PATCH, cv2.BORDER_CONSTANT)
    x0, y0 = int(cx - r) + PATCH, int(cy - r) + PATCH
    crop = padded[y0:y0 + int(2 * r), x0:x0 + int(2 * r)]
    return cv2.cvtColor(cv2.resize(crop, (PATCH, PATCH)), cv2.COLOR_BGR2GRAY)


def count_matches(ref, cur):
    """Match each first-frame spot to its closest spot now; keep only clear matches (ratio test)."""
    des1, des2 = ref[1], cur[1]
    if des1 is None or des2 is None or len(des2) < 2:
        return 0
    good = 0
    for best, second in matcher.knnMatch(des1, des2, k=2):
        if best.distance < 0.75 * second.distance:
            good += 1
    return good


def show_live(frame, ellipse, patch, kp, t, score, best):
    view = frame.copy()
    if ellipse is not None:
        cv2.ellipse(view, ellipse, (0, 255, 0), 3)
    view = cv2.resize(view, (640, 400))
    cv2.putText(view, f"t = {t:.2f} s", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    side = np.zeros((400, 300, 3), np.uint8)
    if patch is not None:
        side[:256, 22:278] = cv2.drawKeypoints(patch, kp, None, color=(0, 255, 255))
    bar = int(260 * score / max(best, 1))
    cv2.rectangle(side, (20, 300), (20 + bar, 330), (0, 0, 255), -1)
    cv2.putText(side, f"matches: {score}", (20, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Task 3c - Q to stop", np.hstack([view, side]))
    return cv2.waitKey(1) & 0xFF != ord('q')


cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)

ref = None
times, scores, proc_times = [], [], []
idx = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    idx += 1
    if idx % STEP:
        continue

    t0 = time.perf_counter()               # time the processing only (not reading or drawing)
    ellipse = segment_sun(frame)
    patch, kp, score = None, [], 0
    if ellipse is not None:
        patch = sun_patch(frame, ellipse)
        kp, des = sift.detectAndCompute(patch, centre_mask)
        if ref is None:
            ref = (kp, des)                 # first frame = start position
        score = count_matches(ref, (kp, des))
        times.append(idx / fps)
        scores.append(score)
    proc = time.perf_counter() - t0
    proc_times.append(proc)
    print(f"FPS: {fps:.1f} / Processing time: {proc:.3f}s")

    if SHOW and not show_live(frame, ellipse, patch, kp, idx / fps, score, max(scores[1:], default=1)):
        break

cap.release()
cv2.destroyAllWindows()

proc_times = np.array(proc_times)
print(f"\nProcessing time per frame: mean {proc_times.mean() * 1000:.1f} ms, "
      f"max {proc_times.max() * 1000:.1f} ms (frame budget 1/fps = {1000 / fps:.1f} ms)")

# Peaks = sun back at its starting side (skip t=0, the first frame matches itself)
times, scores = np.array(times), np.array(scores)
peaks, _ = find_peaks(scores, distance=int(MIN_PERIOD_S * fps / STEP),
                      prominence=0.3 * scores[1:].max())
peaks = peaks[times[peaks] > MIN_PERIOD_S / 2]
peak_times = np.concatenate([[times[0]], times[peaks]])   # start + every return to start
periods = np.diff(peak_times)                              # each single rotation

print("Peak times (s):", np.round(peak_times, 2))
print("Each rotation (s):", np.round(periods, 2))
if len(periods):
    # (last peak - first peak) / number of rotations: averages out timing errors
    period = (peak_times[-1] - peak_times[0]) / len(periods)
    print(f"Rotation period: {period:.2f} s over {len(periods)} rotations "
          f"(cycles vary by +/- {periods.std():.2f} s)")

plt.figure(figsize=(12, 4))
plt.plot(times, scores, lw=0.8)
plt.plot(times[peaks], scores[peaks], "rx", ms=10)
plt.xlabel("time (s)")
plt.ylabel("SIFT matches with first frame")
plt.title("Task 3c: rotation period")
plt.grid(alpha=0.3)
plt.show()
