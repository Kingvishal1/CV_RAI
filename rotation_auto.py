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
from centroid_compensate import CentroidCompensatedMatcher

VIDEO = "Dataset_25/sun_long_1.mp4"
STEP = 40          # process every 40th frame
PATCH = 256         # cropped sun size
MIN_PERIOD_S = 20     # peaks closer than this = same rotation
SHOW = True           # live window
SMOOTH_WINDOW = 7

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
    ransac_iter=500, ransac_thresh=2.0,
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


def sun_patch(frame, ellipse, ref_centroid=None):
    """Crop the globe from the frame and resize to PATCH x PATCH.

    If ref_centroid is given, crop is centered on the reference centroid
    (compensating for swing) but sized by the current ellipse.
    """
    (cx, cy), (w, h), _ = ellipse
    r = max(w, h) / 2
    # Use reference centroid if available (removes swing from crop)
    if ref_centroid is not None:
        cx, cy = ref_centroid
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

    side_w = 300
    side_h = 400
    side = np.zeros((side_h, side_w, 3), np.uint8)
    if patch is not None:
        kp_img = cv2.drawKeypoints(patch, kp, None, color=(0, 255, 255))
        # Resize patch to fit in the side panel
        display_sz = min(side_w - 20, side_h - 80)
        kp_img = cv2.resize(kp_img, (display_sz, display_sz))
        x_off = (side_w - display_sz) // 2
        side[:display_sz, x_off:x_off + display_sz] = kp_img
    bar = int(260 * score / max(best, 1))
    cv2.rectangle(side, (20, side_h - 100), (20 + bar, side_h - 70), (0, 0, 255), -1)
    cv2.putText(side, f"matches: {score}", (20, side_h - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Task 3c - Q to stop", np.hstack([view, side]))
    return cv2.waitKey(1) & 0xFF != ord('q')


cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)

REF_SEARCH_FRAMES = 50  # check first N sampled frames to find best reference

# --- Pass 1: find best reference frame (most SIFT features) ---
comp_matcher = CentroidCompensatedMatcher(ratio_thresh=0.75, patch_size=PATCH)
ref = None
ref_frame_idx = 0
ref_centroid = None
best_nfeatures = 0
candidates = []
idx = 0
while len(candidates) < REF_SEARCH_FRAMES:
    ok, frame = cap.read()
    if not ok:
        break
    idx += 1
    if idx % STEP:
        continue
    ellipse = segment_sun(frame)
    if ellipse is None:
        continue
    patch = sun_patch(frame, ellipse)
    kp, des = sift.detectAndCompute(patch, centre_mask)
    n_feat = len(kp) if kp else 0
    centroid = ellipse[0]  # (cx, cy) in full-frame coords
    candidates.append((idx, n_feat, kp, des, centroid))
    print(f"  ref search frame {idx}: {n_feat} features, centroid ({centroid[0]:.0f}, {centroid[1]:.0f})")
    if n_feat > best_nfeatures:
        best_nfeatures = n_feat
        ref = (kp, des)
        ref_centroid = centroid
        ref_frame_idx = idx

comp_matcher.set_reference(*ref, ref_centroid)
print(f"Best reference: frame {ref_frame_idx} with {best_nfeatures} features, "
      f"centroid ({ref_centroid[0]:.0f}, {ref_centroid[1]:.0f})\n")

# --- Pass 2: start from reference frame and track forward ---
cap.set(cv2.CAP_PROP_POS_FRAMES, ref_frame_idx)
times, scores, drifts, proc_times = [], [], [], []
idx = ref_frame_idx
while True:
    ok, frame = cap.read()
    if not ok:
        break
    idx += 1
    if idx % STEP:
        continue

    t0 = time.perf_counter()
    ellipse = segment_sun(frame)
    patch, kp, score, drift = None, [], 0, 0.0
    if ellipse is not None:
        patch = sun_patch(frame, ellipse, ref_centroid=ref_centroid)
        kp, des = sift.detectAndCompute(patch, centre_mask)
        centroid = ellipse[0]
        score, drift = comp_matcher.match_with_drift_info(kp, des, centroid)
        times.append(idx / fps)
        scores.append(score)
        drifts.append(drift)
    proc = time.perf_counter() - t0
    proc_times.append(proc)
    print(f"FPS: {fps:.1f} / Processing time: {proc:.3f}s / drift: {drift:.1f}px")

    if SHOW and not show_live(frame, ellipse, patch, kp, idx / fps, score, max(scores[1:], default=1)):
        break

cap.release()
cv2.destroyAllWindows()

proc_times = np.array(proc_times)
print(f"\nProcessing time per frame: mean {proc_times.mean() * 1000:.1f} ms, "
      f"max {proc_times.max() * 1000:.1f} ms (frame budget 1/fps = {1000 / fps:.1f} ms)")

# Peaks = sun back at its starting side
times, scores = np.array(times), np.array(scores)
# Smooth the match signal to reduce SIFT noise
scores_smooth = np.convolve(scores, np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW, mode='same')
# Skip early frames (self-match region) for peak detection
peaks, _ = find_peaks(scores_smooth, distance=int(MIN_PERIOD_S * fps / STEP),
                      prominence=0.3 * scores_smooth[1:].max())
peaks = peaks[times[peaks] - times[0] > MIN_PERIOD_S / 2]
peak_times = np.concatenate([[times[0]], times[peaks]])   # start + every return
periods = np.diff(peak_times)                              # each single rotation

print("Peak times (s):", np.round(peak_times, 2))
print("Each rotation (s):", np.round(periods, 2))
if len(periods):
    # (last peak - first peak) / number of rotations: averages out timing errors
    period = (peak_times[-1] - peak_times[0]) / len(periods)
    omega = 2 * np.pi / period
    print(f"Rotation period: {period:.2f} s over {len(periods)} rotations "
          f"(cycles vary by +/- {periods.std():.2f} s)")
    print(f"Angular velocity: {omega:.4f} rad/s  ({np.degrees(omega):.2f} deg/s)  "
          f"({60 / period:.2f} RPM)")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
fig.suptitle("Task 3c: rotation period (centroid-compensated)", fontsize=14, fontweight='bold')

ax1.plot(times, scores, lw=0.5, alpha=0.4, label="raw")
ax1.plot(times, scores_smooth, lw=1.5, label="smoothed")
ax1.plot(times[peaks], scores_smooth[peaks], "rx", ms=10, label="peaks")
ax1.set_ylabel("SIFT matches with reference")
ax1.legend()
ax1.grid(alpha=0.3)

drifts = np.array(drifts)
ax2.plot(times, drifts, lw=0.8, color='tab:orange')
ax2.set_xlabel("time (s)")
ax2.set_ylabel("centroid drift (px)")
ax2.grid(alpha=0.3)
plt.show()
