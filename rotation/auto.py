"""
Task 3c/3d/3e: rotation period and angular velocity of the AO using SIFT.

3c: match every frame with a reference frame. The match count peaks each time
    the AO comes back to its start position, the gap between peaks is one rotation.
3d: prints FPS and processing time for every frame.
3e: angular velocity for every frame, using only the current and past frames.

Run: python rotation_auto.py   (Q to stop)
"""
import time
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from collections import deque
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from segmentation.segmentation import SEGMENTERS

VIDEO = "Dataset_25/sun_long_1.mp4"
SHOW = True
STEP = 1                # process every STEP-th frame
REF_SEARCH_FRAMES = 50  # pick the reference from this many frames at the start
PATCH = 256             # crop size
MIN_PERIOD_S = 300      # peaks closer than this are the same rotation
LAG = 10.0              # angular velocity: compare with the frame this many seconds ago
F_CAM = 912.39          # A20 focal length fx in pixels (chessboard calibration at 1280x800)

sift = cv2.SIFT_create(nfeatures=800)
matcher = cv2.BFMatcher()

# SIFT only looks at the middle of the sun, the edge is squashed
centre_mask = np.zeros((PATCH, PATCH), np.uint8)
cv2.circle(centre_mask, (PATCH // 2, PATCH // 2), int(0.75 * PATCH / 2), 255, -1)   # inner 75% of the sun's radius


def make_segmenter(first_frame):
    # adaptive HSV picks s_low on the first frame, then fast HSV uses it for every frame
    adaptive = SEGMENTERS['adaptive_hsv'](h_low=8, h_high=35, v_low=40, v_high=255,
                                          morph_close_ksize=31, ransac_iter=500, ransac_thresh=2.0)
    adaptive.segment(first_frame)
    s_low = adaptive._chosen_s_low
    print(f"s_low = {s_low}")
    return SEGMENTERS['hsv_ellipse'](blur_ksize=5, blur_sigma=2.0, h_low=8, h_high=35,
                                     s_low=s_low, s_high=255, v_low=40, v_high=255,
                                     morph_close_ksize=31)


def sun_patch(frame, ellipse):
    (cx, cy), (w, h), _ = ellipse
    r = max(w, h) / 2
    padded = cv2.copyMakeBorder(frame, PATCH, PATCH, PATCH, PATCH, cv2.BORDER_CONSTANT)
    x0, y0 = int(cx - r) + PATCH, int(cy - r) + PATCH
    crop = padded[y0:y0 + int(2 * r), x0:x0 + int(2 * r)]
    return cv2.cvtColor(cv2.resize(crop, (PATCH, PATCH)), cv2.COLOR_BGR2GRAY)


def good_matches(des1, des2):
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return []
    return [m for m, n in matcher.knnMatch(des1, des2, k=2) if m.distance < 0.75 * n.distance]


def to_ball(pts):
    # pixel in the crop -> 3D point on the front of a unit ball D radii from the camera
    rays = np.column_stack([pts - PATCH / 2, np.full(len(pts), FOCAL)])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    b = rays[:, 2] * D
    dist = b - np.sqrt(np.clip(b ** 2 - (D ** 2 - 1), 0, None))
    return dist[:, None] * rays - [0, 0, D]


def rotation_angle(old, new):
    # degrees the sun turned between two frames
    good = good_matches(old[1], new[1])
    if len(good) < 10:
        return None
    A = to_ball(old[0][[m.queryIdx for m in good]])
    B = to_ball(new[0][[m.trainIdx for m in good]])
    U, _, Vt = np.linalg.svd(A.T @ B)       # best rotation from A to B (Kabsch)
    R = Vt.T @ U.T
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def show_live(frame, ellipse, patch, kp, t, score, best, fps, proc, omega):
    view = frame.copy()
    if ellipse is not None:
        cv2.ellipse(view, ellipse, (0, 255, 0), 3)
    view = cv2.resize(view, (640, 400))

    side = np.zeros((400, 300, 3), np.uint8)
    font, white, grey, dark = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255), (170, 170, 170), (80, 80, 80)
    if patch is not None:
        img = cv2.drawKeypoints(patch, kp, None, color=(0, 255, 255))
        cv2.circle(img, (PATCH // 2, PATCH // 2), int(PATCH * 0.38), (128, 128, 128), 1, cv2.LINE_AA)
        side[10:250, 30:270] = cv2.resize(img, (240, 240))

    cv2.putText(side, f"matches: {score}", (10, 266), font, 0.45, white, 1, cv2.LINE_AA)
    cv2.rectangle(side, (10, 273), (290, 283), dark, 1)
    fill = int(280 * min(score / max(best, 1), 1.0))
    if fill > 0:
        cv2.rectangle(side, (10, 273), (10 + fill, 283), (0, 0, 255), -1)
    cv2.line(side, (10, 296), (290, 296), dark, 1)

    stats = [("FPS", f"{fps:.1f}"),
             ("Processing time (per frame)", f"{proc * 1000:.1f} ms"),
             ("Time", f"{t:.2f} s"),
             ("Ang. velocity", f"{omega:.3f} deg/s" if omega else "warming up"),
             ("Rotation", f"{360 / omega:.0f} s/rot" if omega else "-")]
    for i, (label, value) in enumerate(stats):
        y = 315 + 19 * i
        width = cv2.getTextSize(value, font, 0.45, 1)[0][0]
        cv2.putText(side, label, (10, y), font, 0.45, grey, 1, cv2.LINE_AA)
        cv2.putText(side, value, (290 - width, y), font, 0.45, white, 1, cv2.LINE_AA)

    cv2.imshow("Sun rotation tracker (SIFT) - press Q to quit", np.hstack([view, side]))
    return cv2.waitKey(1) & 0xFF != ord('q')


cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
ok, frame = cap.read()
segmenter = make_segmenter(frame)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# camera distance in sun radii (D) and the focal length in the crop, from the calibrated f and the sun's size
segmenter.segment(frame)
r = max(segmenter.ellipse_fit[1]) / 2
D = np.sqrt(1 + (F_CAM / r) ** 2)
FOCAL = (PATCH / 2) * F_CAM / r
print(f"Sun radius {r:.0f} px -> D = {D:.2f} sun radii, crop focal = {FOCAL:.0f}")

# Pass 1: the frame with the most SIFT features out of the first REF_SEARCH_FRAMES is the reference
ref, ref_centre, ref_idx, most = None, None, 0, 0
found, idx = 0, 0
while found < REF_SEARCH_FRAMES:
    ok, frame = cap.read()
    if not ok:
        break
    idx += 1
    if idx % STEP:
        continue
    segmenter.segment(frame)
    ellipse = segmenter.ellipse_fit
    if ellipse is None:
        continue
    found += 1
    kp, des = sift.detectAndCompute(sun_patch(frame, ellipse), centre_mask)
    if len(kp) > most:
        ref, ref_centre, ref_idx, most = des, np.float32(ellipse[0]), idx, len(kp)
print(f"Reference: frame {ref_idx} with {most} features")

# Pass 2: go back to the reference frame and run through the video
cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
history = deque(maxlen=int(LAG * fps / STEP))   # last LAG seconds of frames
times, scores, drifts, proc_times, omegas = [], [], [], [], []
step_times = []     # time taken by each step, one row per frame
idx = ref_idx
while True:
    ok, frame = cap.read()
    if not ok:
        break
    idx += 1
    if idx % STEP:
        continue
    t = idx / fps
    t0 = time.perf_counter()

    segmenter.segment(frame)
    ellipse = segmenter.ellipse_fit
    t1 = time.perf_counter()
    patch, kp, score, omega = None, [], 0, None
    if ellipse is not None:
        patch = sun_patch(frame, ellipse)
        t2 = time.perf_counter()
        kp, des = sift.detectAndCompute(patch, centre_mask)
        pts = np.float32([k.pt for k in kp]).reshape(-1, 2)
        t3 = time.perf_counter()

        # 3c: matches with the reference frame
        score = len(good_matches(ref, des))
        times.append(t)
        scores.append(score)
        drifts.append(np.linalg.norm(np.float32(ellipse[0]) - ref_centre))
        t4 = time.perf_counter()

        # 3e: angle turned since the oldest frame we kept (LAG seconds ago)
        if len(history) >= fps / STEP:          # wait for 1 s of past frames
            t_old, old = history[0]
            angle = rotation_angle(old, (pts, des))
            if angle is not None:
                omega = angle / (t - t_old)
                omegas.append((t, omega))
        history.append((t, (pts, des)))
        t5 = time.perf_counter()
        step_times.append([t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4])

    proc = time.perf_counter() - t0
    proc_times.append(proc)
    w = f"{omega:.3f} deg/s ({360 / omega:.0f} s/rotation)" if omega else "warming up"
    print(f"FPS: {fps:.1f} / Processing time: {proc:.3f}s / angular velocity: {w}")

    if SHOW and not show_live(frame, ellipse, patch, kp, t, score, max(scores[1:], default=1), fps, proc, omega):
        break

cap.release()
cv2.destroyAllWindows()

proc_times = np.array(proc_times)
print(f"\nProcessing time: mean {proc_times.mean() * 1000:.1f} ms, max {proc_times.max() * 1000:.1f} ms "
      f"(1/fps = {1000 / fps:.1f} ms)")


def print_row(name, sec):
    ms = np.array(sec) * 1000
    print(f"{name:<14}{ms.mean():>8.1f}{np.median(ms):>9.1f}{np.percentile(ms, 99):>8.1f}{ms.max():>8.1f}")


# 3d: time taken by each step (99% = 99 out of 100 frames were faster than this)
print(f"\n{'Step (ms)':<14}{'mean':>8}{'median':>9}{'99%':>8}{'max':>8}")
if step_times:
    for name, column in zip(["Segmentation", "Crop", "SIFT", "Matching", "Ang. velocity"], np.array(step_times).T):
        print_row(name, column)
print_row("Total", proc_times)
over = (proc_times > 1 / fps).sum()
print(f"Frames over {1000 / fps:.1f} ms: {over} of {len(proc_times)} ({100 * over / len(proc_times):.2f}%)\n")

omega_t, omega_v = np.array(omegas).T if omegas else (np.array([]), np.array([]))
if len(omega_v):
    print(f"3e average angular velocity: {omega_v.mean():.3f} deg/s -> {360 / omega_v.mean():.0f} s/rotation")

# 3c: peaks in the (smoothed) match count = back at the start position
times, scores = np.array(times), np.array(scores)
win = max(1, int(fps / STEP))              # smooth over ~1 s
smooth = np.convolve(scores, np.ones(win) / win, mode='same')
after_start = times - times[0] > 10
peaks, _ = find_peaks(smooth, distance=int(MIN_PERIOD_S * fps / STEP), prominence=0.3 * smooth[after_start].max())
peaks = peaks[times[peaks] - times[0] > MIN_PERIOD_S / 2]
peak_times = np.concatenate([[times[0]], times[peaks]])
periods = np.diff(peak_times)

print("Peak times (s):", np.round(peak_times, 1))
print("Each rotation (s):", np.round(periods, 1))
if len(periods):
    period = (peak_times[-1] - peak_times[0]) / len(periods)
    print(f"3c rotation period: {period:.1f} s over {len(periods)} rotations (+/- {periods.std():.1f} s), "
          f"{360 / period:.3f} deg/s")

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
ax1.plot(times, scores, lw=0.5, alpha=0.4, label="raw")
ax1.plot(times, smooth, lw=1.5, label="smoothed")
ax1.plot(times[peaks], smooth[peaks], "rx", ms=10, label="peaks")
ax1.set_ylabel("matches with reference frame")
ax1.legend()
ax2.plot(times, drifts, lw=0.8, color='tab:orange')
ax2.set_ylabel("centre drift (px)")
ax3.plot(omega_t, omega_v, lw=0.8, color='tab:green')
ax3.set_ylabel("angular velocity (deg/s)")
ax3.set_xlabel("time (s)")
for ax in (ax1, ax2, ax3):
    ax.grid(alpha=0.3)
plt.show()
