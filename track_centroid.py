"""Track globe centroid across a video and plot its trajectory.

Usage: python track_centroid.py [video_path] [frame_step] [--start-frame START_FRAME]
                               [--trim-end-seconds SECONDS] [--hsv-preset PRESET]
                               [--live] [--show-mask] [--save-video OUTPUT.mp4]
       python track_centroid.py --frequency-csv PATH

Example:
    python track_centroid.py dataset/videos/sunbottom.mp4 100
    python track_centroid.py
"""
import argparse
from collections import deque
import csv
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import detrend, find_peaks

from segmentation.segmentation import SEGMENTERS


HSV_PRESETS = {
    "sunbottom": dict(
        h_low=0, h_high=179, s_low=0, s_high=255, v_low=230, v_high=255,
        morph_open_ksize=21, morph_close_ksize=11, blur_ksize=5, blur_sigma=2.0,
    ),
    "sun2": dict(
        h_low=5, h_high=40, s_low=10, s_high=255, v_low=150, v_high=255,
        morph_open_ksize=11, morph_close_ksize=11, blur_ksize=5, blur_sigma=2.0,
    ),
    "blue": dict(
        h_low=80, h_high=130, s_low=34, s_high=255, v_low=20, v_high=240,
        morph_open_ksize=5, morph_close_ksize=31, blur_ksize=5, blur_sigma=2.0,
    ),
}


def frequency_analysis(csv_path, output=None):
    """Analyse uniformly sampled ellipse and image-moments centroids."""
    columns = ("frame_number", "timestamp_s", "ellipse_cx_px", "ellipse_cy_px",
               "moments_cx_px", "moments_cy_px")
    with csv_path.open(newline="") as file:
        reader = csv.DictReader(file)
        if not set((*columns, "detection_valid")).issubset(reader.fieldnames or ()):
            raise ValueError("CSV is missing required centroid columns")
        measurements = []
        for row in reader:
            try:
                values = [float(row[column]) for column in columns]
            except (TypeError, ValueError):
                raise ValueError(f"Missing or invalid measurement on CSV line {reader.line_num}") from None
            if row["detection_valid"] != "True" or not np.isfinite(values).all():
                raise ValueError(f"Missing or invalid centroid on CSV line {reader.line_num}")
            measurements.append(values)

    n = len(measurements)
    if n < 8:
        raise ValueError("At least eight paired measurements are required")
    frames, times, ellipse_x, ellipse_y, moments_x, moments_y = np.array(measurements).T
    frame_steps = np.diff(frames)
    time_steps = np.diff(times)
    frame_step = frame_steps[0]
    dt = np.median(time_steps)
    if (np.any(frames < 0) or np.any(frames != np.floor(frames)) or frame_step <= 0
            or np.any(frame_steps != frame_step) or np.any(time_steps <= 0)
            or not np.allclose(time_steps, dt, rtol=1e-6, atol=0)):
        raise ValueError("Frame numbers or timestamps are irregular; check for missing rows")

    # CSV timestamps are frame_number / video FPS. Their spacing includes the frame step.
    sampling_frequency = 1 / dt
    fft_size = 8 * 2 ** (n - 1).bit_length()
    frequencies = np.fft.rfftfreq(fft_size, d=dt)
    window = np.hanning(n)
    print(f"Frequency analysis: {n} samples, frame step {int(frame_step)}, "
          f"sampling frequency {sampling_frequency:.6f} Hz")
    print(f"Original frequency resolution: {sampling_frequency / n:.6f} Hz "
          f"(zero-padded bin spacing: {sampling_frequency / fft_size:.6f} Hz)")

    fig, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
    for panels, (method, x, y) in zip(axes, (
        ("Ellipse", ellipse_x, ellipse_y),
        ("Image moments", moments_x, moments_y),
    )):
        coords = np.stack((x, y))
        displacement = detrend(coords - coords.mean(axis=1, keepdims=True), axis=1)
        fft = np.fft.rfft(displacement * window, n=fft_size, axis=1)
        power = np.abs(fft) ** 2 / (sampling_frequency * np.sum(window ** 2))
        power[:, 1:-1] *= 2  # One-sided power spectral density.
        spectra = np.vstack((power, power.sum(axis=0)))

        # Linear autocorrelation on detrended, unwindowed signals.
        acf_fft = np.fft.rfft(displacement, n=2 * n, axis=1)
        acf = np.fft.irfft(np.abs(acf_fft) ** 2, n=2 * n, axis=1)[:, :n // 2]
        correlations = np.vstack((acf, acf.sum(axis=0)))
        for ax, label, spectrum, correlation in zip(
            panels, ("Horizontal", "Vertical", "Combined"), spectra, correlations
        ):
            ax.set(title=f"{method} · {label}", xlabel="Frequency (Hz)", ylabel="PSD (px²/Hz)")
            ax.grid(alpha=0.3)
            if correlation[0] <= n * np.finfo(float).eps ** 2:
                print(f"  {method} {label}: no oscillation after detrending")
                continue
            peak = 1 + np.argmax(spectrum[1:])  # Exclude DC.
            frequency = frequencies[peak]
            # Use the first prominent positive peak to avoid choosing a later cycle.
            acf_peaks, _ = find_peaks(correlation / correlation[0], height=0, prominence=0.1)
            acf_period = f"{acf_peaks[0] * dt:.2f} s" if acf_peaks.size else "no prominent peak"
            print(f"  {method} {label}: {frequency:.6f} Hz, "
                  f"FFT period {1 / frequency:.2f} s, autocorrelation {acf_period}")
            ax.semilogx(frequencies[1:], spectrum[1:])
            ax.plot(frequency, spectrum[peak], "ro", label=f"{frequency:.4f} Hz")
            ax.legend()

    if output is None:
        output = csv_path.with_name("frequency_analysis.png")
    fig.savefig(output, dpi=150)
    print(f"Saved {output}")


ELLIPSE_COLOR = (0, 255, 0)
ELLIPSE_CENTRE_COLOR = (0, 0, 255)
MOMENTS_CENTRE_COLOR = (255, 0, 0)
TRAJECTORY_COLOR = (0, 255, 255)


def draw_label(image, label, origin, scale):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, label, origin, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, label, origin, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_trajectory(image, points):
    if len(points) > 1:
        cv2.polylines(image, [np.rint(points).astype(np.int32)], False,
                      TRAJECTORY_COLOR, 2, cv2.LINE_AA)


def annotate_frame(frame, ellipse, ellipse_centre, moments_centre, difference,
                   trajectory, running_mean):
    annotated = frame.copy()
    h, w = frame.shape[:2]
    scale = max(0.3, min(w / 1050, h / 600))
    radius = max(4, round(5 * scale))
    draw_trajectory(annotated, trajectory)
    if ellipse_centre is not None:
        cv2.ellipse(annotated, ellipse, ELLIPSE_COLOR, 2, cv2.LINE_AA)
    if moments_centre is not None:
        # An outer ring keeps both centres visible when their pixels overlap.
        cv2.circle(annotated, tuple(np.rint(moments_centre).astype(int)),
                   radius + 2, MOMENTS_CENTRE_COLOR, -1, cv2.LINE_AA)
    if ellipse_centre is not None:
        cv2.circle(annotated, tuple(np.rint(ellipse_centre).astype(int)),
                   radius, ELLIPSE_CENTRE_COLOR, -1, cv2.LINE_AA)

    def coordinates(centre):
        return "unavailable" if centre is None else f"X {centre[0]:.2f}, Y {centre[1]:.2f} px"

    displacement = "unavailable"
    if ellipse_centre is not None:
        dx, dy = ellipse_centre - running_mean
        displacement = f"horizontal {dx:+.2f} px, vertical {dy:+.2f} px"
    disagreement = "unavailable" if difference is None else f"{difference:.2f} px"
    for row, label in enumerate((
        f"Ellipse (red)  {coordinates(ellipse_centre)}",
        f"Image moments (blue)  {coordinates(moments_centre)}",
        f"Centroid disagreement (Euclidean)  {disagreement}",
        f"Ellipse displacement from running mean  {displacement}",
    ), start=2):
        draw_label(annotated, label, (10, round(row * 26 * scale)), scale)

    # Fit the recent path in a square at equal X/Y scale, zooming in on small motion.
    size = min(w // 3, h // 2, round(260 * scale))
    if size >= 48:
        panel = annotated[h - size - 6:h - 6, w - size - 6:w - 6]
        panel[:] = (24, 24, 24)
        panel_scale = min(scale, size / 280)
        draw_label(panel, "Ellipse trajectory (zoomed)", (6, max(12, round(22 * panel_scale))),
                   panel_scale)
        if trajectory:
            points = np.asarray(trajectory)
            low, high = points.min(axis=0), points.max(axis=0)
            zoom = size * 0.65 / max(20, np.max(high - low))
            projected = (points - (low + high) / 2) * zoom + size / 2
            draw_trajectory(panel, projected)
            cv2.circle(panel, tuple(np.rint(projected[-1]).astype(int)), 4,
                       ELLIPSE_CENTRE_COLOR, -1, cv2.LINE_AA)
            bar_length = max(1, round(5 * zoom))
            cv2.line(panel, (6, size - 10), (6 + bar_length, size - 10),
                     (255, 255, 255), 1)
            draw_label(panel, "5 px", (10 + bar_length, size - 6), panel_scale)
    return annotated, scale


def live_controls(frame, mask, show_mask, deadline, snapshot_path):
    """Handle input for this frame, including while decoding is paused."""
    window = "Task 2 centroid tracking"
    mask_window = "Refined HSV mask"
    cv2.imshow(window, frame)
    if show_mask:
        cv2.imshow(mask_window, mask)

    paused = False
    while True:
        wait_ms = 50 if paused else max(1, round((deadline - perf_counter()) * 1000))
        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) == 0:
            return show_mask, True
        if show_mask and cv2.getWindowProperty(mask_window, cv2.WND_PROP_VISIBLE) == 0:
            show_mask = False
        if key == ord(" "):
            paused = not paused
        elif key in (ord("s"), ord("S")):
            if cv2.imwrite(str(snapshot_path), frame):
                print(f"Saved {snapshot_path}")
            else:
                print(f"Could not save {snapshot_path}", file=sys.stderr)
        elif key in (ord("m"), ord("M")):
            show_mask = not show_mask
            if show_mask:
                cv2.namedWindow(mask_window, cv2.WINDOW_NORMAL)
                cv2.imshow(mask_window, mask)
                cv2.resizeWindow(mask_window, 640, round(640 * mask.shape[0] / mask.shape[1]))
            else:
                cv2.destroyWindow(mask_window)
            # Give HighGUI a chance to paint the change even at the end of a frame.
            continue
        if not paused and (key == 255 or perf_counter() >= deadline):
            return show_mask, False


parser = argparse.ArgumentParser(description="Track and plot a video centroid.")
default_video = Path(__file__).resolve().parent / "dataset/videos/sunbottom.mp4"
parser.add_argument("video_path", nargs="?", default=str(default_video))
parser.add_argument("frame_step", nargs="?", type=int, default=1,
                    help="sample every N frames (default: 1)")
parser.add_argument("--start-frame", type=int,
                    help="first frame index (default: 200, or 0 for shorter videos)")
parser.add_argument("--trim-end-seconds", type=float, default=15,
                    help="duration to exclude from the end (default: 15)")
parser.add_argument("--hsv-preset", choices=tuple(HSV_PRESETS),
                    help="HSV settings (default: sun2 for sun2.mp4, sunbottom otherwise)")
parser.add_argument("--frequency-csv", type=Path,
                    help="analyse centroid frequencies from an existing CSV without decoding video")
parser.add_argument("--live", action="store_true", help="display annotated frames while processing")
parser.add_argument("--show-mask", action="store_true", help="start live mode with the HSV mask visible")
parser.add_argument("--save-video", type=Path, metavar="OUTPUT.mp4",
                    help="save annotated samples as MP4, with or without live display")
args = parser.parse_args()
if args.frequency_csv is not None:
    try:
        frequency_analysis(args.frequency_csv)
    except (OSError, ValueError) as exc:
        sys.exit(f"Frequency analysis skipped: {exc}")
    sys.exit(0)

video_path = args.video_path
frame_step = args.frame_step
if frame_step <= 0:
    parser.error("frame_step must be positive")
if args.start_frame is not None and args.start_frame < 0:
    parser.error("--start-frame must be non-negative")
if not np.isfinite(args.trim_end_seconds) or args.trim_end_seconds < 0:
    parser.error("--trim-end-seconds must be finite and non-negative")
if args.show_mask and not args.live:
    parser.error("--show-mask requires --live")
if args.live and sys.platform.startswith("linux") and not (
    os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
):
    parser.error("--live requires a graphical display")
if args.save_video is not None:
    if args.save_video.suffix.lower() != ".mp4":
        parser.error("--save-video requires an .mp4 output path")
    source = Path(video_path)
    if (args.save_video.resolve() == source.resolve()
            or (args.save_video.exists() and source.exists() and args.save_video.samefile(source))):
        parser.error("--save-video must use a different path from the source video")

hsv_preset = args.hsv_preset or ("sun2" if Path(video_path).name.lower() == "sun2.mp4" else "sunbottom")

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    cap.release()
    sys.exit(f"Could not open video: {video_path}")

total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
if total <= 0 or not np.isfinite(fps) or fps <= 0:
    cap.release()
    sys.exit(f"Could not read frame count or frame rate: {video_path}")

start_frame = args.start_frame
if start_frame is None:
    start_frame = 200 if total > 200 else 0
if start_frame >= total:
    cap.release()
    parser.error(f"--start-frame must be less than the frame count ({total})")
if args.trim_end_seconds >= (total - start_frame) / fps:
    cap.release()
    parser.error("--trim-end-seconds leaves no frames to analyse")
end_frame = total - int(np.ceil(args.trim_end_seconds * fps))
if end_frame <= start_frame:
    cap.release()
    parser.error("--trim-end-seconds leaves no frames to analyse after frame rounding")
if start_frame and not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
    cap.release()
    sys.exit(f"Could not seek to frame {start_frame}: {video_path}")

sample_frames = range(start_frame, end_frame, frame_step)
print(f"Video: {video_path}")
print(f"HSV preset: {hsv_preset}")
print(f"Total frames: {total}, FPS: {fps:.1f}, Duration: {total/fps:.1f}s")
if start_frame:
    print(f"Excluded initial frames: 0–{start_frame - 1}")
if end_frame < total:
    print(f"Excluded final frames: {end_frame}–{total - 1} ({total - end_frame} frames)")
else:
    print("Excluded final frames: none")
print(f"Retained analysis duration: {(end_frame - start_frame) / fps:.2f}s "
      f"(frames {start_frame}–{end_frame - 1})")
print(f"Sampling every {frame_step} frames from frame {start_frame} ({len(sample_frames)} samples)")

seg = SEGMENTERS['hsv_ellipse'](**HSV_PRESETS[hsv_preset])
first_frame = None

csv_rows = []
next_frame = start_frame
annotate = args.live or args.save_video is not None
trajectory = deque(maxlen=max(2, round(2 * fps / frame_step)))
centre_sum = np.zeros(2)
centre_count = 0
show_mask = args.show_mask
video_writer = None

try:
    if args.live:
        cv2.namedWindow("Task 2 centroid tracking", cv2.WINDOW_NORMAL)
        if show_mask:
            cv2.namedWindow("Refined HSV mask", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Refined HSV mask", 640, 480)
        print("Live controls: Space pause/resume, Q or Esc stop, S save frame, M toggle mask")
    for frame_num in sample_frames:
        frame_started = perf_counter()
        # Advance sequentially through skipped frames without retrieving them.
        while next_frame < frame_num and cap.grab():
            next_frame += 1
        if next_frame != frame_num or not cap.grab():
            print(f"Could not read frame {next_frame}; stopping video decoding.", file=sys.stderr)
            break
        next_frame += 1

        ret, frame = cap.retrieve()
        cx = cy = moments_cx = moments_cy = area = difference = None
        major_axis = minor_axis = orientation = aspect_ratio = ellipse_area = None
        if ret:
            if first_frame is None:
                first_frame = frame

            seg.segment(frame)
            if seg.ellipse_fit is not None:
                (cx, cy), (width, height), angle = seg.ellipse_fit
                major_axis, minor_axis = max(width, height), min(width, height)
                # OpenCV reports the width-axis angle. Express the major axis modulo 180°.
                orientation = (angle + (90 if height > width else 0)) % 180
                if minor_axis > 0:
                    aspect_ratio = major_axis / minor_axis
                ellipse_area = np.pi * major_axis * minor_axis / 4

            if seg.contours:
                # Match the HSV segmenter's choice and keep only foreground pixels
                # inside that contour. The intersection preserves holes in the mask.
                biggest = max(seg.contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(biggest)
                contour_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(contour_mask, [biggest], -1, 255, cv2.FILLED,
                                 offset=(-x, -y))
                object_mask = cv2.bitwise_and(seg.color_mask[y:y + h, x:x + w], contour_mask)
                moments = cv2.moments(object_mask, binaryImage=True)
                area = int(moments['m00'])
                if area:
                    moments_cx = x + moments['m10'] / area
                    moments_cy = y + moments['m01'] / area
                    if cx is not None:
                        difference = np.hypot(cx - moments_cx, cy - moments_cy)

        csv_rows.append((frame_num, frame_num / fps, cx, cy, cx is not None,
                         moments_cx, moments_cy, area, difference,
                         major_axis, minor_axis, orientation, aspect_ratio, ellipse_area))
        if len(csv_rows) % 100 == 0:
            print(f"  Processed {len(csv_rows)}/{len(sample_frames)} samples (frame {frame_num})")
        if annotate:
            if cx is None:
                trajectory.clear()
                ellipse_centre = None
            else:
                ellipse_centre = np.array((cx, cy))
                trajectory.append(ellipse_centre)
                centre_sum += ellipse_centre
                centre_count += 1
            if ret:
                moments_centre = None if moments_cx is None else (moments_cx, moments_cy)
                annotated, scale = annotate_frame(
                    frame, seg.ellipse_fit, ellipse_centre, moments_centre, difference,
                    trajectory, centre_sum / centre_count if centre_count else None,
                )
                processing_fps = 1 / (perf_counter() - frame_started)
                draw_label(annotated,
                           f"Frame {frame_num}  |  Video {frame_num / fps:.2f} s"
                           f"  |  Processing {processing_fps:.1f} FPS",
                           (10, round(26 * scale)), scale)
                if args.save_video is not None:
                    if video_writer is None:
                        height, width = annotated.shape[:2]
                        # MP4 encoders typically require even dimensions.
                        pad_height, pad_width = height % 2, width % 2
                        video_writer = cv2.VideoWriter(
                            str(args.save_video), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps / frame_step, (width + pad_width, height + pad_height),
                        )
                        if not video_writer.isOpened():
                            sys.exit(f"Could not open MP4 for writing: {args.save_video}")
                    video_writer.write(cv2.copyMakeBorder(
                        annotated, 0, pad_height, 0, pad_width, cv2.BORDER_CONSTANT,
                    ) if pad_height or pad_width else annotated)
                if args.live:
                    if frame is first_frame:
                        cv2.resizeWindow("Task 2 centroid tracking", 1100,
                                         round(1100 * frame.shape[0] / frame.shape[1]))
                    # Reserve only the time left after processing this sample.
                    snapshot_path = Path(f"{Path(video_path).stem}_frame_{frame_num:06d}.png")
                    show_mask, stopped = live_controls(
                        annotated, seg.color_mask, show_mask, frame_started + frame_step / fps,
                        snapshot_path,
                    )
                    if stopped:
                        break
finally:
    cap.release()
    if video_writer is not None:
        video_writer.release()
    if args.live:
        cv2.destroyAllWindows()

partial = len(csv_rows) < len(sample_frames)
suffix = "_partial" if partial else ""
if partial:
    print(f"Partial results: processed {len(csv_rows)}/{len(sample_frames)} samples.")
if video_writer is not None:
    print(f"Saved {'partial ' if partial else ''}annotated video to {args.save_video}")

csv_path = Path(f"centroid_data{suffix}.csv")

with csv_path.open("w", newline="") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(("frame_number", "timestamp_s", "ellipse_cx_px", "ellipse_cy_px",
                     "detection_valid", "moments_cx_px", "moments_cy_px",
                     "area_px", "centroid_difference_px",
                     "ellipse_major_axis_px", "ellipse_minor_axis_px",
                     "ellipse_major_axis_angle_deg", "ellipse_aspect_ratio", "ellipse_area_px2"))
    writer.writerows(csv_rows)
print(f"Saved {csv_path}")

if not csv_rows:
    sys.exit("No sampled frames were decoded.")

# Convert missing measurements to NaN so Matplotlib breaks lines at gaps.
(_, times, cxs, cys, valid, _, _, foreground_areas, differences,
 major_axes, minor_axes, _, aspect_ratios, ellipse_areas) = np.array(csv_rows, dtype=float).T
valid = valid.astype(bool)
valid_indices = np.flatnonzero(valid)
print(f"Detection success rate: {valid.mean():.2%} ({valid.sum()}/{len(valid)})")
if not valid.any():
    sys.exit("No valid ellipse centroids found for swing analysis.")

valid_xs, valid_ys = cxs[valid], cys[valid]
mean_x, mean_y = valid_xs.mean(), valid_ys.mean()
dx, dy = cxs - mean_x, cys - mean_y
resultant = np.hypot(dx, dy)
valid_resultant = resultant[valid]

print("Swing measurements (pixels)")
for axis, coords, mean in (("X", valid_xs, mean_x), ("Y", valid_ys, mean_y)):
    low, high = coords.min(), coords.max()
    peak_to_peak = high - low
    print(f"  {axis} mean: {mean:.2f}, min: {low:.2f}, max: {high:.2f}, "
          f"peak-to-peak: {peak_to_peak:.2f}, half-range amplitude: {peak_to_peak / 2:.2f}, "
          f"standard deviation: {coords.std():.2f}")
print(f"  Maximum resultant displacement: {valid_resultant.max():.2f}")
print(f"  RMS resultant displacement: {np.sqrt(np.mean(valid_resultant ** 2)):.2f}")
paired_differences = differences[np.isfinite(differences)]
if paired_differences.size:
    print(f"  Ellipse–moments centroid difference ({paired_differences.size} pairs): "
          f"mean {paired_differences.mean():.2f}, max {paired_differences.max():.2f}")
else:
    print("  Ellipse–moments centroid difference: no paired measurements")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(f"Centroid Tracking — {video_path}", fontsize=14, fontweight='bold')

# Trajectory overlay on first frame
axes[0].imshow(first_frame[:, :, ::-1])
axes[0].plot(cxs, cys, 'r.-', markersize=8, linewidth=1.5)
axes[0].plot(cxs[valid_indices[0]], cys[valid_indices[0]], 'go', markersize=12, label='Start')
axes[0].plot(cxs[valid_indices[-1]], cys[valid_indices[-1]], 'rs', markersize=12, label='End')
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

fig.tight_layout()
fig.savefig(f"centroid_track{suffix}.png", dpi=150, bbox_inches='tight')
print(f"Saved centroid_track{suffix}.png")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, displacement, title in (
    (axes[0, 0], dx, "Horizontal Displacement"),
    (axes[0, 1], dy, "Vertical Displacement"),
    (axes[1, 0], resultant, "Resultant Displacement"),
):
    ax.plot(times, displacement, '.-', markersize=2)
    ax.set(title=title, xlabel="Time (s)", ylabel="Displacement (px)")
    ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(cxs, cys, '.-', markersize=2)
ax.set(title="Centroid Trajectory (Zoomed)", xlabel="X (px)", ylabel="Y (px)")
ax.set_aspect('equal', adjustable='box')
ax.invert_yaxis()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(f"swing_analysis{suffix}.png", dpi=150, bbox_inches='tight')
print(f"Saved swing_analysis{suffix}.png")

fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True, constrained_layout=True)
fig.suptitle(f"Ellipse Shape and Centroid — {Path(video_path).name}")
axes[0].plot(times, major_axes, label="Major axis")
axes[0].plot(times, minor_axes, label="Minor axis")
axes[0].set_ylabel("Axis length (px)")
axes[0].legend()
axes[1].plot(times, aspect_ratios)
axes[1].set_ylabel("Major / minor")
axes[2].plot(times, ellipse_areas, label="Fitted ellipse")
axes[2].plot(times, foreground_areas, label="Segmented foreground")
axes[2].set_ylabel("Area (px²)")
axes[2].legend()
axes[3].plot(times, dx)
axes[3].set(ylabel="Horizontal displacement (px)", xlabel="Time (s)")
for ax in axes:
    ax.grid(alpha=0.3)
fig.savefig(f"shape_analysis{suffix}.png", dpi=150)
print(f"Saved shape_analysis{suffix}.png")

try:
    frequency_analysis(csv_path, Path(f"frequency_analysis{suffix}.png"))
except (OSError, ValueError) as exc:
    print(f"Frequency analysis skipped: {exc}", file=sys.stderr)
plt.show()
