"""Track the AO with the team's adaptive HSV segmenter in any capture source."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from segmentation.segmentation import SEGMENTERS


def centre(mask):
    moments = cv2.moments(mask, binaryImage=True)
    if not moments['m00']:
        return np.array([np.nan, np.nan])
    return np.array([moments['m10'], moments['m01']]) / moments['m00']


def measure(frame, segmenter):
    mask = segmenter.segment(frame)
    if mask.mean() < .02 or segmenter._ransac_inlier_ratio < .5:
        mask = np.zeros_like(mask)
    return mask, centre(mask)


def annotate(frame, mask, xy):
    overlay = frame.copy()
    if np.isfinite(xy).all():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)
        x, y = np.rint(xy).astype(int)
        cv2.drawMarker(overlay, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
        label = f'Centroid ({xy[0]:.2f}, {xy[1]:.2f}) px'
    else:
        label = 'No valid AO mask'
    cv2.putText(overlay, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
    return overlay


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')


def save_example(out, name, frame, mask, xy):
    write_image(out / f'{name}_mask.png', mask * 255)
    write_image(out / f'{name}_centroid.png', annotate(frame, mask, xy))


def table(path, headers, rows):
    with path.open('x', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def background_patch(frame, roi):
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 - 1 < frame.shape[1] and 0 <= y0 < y1 - 1 < frame.shape[0]):
        raise ValueError('Background ROI must fit inside the image and be at least 2 × 2 pixels.')
    return cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)


def track(cap, segmenter, out, fps, preview, roi, max_frames):
    rows = []
    origin = np.full(2, np.nan)
    start = None
    with (out / 'centroid_track.csv').open('x', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['frame', 'time_s', 'x_px', 'y_px', 'dx_px', 'dy_px', 'mask_pixels',
                         'ellipse_inlier_ratio', 'background_dx_px', 'background_dy_px',
                         'background_response'])
        try:
            while max_frames is None or len(rows) < max_frames:
                ok, frame = cap.read()
                received = monotonic()
                if not ok:
                    break
                index = len(rows)
                mask, xy = measure(frame, segmenter)
                if not np.isfinite(origin).all() and np.isfinite(xy).all():
                    origin = xy.copy()
                if index == 0:
                    start = received
                    save_example(out, 'video_first', frame, mask, xy)
                    if roi:
                        reference = background_patch(frame, roi)
                        window = cv2.createHanningWindow(reference.shape[::-1], cv2.CV_32F)
                        control = frame.copy()
                        x0, y0, x1, y1 = roi
                        cv2.rectangle(control, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 2)
                        write_image(out / 'background_roi.png', control)
                shift, response = ([np.nan, np.nan], np.nan)
                if roi:
                    patch = background_patch(frame, roi)
                    shift, response = cv2.phaseCorrelate(reference.copy(), patch, window)
                # Camera frames use host receipt time. Video files use their playback timeline.
                seconds = received - start if fps is None else index / fps
                row = (index, seconds, *xy, *(xy - origin), int(mask.sum()),
                       segmenter._ransac_inlier_ratio, *shift, response)
                rows.append(row)
                writer.writerow(row)
                file.flush()
                if preview:
                    cv2.imshow('AO centroid - press Q to finish', annotate(frame, mask, xy))
                    if (cv2.waitKey(1) & 0xff) in (ord('q'), ord('Q'), 27):
                        break
        except KeyboardInterrupt:
            print('Capture stopped. Saving the motion plots.')
    return np.asarray(rows)


def dominant_period(times, motion):
    if len(times) < 5 or times[-1] < 4 or not np.isfinite(motion).all():
        return np.nan
    gaps = np.diff(times)
    step = np.median(gaps)
    if step <= 0 or np.any(gaps <= 0) or gaps.max() > 4 * step:
        return np.nan
    axis = np.argmax(np.ptp(motion, axis=0))
    # Regularise timestamps for the spectrum only. CSV and plots keep raw samples.
    signal = np.interp(np.arange(0, times[-1] + step / 2, step), times, motion[:, axis])
    freq = np.fft.rfftfreq(len(signal), step)
    power = np.abs(np.fft.rfft((signal - signal.mean()) * np.hanning(len(signal))))
    band = np.flatnonzero((freq >= 3 / times[-1]) & (freq <= 3))
    if not band.size or np.max(power[band]) <= np.finfo(float).eps:
        return np.nan
    return 1 / freq[band[np.argmax(power[band])]]


def save_motion(out, data, source, fps, expected):
    valid = np.isfinite(data[:, 2:4]).all(axis=1)
    motion = data[:, 4:6]
    good_background = (data[:, 10] >= .2) & np.isfinite(data[:, 8:10]).all(axis=1)
    background = np.where(good_background[:, None], data[:, 8:10], np.nan)
    if good_background.any():
        background -= np.nanmedian(background, axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    for j, label in enumerate(('Horizontal', 'Vertical')):
        axes[j].plot(data[:, 1], motion[:, j], label='Raw mask centroid')
        if good_background.any():
            axes[j].plot(data[:, 1], background[:, j], alpha=.7, label='Background translation')
        axes[j].set(xlabel='Elapsed time (s)', ylabel=f'{label} displacement (px)')
    axes[0].legend(fontsize=8)
    axes[2].plot(motion[:, 0], motion[:, 1], linewidth=.7)
    axes[2].set(xlabel='Horizontal displacement (px)', ylabel='Vertical displacement (px)',
                title='2D centroid trajectory', aspect='equal')
    axes[2].invert_yaxis()
    fig.savefig(out / 'centroid_displacement.png', dpi=160)
    plt.close(fig)

    span = np.ptp(motion[valid], axis=0) if valid.any() else [np.nan] * 2
    robust_span = (np.diff(np.percentile(motion[valid], [5, 95], axis=0), axis=0)[0]
                   if valid.any() else [np.nan] * 2)
    background_rms = np.sqrt(np.nanmean(background**2, axis=0)) if good_background.any() else [np.nan]*2
    period = dominant_period(data[:, 1], motion)
    table(out / 'motion_summary.csv',
          ['source', 'timestamp_basis', 'video_fps', 'header_frames', 'processed_frames',
           'valid_frames', 'elapsed_s', 'background_valid_frames', 'x_span_px', 'y_span_px',
           'x_p95_p05_px', 'y_p95_p05_px', 'background_x_rms_px', 'background_y_rms_px',
           'dominant_period_s'],
          [(source, 'host_monotonic' if fps is None else 'frame_index/video_fps', fps, expected,
            len(data), int(valid.sum()), data[-1, 1], int(good_background.sum()),
            *span, *robust_span, *background_rms, period)])
    print(f'{valid.sum()}/{len(data)} valid centroids. Peak-to-peak x/y: '
          f'{span[0]:.2f}/{span[1]:.2f} px. Results: {out}')


def run(args):
    cv2.setNumThreads(1)
    native_source = args.camera if args.camera is not None else str(args.video)
    live = args.camera is not None
    source = f'camera:{native_source}' if live else str(args.video)
    # Same Sun profile and adaptive saturation search used by the team tracker.
    segmenter = SEGMENTERS['adaptive_hsv'](h_low=10, h_high=35, v_low=100, v_high=255,
                                           s_candidates=list(range(5, 50, 3)),
                                           ransac_iter=500, ransac_thresh=2.0)
    cap = cv2.VideoCapture(native_source)
    preview = args.preview
    fps = expected = None
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open {source}')
        if not live:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f'Cannot read playback FPS from {source}')
            expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        args.out.mkdir(parents=True, exist_ok=False)
        if args.image:
            image = cv2.imread(str(args.image))
            if image is None:
                raise ValueError(f'Could not read {args.image}')
            mask, xy = measure(image, segmenter)
            save_example(args.out, 'still', image, mask, xy)
            table(args.out / 'still_centroid.csv', ['image', 'x_px', 'y_px', 'mask_pixels'],
                  [(args.image.name, *xy, int(mask.sum()))])
        data = track(cap, segmenter, args.out, fps, preview, args.background_roi, args.max_frames)
    finally:
        cap.release()
        if preview:
            cv2.destroyAllWindows()
    if not data.size:
        raise ValueError(f'No frames decoded from {source}')
    save_motion(args.out, data, source, fps, expected)


def camera_source(text):
    return int(text) if text.isdecimal() else text


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--video', type=Path, help='Local or mounted Drive video file')
    sources.add_argument('--camera', type=camera_source, help='Arducam index or /dev/video device path')
    parser.add_argument('--image', type=Path, help='Optional separate Task 2A still')
    parser.add_argument('--out', type=Path, required=True, help='New directory for plots, masks and CSVs')
    parser.add_argument('--background-roi', type=int, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'))
    parser.add_argument('--preview', action=argparse.BooleanOptionalAction, default=True,
                        help='Show the centroid overlay by default; use --no-preview for batch runs')
    parser.add_argument('--max-frames', type=int, help='Optional limit for short tests')
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error('--max-frames must be positive')
    run(args)
