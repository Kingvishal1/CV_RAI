"""
Task 1c: ROC curves for segmentation methods on the test set (Easy, Medium, Hard).

Three methods are compared:
  1. Colour (B - R) + ellipse fit   — varies the B-R threshold
  2. Hybrid (B-R ellipse + Canny)   — varies the B-R threshold
  3. Canny + Colour (no ellipse)    — varies the B-R threshold

Run:  python evals.py      -> prints tables and saves evals/roc.png
"""
import glob
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import cv2
import matplotlib.pyplot as plt
import numpy as np

from segmentation.segmentation import SEGMENTERS


DATASET = "Dataset_25"
ALL_SETS = ["Easy", "Medium", "Hard"]

# Thresholds to sweep for each method
BR_THRESHOLDS = list(range(0, 62, 2))
HYBRID_THRESHOLDS = list(range(0, 62, 2))
CANNY_THRESHOLDS = list(range(0, 62, 2))
HSV_THRESHOLDS = list(range(0, 62, 2))  # sweeps s_low (saturation lower bound)


# --------------- Method 1: B-R + ellipse ---------------

def segment_br(img_u8, thresh):
    """B-R blueness pipeline with ellipse fit. Returns a 0/1 mask."""
    img_float = img_u8.astype(np.float32) / 255.0
    segm = SEGMENTERS['br_ellipse'](
        blur_ksize=5, blur_sigma=2.0,
        color_thresh=thresh,
    )
    mask = segm.segment(img_float)
    return (mask > 0).astype(np.uint8)


# --------------- Method 2: Hybrid (B-R ellipse + Canny) ---------------

def segment_hybrid(img_u8, thresh):
    """Hybrid pipeline. Varies the B-R colour threshold."""
    img_float = img_u8.astype(np.float32) / 255.0
    segm = SEGMENTERS['hybrid'](
        blur_ksize=5, blur_sigma=1.0,
        color_thresh=thresh,
        canny_low=50, canny_high=100,
        dilate_iter=10, morph_ksize=5, edge_close_ksize=15,
    )
    mask = segm.segment(img_float)
    return (mask > 0).astype(np.uint8)


# --------------- Method 3: Canny + Colour (no ellipse) ---------------

def segment_canny(img_u8, thresh):
    """Canny colour pipeline without ellipse prior. Returns a 0/1 mask."""
    img_float = img_u8.astype(np.float32) / 255.0
    segm = SEGMENTERS['canny_color'](
        blur_ksize=5, blur_sigma=2.0,
        color_thresh=thresh,
        canny_low=50, canny_high=100,
        dilate_iter=10, morph_ksize=5, edge_close_ksize=15,
    )
    mask = segm.segment(img_float)
    return (mask > 0).astype(np.uint8)


# --------------- Method 4: HSV + Ellipse ---------------

# Blue hue centre ~100 in OpenCV HSV (0-180 scale)
_HSV_H_CENTRE = 100

def segment_hsv(img_u8, thresh):
    """HSV thresholding with ellipse fit. Sweeps combined H+S strictness.

    thresh=0  → H=[0,180], S=[0,255]  (accept everything)
    thresh=60 → H=[70,130], S=[60,255] (very selective)

    H narrows symmetrically around blue centre (100).
    S floor rises linearly with thresh.
    V is always [0,255] (ignored).
    """
    img_float = img_u8.astype(np.float32) / 255.0
    # Hue: narrow from [0,180] toward [70,130] as thresh increases
    h_half = int(90 - thresh * 90 / 60)  # 90 → ~0 as thresh → 60
    h_low = max(_HSV_H_CENTRE - h_half, 0)
    h_high = min(_HSV_H_CENTRE + h_half, 180)
    # Saturation: floor rises with thresh
    s_low = thresh

    segm = SEGMENTERS['hsv_ellipse'](
        blur_ksize=5, blur_sigma=2.0,
        h_low=h_low, h_high=h_high,
        s_low=s_low, s_high=255,
        v_low=0, v_high=255,
    )
    mask = segm.segment(img_float)
    return (mask > 0).astype(np.uint8)


# --------------- Shared evaluation logic ---------------

def load_test_set(sets=None):
    """Load images and ground-truth masks. Returns dict: set_name -> [(img, gt), ...]"""
    if sets is None:
        sets = ALL_SETS
    data = {}
    for s in sets:
        items = []
        for p in sorted(glob.glob(os.path.join(DATASET, s, "images", "*.png"))):
            img = cv2.imread(p)
            gt = cv2.imread(p.replace("images", "masks"), cv2.IMREAD_GRAYSCALE) > 0
            items.append((img, gt))
        data[s] = items
    return data


def evaluate(data, segment_fn, thresholds, label):
    """Run a segmentation function across thresholds, return (fprs, tprs)."""
    tprs, fprs = [], []
    for T in thresholds:
        TP = FP = FN = TN = 0
        for img, gt in data:
            pred = segment_fn(img, T) > 0
            TP += np.sum(pred & gt)
            FP += np.sum(pred & ~gt)
            FN += np.sum(~pred & gt)
            TN += np.sum(~pred & ~gt)
        tpr = TP / (TP + FN)
        fpr = FP / (FP + TN)
        tprs.append(tpr)
        fprs.append(fpr)

    tprs, fprs = np.array(tprs), np.array(fprs)
    J = tprs - fprs
    best = int(np.argmax(J))
    return fprs, tprs, best


# Map method names to functions (for pickling across processes)
SEG_FN_MAP = {
    "segment_br": segment_br,
    "segment_hybrid": segment_hybrid,
    "segment_canny": segment_canny,
    "segment_hsv": segment_hsv,
}

METHODS = [
    ("B-R + Ellipse",  "segment_br",     BR_THRESHOLDS,     "o-", "tab:blue"),
    ("Hybrid",         "segment_hybrid", HYBRID_THRESHOLDS, "^-", "tab:green"),
     # ("Canny + Colour", "segment_canny",  CANNY_THRESHOLDS,  "s-", "tab:red"),
    ("HSV + Ellipse",  "segment_hsv",    HSV_THRESHOLDS,    "D-", "tab:orange"),
]


def _worker(args):
    """Worker for parallel evaluation. Loads images itself to avoid pickling."""
    difficulty, method_name, fn_name, thresholds, image_paths = args
    seg_fn = SEG_FN_MAP[fn_name]

    data = []
    for p in image_paths:
        img = cv2.imread(p)
        gt = cv2.imread(p.replace("images", "masks"), cv2.IMREAD_GRAYSCALE) > 0
        data.append((img, gt))

    label = f"{difficulty}-{method_name}"
    fprs, tprs, best = evaluate(data, seg_fn, thresholds, label)
    return difficulty, method_name, fn_name, thresholds, fprs, tprs, best


def _get_image_paths(sets=None):
    """Return dict: set_name -> [image_path, ...]"""
    if sets is None:
        sets = ALL_SETS
    paths = {}
    for s in sets:
        paths[s] = sorted(glob.glob(os.path.join(DATASET, s, "images", "*.png")))
    return paths


def main():
    paths_by_set = _get_image_paths(ALL_SETS)
    total = sum(len(v) for v in paths_by_set.values())
    print(f"{total} test images across {list(paths_by_set.keys())}")

    # Build all jobs: (difficulty, method_name, fn_name, thresholds, image_paths)
    jobs = []
    for difficulty in ALL_SETS:
        for method_name, fn_name, thresholds, marker, color in METHODS:
            jobs.append((difficulty, method_name, fn_name, thresholds, paths_by_set[difficulty]))

    n_workers = min(len(jobs), mp.cpu_count())
    print(f"Running {len(jobs)} evaluations across {n_workers} workers...\n")

    # Run in parallel
    results = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_worker, job): job for job in jobs}
        for future in as_completed(futures):
            difficulty, method_name, fn_name, thresholds, fprs, tprs, best = future.result()
            results[(difficulty, method_name)] = (thresholds, fprs, tprs, best)

    # Print summary table
    print(f"\n{'=' * 70}")
    print(f"  BEST RESULTS (Youden's J)")
    print(f"{'=' * 70}")
    print(f"{'Method':<25} {'Difficulty':<10} {'T':>4}  {'TPR':>6}  {'FPR':>6}  {'J':>6}")
    print(f"{'-' * 70}")
    for difficulty in ALL_SETS:
        for method_name, fn_name, thresholds_cfg, marker, color in METHODS:
            key = (difficulty, method_name)
            if key not in results:
                continue
            thresholds, fprs, tprs, best = results[key]
            J = tprs[best] - fprs[best]
            print(f"{method_name:<25} {difficulty:<10} {thresholds[best]:>4d}  {tprs[best]:>6.3f}  {fprs[best]:>6.3f}  {J:>6.3f}")
        print()

    # Plot
    fig, axes = plt.subplots(1, len(ALL_SETS), figsize=(8 * len(ALL_SETS), 7))
    if len(ALL_SETS) == 1:
        axes = [axes]

    for ax, difficulty in zip(axes, ALL_SETS):
        n_imgs = len(paths_by_set[difficulty])
        for method_name, fn_name, thresholds_cfg, marker, color in METHODS:
            key = (difficulty, method_name)
            if key not in results:
                continue
            thresholds, fprs, tprs, best = results[key]

            ax.plot(fprs, tprs, marker, ms=4, color=color, label=method_name)
            ax.plot(fprs[best], tprs[best], color=color, marker="*", ms=15,
                    label=f"best (T={thresholds[best]}, J={tprs[best]-fprs[best]:.3f})")

        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC — {difficulty} ({n_imgs} images)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("evals/roc.png", dpi=110)
    plt.show()


if __name__ == "__main__":
    main()
