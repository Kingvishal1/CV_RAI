"""
Task 1c: ROC curves for segmentation methods on the test set (Easy, Medium, Hard).

Three methods are compared:
  1. Colour (B - R) + ellipse fit   — varies the B-R threshold
  2. Hybrid (B-R ellipse + Canny)   — varies the B-R threshold
  3. Canny + Colour (no ellipse)    — varies the B-R threshold

Run:  python evals.py      -> prints tables and saves evals/roc.png
"""
import glob
import json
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
BR_THRESHOLDS = list(range(0, 50, 1))  # finer sweep


# --------------- Config-driven segmentation for sweeps ---------------

def _make_seg_fn(segmenter_key, fixed_params):
    """Create a segmentation function that sweeps color_thresh."""
    def seg_fn(img_u8, thresh):
        img_float = img_u8.astype(np.float32) / 255.0
        params = dict(fixed_params)
        params['color_thresh'] = thresh
        segm = SEGMENTERS[segmenter_key](**params)
        mask = segm.segment(img_float)
        return (mask > 0).astype(np.uint8)
    return seg_fn


def _make_otsu_fn(fixed_params):
    """Create an Otsu segmentation function that sweeps min_thresh."""
    def seg_fn(img_u8, thresh):
        img_float = img_u8.astype(np.float32) / 255.0
        params = dict(fixed_params)
        params['min_thresh'] = thresh
        segm = SEGMENTERS['otsu_br'](**params)
        mask = segm.segment(img_float)
        return (mask > 0).astype(np.uint8)
    return seg_fn


def _make_grabcut_fn(fixed_params):
    """Create a GrabCut segmentation function that sweeps color_thresh."""
    def seg_fn(img_u8, thresh):
        img_float = img_u8.astype(np.float32) / 255.0
        params = dict(fixed_params)
        params['color_thresh'] = thresh
        segm = SEGMENTERS['grabcut'](**params)
        mask = segm.segment(img_float)
        return (mask > 0).astype(np.uint8)
    return seg_fn


# Otsu B-R variants
segment_otsu_mc31 = _make_otsu_fn(dict(blur_ksize=5, blur_sigma=2.0, morph_close_ksize=31))
segment_otsu_mc15 = _make_otsu_fn(dict(blur_ksize=5, blur_sigma=2.0, morph_close_ksize=15))
segment_otsu_mc9 = _make_otsu_fn(dict(blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9))
segment_otsu_mc31_ransac = _make_otsu_fn(dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=31, use_ransac=True, ransac_iter=1500, ransac_thresh=3.0))
segment_otsu_mc9_ransac = _make_otsu_fn(dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9, use_ransac=True, ransac_iter=1500, ransac_thresh=3.0))

# GrabCut variants
segment_grabcut_mc31 = _make_grabcut_fn(dict(blur_ksize=5, blur_sigma=2.0, morph_close_ksize=31, grabcut_iter=5))
segment_grabcut_ransac = _make_grabcut_fn(dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=31, grabcut_iter=5,
    use_ransac=True, ransac_iter=1500, ransac_thresh=3.0))


# Adaptive HSV — no threshold sweep, runs same at every T
def _make_adaptive_fn(fixed_params):
    """Adaptive segmenter ignores the sweep threshold — it picks its own per image."""
    def seg_fn(img_u8, thresh):
        img_float = img_u8.astype(np.float32) / 255.0
        segm = SEGMENTERS['adaptive_hsv'](**fixed_params)
        mask = segm.segment(img_float)
        return (mask > 0).astype(np.uint8)
    return seg_fn

ADAPTIVE_THRESHOLDS = [0]  # single dummy threshold since it's self-tuning

segment_adaptive_v2040 = _make_adaptive_fn(dict(
    h_low=80, h_high=130, v_low=20, v_high=240, morph_close_ksize=31))
segment_adaptive_v2040_mc15 = _make_adaptive_fn(dict(
    h_low=80, h_high=130, v_low=20, v_high=240, morph_close_ksize=15))
segment_adaptive_v3022 = _make_adaptive_fn(dict(
    h_low=80, h_high=130, v_low=30, v_high=220, morph_close_ksize=31))
segment_adaptive_fine = _make_adaptive_fn(dict(
    h_low=80, h_high=130, v_low=20, v_high=240, morph_close_ksize=31,
    s_candidates=list(range(5, 50, 3))))  # finer search: [5, 8, 11, ..., 47]
segment_adaptive_fine_mc15 = _make_adaptive_fn(dict(
    h_low=80, h_high=130, v_low=20, v_high=240, morph_close_ksize=15,
    s_candidates=list(range(5, 50, 3))))


# Canny (standalone, no ellipse prior) — sweeps color_thresh for the B-R mask
segment_canny = _make_seg_fn('canny_color', dict(
    blur_ksize=5, blur_sigma=2.0, canny_low=50, canny_high=100,
    dilate_iter=10, morph_ksize=5, edge_close_ksize=15))


# Canny + Adaptive HSV — combined method, self-tuning
def _make_canny_adaptive_fn(fixed_params):
    """Canny+Adaptive segmenter ignores sweep threshold — it picks its own per image."""
    def seg_fn(img_u8, thresh):
        img_float = img_u8.astype(np.float32) / 255.0
        segm = SEGMENTERS['canny_adaptive_hsv'](**fixed_params)
        mask = segm.segment(img_float)
        return (mask > 0).astype(np.uint8)
    return seg_fn

segment_canny_adaptive = _make_canny_adaptive_fn(dict(
    h_low=80, h_high=130, v_low=20, v_high=240, morph_close_ksize=31,
    s_candidates=list(range(5, 50, 3)),
    canny_low=50, canny_high=100, dilate_iter=5, edge_close_ksize=15,
    canny_weight=0.5))
# GMM — unsupervised, no threshold sweep
def _make_gmm_fn(fixed_params):
    """GMM segmenter ignores sweep threshold — it's fully unsupervised."""
    def seg_fn(img_u8, thresh):
        img_float = img_u8.astype(np.float32) / 255.0
        segm = SEGMENTERS['gmm'](**fixed_params)
        mask = segm.segment(img_float)
        return (mask > 0).astype(np.uint8)
    return seg_fn

segment_gmm = _make_gmm_fn(dict(
    n_components=2, morph_close_ksize=31))
segment_gmm_ransac = _make_gmm_fn(dict(
    n_components=2, morph_close_ksize=31,
    use_ransac=True, ransac_iter=1500, ransac_thresh=3.0))
segment_gmm_3comp = _make_gmm_fn(dict(
    n_components=3, morph_close_ksize=31))


segment_canny_adaptive_cw03 = _make_canny_adaptive_fn(dict(
    h_low=80, h_high=130, v_low=20, v_high=240, morph_close_ksize=31,
    s_candidates=list(range(5, 50, 3)),
    canny_low=50, canny_high=100, dilate_iter=5, edge_close_ksize=15,
    canny_weight=0.3))
segment_canny_adaptive_cw07 = _make_canny_adaptive_fn(dict(
    h_low=80, h_high=130, v_low=20, v_high=240, morph_close_ksize=31,
    s_candidates=list(range(5, 50, 3)),
    canny_low=50, canny_high=100, dilate_iter=5, edge_close_ksize=15,
    canny_weight=0.7))


# B-R variants: sweep morph_close_ksize and blur_sigma
segment_br_mc31 = _make_seg_fn('br_ellipse', dict(blur_ksize=5, blur_sigma=2.0, morph_close_ksize=31))
segment_br_mc21 = _make_seg_fn('br_ellipse', dict(blur_ksize=5, blur_sigma=2.0, morph_close_ksize=21))
segment_br_mc15 = _make_seg_fn('br_ellipse', dict(blur_ksize=5, blur_sigma=2.0, morph_close_ksize=15))
segment_br_mc9  = _make_seg_fn('br_ellipse', dict(blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9))
segment_br_mc15_b3 = _make_seg_fn('br_ellipse', dict(blur_ksize=5, blur_sigma=3.0, morph_close_ksize=15))
segment_br_mc15_b1 = _make_seg_fn('br_ellipse', dict(blur_ksize=5, blur_sigma=1.0, morph_close_ksize=15))

# RANSAC variants: same configs but with RANSAC ellipse fitting enabled
segment_br_mc31_ransac = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=31, use_ransac=True, ransac_iter=300, ransac_thresh=5.0))
segment_br_mc31_ransac_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=31, use_ransac=True, ransac_iter=300, ransac_thresh=3.0))
segment_br_mc15_ransac = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=15, use_ransac=True, ransac_iter=300, ransac_thresh=5.0))
segment_hsv_ransac = None  # defined below (needs custom function)
segment_hybrid_mc31_ransac = _make_seg_fn('hybrid', dict(
    blur_ksize=5, blur_sigma=1.0, canny_low=50, canny_high=100,
    dilate_iter=10, morph_ksize=5, edge_close_ksize=15, morph_close_ksize=31,
    use_ransac=True, ransac_iter=300, ransac_thresh=5.0))

# Higher RANSAC iterations (500) with t=3
segment_br_mc31_r500_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=31, use_ransac=True, ransac_iter=500, ransac_thresh=3.0))
segment_br_mc31_r500_t2 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=31, use_ransac=True, ransac_iter=500, ransac_thresh=2.0))

# Smaller morph kernel + RANSAC (less morphological smoothing = truer contour edges)
segment_br_mc15_r500_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=15, use_ransac=True, ransac_iter=500, ransac_thresh=3.0))
segment_br_mc9_r500_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9, use_ransac=True, ransac_iter=500, ransac_thresh=3.0))
segment_br_mc5_r500_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=5, use_ransac=True, ransac_iter=500, ransac_thresh=3.0))

# mc=9 with tighter RANSAC
segment_br_mc9_r500_t2 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9, use_ransac=True, ransac_iter=500, ransac_thresh=2.0))
segment_br_mc9_r800_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9, use_ransac=True, ransac_iter=800, ransac_thresh=3.0))
segment_br_mc9_r1000_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9, use_ransac=True, ransac_iter=1000, ransac_thresh=3.0))
segment_br_mc9_r1000_t2 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9, use_ransac=True, ransac_iter=1000, ransac_thresh=2.0))

# High iteration variants (1500-2000) for best configs
segment_br_mc9_r1500_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9, use_ransac=True, ransac_iter=1500, ransac_thresh=3.0))
segment_br_mc9_r2000_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=9, use_ransac=True, ransac_iter=2000, ransac_thresh=3.0))
segment_br_mc15_r1500_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=15, use_ransac=True, ransac_iter=1500, ransac_thresh=3.0))
segment_br_mc15_r2000_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=15, use_ransac=True, ransac_iter=2000, ransac_thresh=3.0))

# Refine around mc=9: try mc=7 and mc=11
segment_br_mc7_r500_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=7, use_ransac=True, ransac_iter=500, ransac_thresh=3.0))
segment_br_mc7_r500_t2 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=7, use_ransac=True, ransac_iter=500, ransac_thresh=2.0))
segment_br_mc11_r500_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=11, use_ransac=True, ransac_iter=500, ransac_thresh=3.0))
segment_br_mc11_r500_t2 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=11, use_ransac=True, ransac_iter=500, ransac_thresh=2.0))

# Best Medium configs with higher iterations
segment_br_mc15_r800_t3 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=15, use_ransac=True, ransac_iter=800, ransac_thresh=3.0))
segment_br_mc15_r500_t2 = _make_seg_fn('br_ellipse', dict(
    blur_ksize=5, blur_sigma=2.0, morph_close_ksize=15, use_ransac=True, ransac_iter=500, ransac_thresh=2.0))

# Hybrid variants
segment_hybrid_mc31 = _make_seg_fn('hybrid', dict(
    blur_ksize=5, blur_sigma=1.0, canny_low=50, canny_high=100,
    dilate_iter=10, morph_ksize=5, edge_close_ksize=15, morph_close_ksize=31))
segment_hybrid_mc15 = _make_seg_fn('hybrid', dict(
    blur_ksize=5, blur_sigma=1.0, canny_low=50, canny_high=100,
    dilate_iter=10, morph_ksize=5, edge_close_ksize=15, morph_close_ksize=15))

# HSV variants
_HSV_H_CENTRE = 100

def segment_hsv_ransac_fn(img_u8, thresh):
    """HSV + RANSAC: sweeps combined H+S strictness."""
    img_float = img_u8.astype(np.float32) / 255.0
    h_half = int(90 - thresh * 90 / 60)
    h_low = max(_HSV_H_CENTRE - h_half, 0)
    h_high = min(_HSV_H_CENTRE + h_half, 180)
    segm = SEGMENTERS['hsv_ellipse'](
        blur_ksize=5, blur_sigma=2.0,
        h_low=h_low, h_high=h_high,
        s_low=thresh, s_high=255, v_low=0, v_high=255,
        use_ransac=True, ransac_iter=300, ransac_thresh=5.0,
    )
    mask = segm.segment(img_float)
    return (mask > 0).astype(np.uint8)

segment_hsv_ransac = segment_hsv_ransac_fn  # assign to module-level name

def _make_hsv_ransac_fn(morph_close_ksize=31, ransac_iter=500, ransac_thresh=3.0):
    def seg_fn(img_u8, thresh):
        img_float = img_u8.astype(np.float32) / 255.0
        h_half = int(90 - thresh * 90 / 60)
        h_low = max(_HSV_H_CENTRE - h_half, 0)
        h_high = min(_HSV_H_CENTRE + h_half, 180)
        segm = SEGMENTERS['hsv_ellipse'](
            blur_ksize=5, blur_sigma=2.0,
            h_low=h_low, h_high=h_high,
            s_low=thresh, s_high=255, v_low=0, v_high=255,
            morph_close_ksize=morph_close_ksize,
            use_ransac=True, ransac_iter=ransac_iter, ransac_thresh=ransac_thresh,
        )
        mask = segm.segment(img_float)
        return (mask > 0).astype(np.uint8)
    return seg_fn

segment_hsv_r500_t3 = _make_hsv_ransac_fn(morph_close_ksize=31, ransac_iter=500, ransac_thresh=3.0)
segment_hsv_mc15_r500_t3 = _make_hsv_ransac_fn(morph_close_ksize=15, ransac_iter=500, ransac_thresh=3.0)
segment_hsv_mc9_r500_t3 = _make_hsv_ransac_fn(morph_close_ksize=9, ransac_iter=500, ransac_thresh=3.0)
segment_hsv_mc9_r800_t3 = _make_hsv_ransac_fn(morph_close_ksize=9, ransac_iter=800, ransac_thresh=3.0)
segment_hsv_mc7_r500_t3 = _make_hsv_ransac_fn(morph_close_ksize=7, ransac_iter=500, ransac_thresh=3.0)
segment_hsv_mc15_r800_t3 = _make_hsv_ransac_fn(morph_close_ksize=15, ransac_iter=800, ransac_thresh=3.0)
segment_hsv_mc9_r1500_t3 = _make_hsv_ransac_fn(morph_close_ksize=9, ransac_iter=1500, ransac_thresh=3.0)
segment_hsv_mc15_r1500_t3 = _make_hsv_ransac_fn(morph_close_ksize=15, ransac_iter=1500, ransac_thresh=3.0)

# --- Decoupled HSV: fixed wide H range, sweep S only, optional V limits ---
def _make_hsv_decoupled_fn(h_low=80, h_high=130, v_low=0, v_high=255,
                            morph_close_ksize=31,
                            use_ransac=False, ransac_iter=1500, ransac_thresh=3.0):
    """HSV with fixed H range — only sweeps s_low (saturation)."""
    def seg_fn(img_u8, thresh):
        img_float = img_u8.astype(np.float32) / 255.0
        segm = SEGMENTERS['hsv_ellipse'](
            blur_ksize=5, blur_sigma=2.0,
            h_low=h_low, h_high=h_high,
            s_low=thresh, s_high=255,
            v_low=v_low, v_high=v_high,
            morph_close_ksize=morph_close_ksize,
            use_ransac=use_ransac, ransac_iter=ransac_iter, ransac_thresh=ransac_thresh,
        )
        mask = segm.segment(img_float)
        return (mask > 0).astype(np.uint8)
    return seg_fn

# Wide H range (80-130), no V filter
segment_hsv_dc_wide = _make_hsv_decoupled_fn(h_low=80, h_high=130)
segment_hsv_dc_wide_r1500 = _make_hsv_decoupled_fn(h_low=80, h_high=130, use_ransac=True)
segment_hsv_dc_wide_mc15_r1500 = _make_hsv_decoupled_fn(h_low=80, h_high=130, morph_close_ksize=15, use_ransac=True)
segment_hsv_dc_wide_mc9_r1500 = _make_hsv_decoupled_fn(h_low=80, h_high=130, morph_close_ksize=9, use_ransac=True)

# Medium H range (85-120)
segment_hsv_dc_med = _make_hsv_decoupled_fn(h_low=85, h_high=120)
segment_hsv_dc_med_r1500 = _make_hsv_decoupled_fn(h_low=85, h_high=120, use_ransac=True)

# Wide H + gentle V filter (cut very dark and very bright)
segment_hsv_dc_wide_v2040 = _make_hsv_decoupled_fn(h_low=80, h_high=130, v_low=20, v_high=240)
segment_hsv_dc_wide_v2040_r1500 = _make_hsv_decoupled_fn(h_low=80, h_high=130, v_low=20, v_high=240, use_ransac=True)
segment_hsv_dc_wide_v3022 = _make_hsv_decoupled_fn(h_low=80, h_high=130, v_low=30, v_high=220)
segment_hsv_dc_wide_v3022_r1500 = _make_hsv_decoupled_fn(h_low=80, h_high=130, v_low=30, v_high=220, use_ransac=True)

# Wide H + V filter + smaller morph
segment_hsv_dc_wide_v2040_mc15_r1500 = _make_hsv_decoupled_fn(
    h_low=80, h_high=130, v_low=20, v_high=240, morph_close_ksize=15, use_ransac=True)
segment_hsv_dc_wide_v2040_mc9_r1500 = _make_hsv_decoupled_fn(
    h_low=80, h_high=130, v_low=20, v_high=240, morph_close_ksize=9, use_ransac=True)

def segment_hsv(img_u8, thresh):
    """HSV: sweeps combined H+S strictness."""
    img_float = img_u8.astype(np.float32) / 255.0
    h_half = int(90 - thresh * 90 / 60)
    h_low = max(_HSV_H_CENTRE - h_half, 0)
    h_high = min(_HSV_H_CENTRE + h_half, 180)
    segm = SEGMENTERS['hsv_ellipse'](
        blur_ksize=5, blur_sigma=2.0,
        h_low=h_low, h_high=h_high,
        s_low=thresh, s_high=255, v_low=0, v_high=255,
    )
    mask = segm.segment(img_float)
    return (mask > 0).astype(np.uint8)

def segment_hsv_mc15(img_u8, thresh):
    """HSV with smaller morph close."""
    img_float = img_u8.astype(np.float32) / 255.0
    h_half = int(90 - thresh * 90 / 60)
    h_low = max(_HSV_H_CENTRE - h_half, 0)
    h_high = min(_HSV_H_CENTRE + h_half, 180)
    segm = SEGMENTERS['hsv_ellipse'](
        blur_ksize=5, blur_sigma=2.0,
        h_low=h_low, h_high=h_high,
        s_low=thresh, s_high=255, v_low=0, v_high=255,
        morph_close_ksize=15,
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
    """Run a segmentation function across thresholds, return metrics arrays."""
    tprs, fprs, ious, dices = [], [], [], []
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
        iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0.0
        dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0
        tprs.append(tpr)
        fprs.append(fpr)
        ious.append(iou)
        dices.append(dice)

    tprs, fprs = np.array(tprs), np.array(fprs)
    ious, dices = np.array(ious), np.array(dices)
    J = tprs - fprs
    best_j = int(np.argmax(J))
    best_iou = int(np.argmax(ious))
    return fprs, tprs, ious, dices, best_j, best_iou


# Map method names to functions (for pickling across processes)
FINE_THRESHOLDS = list(range(0, 50, 1))

SEG_FN_MAP = {
    # Coupled HSV baseline (for comparison)
    "segment_hsv":                     segment_hsv,
    "segment_hsv_r500_t3":             segment_hsv_r500_t3,
    # Decoupled HSV: wide H (80-130), sweep S only
    "segment_hsv_dc_wide":             segment_hsv_dc_wide,
    "segment_hsv_dc_wide_r1500":       segment_hsv_dc_wide_r1500,
    "segment_hsv_dc_wide_mc15_r1500":  segment_hsv_dc_wide_mc15_r1500,
    "segment_hsv_dc_wide_mc9_r1500":   segment_hsv_dc_wide_mc9_r1500,
    # Decoupled HSV: medium H (85-120)
    "segment_hsv_dc_med":              segment_hsv_dc_med,
    "segment_hsv_dc_med_r1500":        segment_hsv_dc_med_r1500,
    # Wide H + gentle V filter
    "segment_hsv_dc_wide_v2040":       segment_hsv_dc_wide_v2040,
    "segment_hsv_dc_wide_v2040_r1500": segment_hsv_dc_wide_v2040_r1500,
    "segment_hsv_dc_wide_v3022":       segment_hsv_dc_wide_v3022,
    "segment_hsv_dc_wide_v3022_r1500": segment_hsv_dc_wide_v3022_r1500,
    # Wide H + V + smaller morph
    "segment_hsv_dc_wide_v2040_mc15_r1500": segment_hsv_dc_wide_v2040_mc15_r1500,
    "segment_hsv_dc_wide_v2040_mc9_r1500":  segment_hsv_dc_wide_v2040_mc9_r1500,
    # Adaptive (self-tuning)
    "segment_adaptive_v2040":          segment_adaptive_v2040,
    "segment_adaptive_v2040_mc15":     segment_adaptive_v2040_mc15,
    "segment_adaptive_v3022":          segment_adaptive_v3022,
    "segment_adaptive_fine":           segment_adaptive_fine,
    "segment_adaptive_fine_mc15":      segment_adaptive_fine_mc15,
    # Canny (standalone)
    "segment_canny":                   segment_canny,
    # Canny + Adaptive HSV (combined)
    "segment_canny_adaptive":          segment_canny_adaptive,
    "segment_canny_adaptive_cw03":     segment_canny_adaptive_cw03,
    "segment_canny_adaptive_cw07":     segment_canny_adaptive_cw07,
    # GMM (unsupervised)
    "segment_gmm":                     segment_gmm,
    "segment_gmm_ransac":              segment_gmm_ransac,
    "segment_gmm_3comp":               segment_gmm_3comp,
}

METHODS = [
    # Best fixed-threshold configs (for comparison)
    ("DC V30-220 R1500 (T=40)",  "segment_hsv_dc_wide_v3022_r1500", FINE_THRESHOLDS, "o-",  "tab:gray"),
    ("DC V20-240 R1500 (T=34)",  "segment_hsv_dc_wide_v2040_r1500", FINE_THRESHOLDS, "o-",  "silver"),
    ("DC V20-240 mc15 R1500",    "segment_hsv_dc_wide_v2040_mc15_r1500", FINE_THRESHOLDS, "o-", "dimgray"),
    # Canny standalone (edge-based, sweeps B-R thresh)
    ("Canny colour",             "segment_canny",                  BR_THRESHOLDS,       "v-",  "tab:purple"),
    # Adaptive (self-tuning per image)
    ("Adaptive V20-240",         "segment_adaptive_v2040",          ADAPTIVE_THRESHOLDS, "D-",  "tab:blue"),
    ("Adaptive V20-240 mc15",    "segment_adaptive_v2040_mc15",     ADAPTIVE_THRESHOLDS, "D-",  "dodgerblue"),
    ("Adaptive V30-220",         "segment_adaptive_v3022",          ADAPTIVE_THRESHOLDS, "D-",  "tab:green"),
    ("Adaptive fine",            "segment_adaptive_fine",           ADAPTIVE_THRESHOLDS, "D-",  "tab:orange"),
    ("Adaptive fine mc15",       "segment_adaptive_fine_mc15",      ADAPTIVE_THRESHOLDS, "D-",  "tab:red"),
    # Canny + Adaptive HSV (combined — the "improved" method)
    ("Canny+Adaptive cw=0.3",    "segment_canny_adaptive_cw03",    ADAPTIVE_THRESHOLDS, "s-",  "darkviolet"),
    ("Canny+Adaptive cw=0.5",    "segment_canny_adaptive",         ADAPTIVE_THRESHOLDS, "s-",  "magenta"),
    ("Canny+Adaptive cw=0.7",    "segment_canny_adaptive_cw07",    ADAPTIVE_THRESHOLDS, "s-",  "deeppink"),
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
    fprs, tprs, ious, dices, best_j, best_iou = evaluate(data, seg_fn, thresholds, label)
    return difficulty, method_name, fn_name, thresholds, fprs, tprs, ious, dices, best_j, best_iou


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
            difficulty, method_name, fn_name, thresholds, fprs, tprs, ious, dices, best_j, best_iou = future.result()
            results[(difficulty, method_name)] = (thresholds, fprs, tprs, ious, dices, best_j, best_iou)

    # Print summary table
    print(f"\n{'=' * 95}")
    print(f"  BEST RESULTS (by Youden's J)")
    print(f"{'=' * 95}")
    print(f"{'Method':<25} {'Difficulty':<10} {'T':>4}  {'TPR':>6}  {'FPR':>6}  {'J':>6}  {'IoU':>6}  {'Dice':>6}")
    print(f"{'-' * 95}")
    for difficulty in ALL_SETS:
        for method_name, fn_name, thresholds_cfg, marker, color in METHODS:
            key = (difficulty, method_name)
            if key not in results:
                continue
            thresholds, fprs, tprs, ious, dices, best_j, best_iou = results[key]
            J = tprs[best_j] - fprs[best_j]
            print(f"{method_name:<25} {difficulty:<10} {thresholds[best_j]:>4d}  {tprs[best_j]:>6.3f}  {fprs[best_j]:>6.3f}  {J:>6.3f}  {ious[best_j]:>6.3f}  {dices[best_j]:>6.3f}")
        print()

    # Print best by IoU
    print(f"{'=' * 95}")
    print(f"  BEST RESULTS (by IoU)")
    print(f"{'=' * 95}")
    print(f"{'Method':<25} {'Difficulty':<10} {'T':>4}  {'TPR':>6}  {'FPR':>6}  {'J':>6}  {'IoU':>6}  {'Dice':>6}")
    print(f"{'-' * 95}")
    for difficulty in ALL_SETS:
        for method_name, fn_name, thresholds_cfg, marker, color in METHODS:
            key = (difficulty, method_name)
            if key not in results:
                continue
            thresholds, fprs, tprs, ious, dices, best_j, best_iou = results[key]
            J = tprs[best_iou] - fprs[best_iou]
            print(f"{method_name:<25} {difficulty:<10} {thresholds[best_iou]:>4d}  {tprs[best_iou]:>6.3f}  {fprs[best_iou]:>6.3f}  {J:>6.3f}  {ious[best_iou]:>6.3f}  {dices[best_iou]:>6.3f}")
        print()

    # Aggregate: best single threshold across all difficulties
    print(f"{'=' * 95}")
    print(f"  BEST SINGLE THRESHOLD (avg IoU across all difficulties)")
    print(f"{'=' * 95}")
    print(f"{'Method':<25} {'T':>4}  {'Avg IoU':>8}  {'Avg Dice':>9}  {'Avg J':>6}  {'Easy IoU':>9}  {'Med IoU':>9}  {'Hard IoU':>9}")
    print(f"{'-' * 95}")
    for method_name, fn_name, thresholds_cfg, marker, color in METHODS:
        # Check this method has results for all sets
        keys = [(d, method_name) for d in ALL_SETS]
        if not all(k in results for k in keys):
            continue
        # Get IoU arrays for each difficulty
        iou_arrays = []
        for d in ALL_SETS:
            _, _, _, ious, _, _, _ = results[(d, method_name)]
            iou_arrays.append(ious)
        # Average IoU at each threshold
        avg_ious = np.mean(iou_arrays, axis=0)
        best_t = int(np.argmax(avg_ious))
        avg_iou = avg_ious[best_t]
        # Get per-set metrics at this threshold
        per_set_iou = [iou_arrays[i][best_t] for i in range(len(ALL_SETS))]
        per_set_dice = []
        per_set_j = []
        for d in ALL_SETS:
            thresholds, fprs, tprs, ious, dices, _, _ = results[(d, method_name)]
            per_set_dice.append(dices[best_t])
            per_set_j.append(tprs[best_t] - fprs[best_t])
        avg_dice = np.mean(per_set_dice)
        avg_j = np.mean(per_set_j)
        set_strs = [f"{v:>9.3f}" for v in per_set_iou]
        print(f"{method_name:<25} {thresholds_cfg[best_t]:>4d}  {avg_iou:>8.3f}  {avg_dice:>9.3f}  {avg_j:>6.3f}  {'  '.join(set_strs)}")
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
            thresholds, fprs, tprs, ious, dices, best_j, best_iou = results[key]

            ax.plot(fprs, tprs, marker, ms=4, color=color, label=method_name)
            ax.plot(fprs[best_j], tprs[best_j], color=color, marker="*", ms=15,
                    label=f"best (T={thresholds[best_j]}, J={tprs[best_j]-fprs[best_j]:.3f})")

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

    # ---- Save all results to JSON (before plt.show which blocks) ----
    export = {
        "methods": [],
        "best_by_j": [],
        "best_by_iou": [],
        "best_single_threshold": [],
    }

    # Full per-threshold data for each method × difficulty
    for method_name, fn_name, thresholds_cfg, marker, color in METHODS:
        for difficulty in ALL_SETS:
            key = (difficulty, method_name)
            if key not in results:
                continue
            thresholds, fprs, tprs, ious, dices, best_j, best_iou = results[key]
            export["methods"].append({
                "method": method_name,
                "difficulty": difficulty,
                "thresholds": [int(t) for t in thresholds],
                "fprs": fprs.tolist(),
                "tprs": tprs.tolist(),
                "ious": ious.tolist(),
                "dices": dices.tolist(),
                "best_j_idx": best_j,
                "best_iou_idx": best_iou,
            })

    # Best by J summary
    for difficulty in ALL_SETS:
        for method_name, fn_name, thresholds_cfg, marker, color in METHODS:
            key = (difficulty, method_name)
            if key not in results:
                continue
            thresholds, fprs, tprs, ious, dices, best_j, best_iou = results[key]
            export["best_by_j"].append({
                "method": method_name, "difficulty": difficulty,
                "threshold": int(thresholds[best_j]),
                "tpr": float(tprs[best_j]), "fpr": float(fprs[best_j]),
                "j": float(tprs[best_j] - fprs[best_j]),
                "iou": float(ious[best_j]), "dice": float(dices[best_j]),
            })

    # Best by IoU summary
    for difficulty in ALL_SETS:
        for method_name, fn_name, thresholds_cfg, marker, color in METHODS:
            key = (difficulty, method_name)
            if key not in results:
                continue
            thresholds, fprs, tprs, ious, dices, best_j, best_iou = results[key]
            export["best_by_iou"].append({
                "method": method_name, "difficulty": difficulty,
                "threshold": int(thresholds[best_iou]),
                "tpr": float(tprs[best_iou]), "fpr": float(fprs[best_iou]),
                "j": float(tprs[best_iou] - fprs[best_iou]),
                "iou": float(ious[best_iou]), "dice": float(dices[best_iou]),
            })

    # Best single threshold (aggregate)
    for method_name, fn_name, thresholds_cfg, marker, color in METHODS:
        keys = [(d, method_name) for d in ALL_SETS]
        if not all(k in results for k in keys):
            continue
        iou_arrays = []
        for d in ALL_SETS:
            _, _, _, ious, _, _, _ = results[(d, method_name)]
            iou_arrays.append(ious)
        avg_ious = np.mean(iou_arrays, axis=0)
        best_t = int(np.argmax(avg_ious))
        per_set = {}
        for i, d in enumerate(ALL_SETS):
            thresholds, fprs, tprs, ious, dices, _, _ = results[(d, method_name)]
            per_set[d] = {
                "iou": float(ious[best_t]), "dice": float(dices[best_t]),
                "tpr": float(tprs[best_t]), "fpr": float(fprs[best_t]),
                "j": float(tprs[best_t] - fprs[best_t]),
            }
        export["best_single_threshold"].append({
            "method": method_name,
            "threshold": int(thresholds_cfg[best_t]),
            "avg_iou": float(avg_ious[best_t]),
            "avg_dice": float(np.mean([per_set[d]["dice"] for d in ALL_SETS])),
            "avg_j": float(np.mean([per_set[d]["j"] for d in ALL_SETS])),
            "per_set": per_set,
        })

    json_path = "evals/results.json"
    with open(json_path, "w") as f:
        json.dump(export, f, indent=2)
    print(f"Results saved to {json_path}")

    plt.show()


if __name__ == "__main__":
    main()
