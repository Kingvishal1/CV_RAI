"""
Generate figures and evaluation results for the Task 1 (Segmentation) report.

Produces:
  figures/task1_roc_comparison.png   — Comparative ROC curves (4 methods × 3 difficulties)
  figures/task1_iou_bar.png          — IoU bar chart by method and difficulty
  figures/task1_pipeline.png         — Adaptive HSV pipeline visualisation on one image
  figures/task1_best_worst.png       — Best/worst segmentation examples
  evals/results.json                 — Full numerical results for all methods

Run:  python generate_task1_figures.py
      python generate_task1_figures.py --worst 5   (show worst 5 images per method)
"""
import argparse
import glob
import json
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from segmentation.segmentation import SEGMENTERS, ransac_fit_ellipse

DATASET = "Dataset_25"
ALL_SETS = ["Easy", "Medium", "Hard"]
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def load_set(difficulty):
    paths = sorted(glob.glob(os.path.join(DATASET, difficulty, "images", "*.png")))
    data = []
    for p in paths:
        img = cv2.imread(p)
        gt = cv2.imread(p.replace("images", "masks"), cv2.IMREAD_GRAYSCALE) > 0
        data.append((img, gt))
    return data, paths


def evaluate_aggregate(data, seg_fn):
    """Single-threshold evaluation returning aggregate metrics."""
    TP = FP = FN = TN = 0
    for img, gt in data:
        pred = seg_fn(img) > 0
        TP += np.sum(pred & gt)
        FP += np.sum(pred & ~gt)
        FN += np.sum(~pred & gt)
        TN += np.sum(~pred & ~gt)
    tpr = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    fpr = FP / (FP + TN) if (FP + TN) > 0 else 0.0
    iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0.0
    dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0
    return dict(tpr=tpr, fpr=fpr, iou=iou, dice=dice, j=tpr - fpr)


def evaluate_sweep(data, seg_fn_factory, thresholds):
    """Sweep a threshold, returning arrays of (fpr, tpr, iou, dice)."""
    fprs, tprs, ious, dices = [], [], [], []
    for t in thresholds:
        seg_fn = seg_fn_factory(t)
        m = evaluate_aggregate(data, seg_fn)
        fprs.append(m['fpr']); tprs.append(m['tpr'])
        ious.append(m['iou']); dices.append(m['dice'])
    return np.array(fprs), np.array(tprs), np.array(ious), np.array(dices)


# ---------------------------------------------------------------------------
# Method definitions
# ---------------------------------------------------------------------------

# 1. B-R Ellipse (sweeps color_thresh)
def br_factory(thresh):
    def seg(img):
        f = img.astype(np.float32) / 255.0
        s = SEGMENTERS['br_ellipse'](blur_ksize=5, blur_sigma=2.0,
                                      morph_close_ksize=15, color_thresh=thresh)
        return s.segment(f)
    return seg

# 2. HSV Ellipse (sweeps s_low with fixed wide H)
def hsv_factory(thresh):
    def seg(img):
        f = img.astype(np.float32) / 255.0
        s = SEGMENTERS['hsv_ellipse'](blur_ksize=5, blur_sigma=2.0,
                                       h_low=80, h_high=130,
                                       s_low=thresh, s_high=255,
                                       v_low=20, v_high=240,
                                       morph_close_ksize=31)
        return s.segment(f)
    return seg

# 3. Canny + Colour (sweeps color_thresh)
def canny_factory(thresh):
    def seg(img):
        f = img.astype(np.float32) / 255.0
        s = SEGMENTERS['canny_color'](blur_ksize=5, blur_sigma=2.0,
                                       color_thresh=thresh,
                                       canny_low=50, canny_high=100,
                                       dilate_iter=10, morph_ksize=5,
                                       edge_close_ksize=15)
        return s.segment(f)
    return seg

# 4. HSV + RANSAC (sweeps s_low, same as HSV Ellipse but with RANSAC fit)
def hsv_ransac_factory(thresh):
    def seg(img):
        f = img.astype(np.float32) / 255.0
        s = SEGMENTERS['hsv_ellipse'](blur_ksize=5, blur_sigma=2.0,
                                       h_low=80, h_high=130,
                                       s_low=thresh, s_high=255,
                                       v_low=20, v_high=240,
                                       morph_close_ksize=31,
                                       use_ransac=True,
                                       ransac_iter=1500, ransac_thresh=2.0)
        return s.segment(f)
    return seg

# 5. Adaptive HSV + RANSAC (self-tuning, no sweep — single operating point)
def adaptive_seg(img):
    f = img.astype(np.float32) / 255.0
    s = SEGMENTERS['adaptive_hsv'](h_low=80, h_high=130,
                                    v_low=20, v_high=240,
                                    morph_close_ksize=31,
                                    s_candidates=list(range(5, 50, 3)),
                                    ransac_iter=1500, ransac_thresh=2.0)
    return s.segment(f)


BR_THRESHOLDS = list(range(5, 45, 2))
HSV_THRESHOLDS = list(range(0, 50, 2))

SWEEP_METHODS = [
    ("B-R Ellipse",    br_factory,         BR_THRESHOLDS,  "s-",  "tab:blue"),
    ("HSV Ellipse",    hsv_factory,        HSV_THRESHOLDS, "^-",  "tab:green"),
    ("Canny+Colour",   canny_factory,      BR_THRESHOLDS,  "v-",  "tab:purple"),
    ("HSV + RANSAC",   hsv_ransac_factory, HSV_THRESHOLDS, "o-",  "tab:red"),
]


# ---------------------------------------------------------------------------
# Run all evaluations once, cache results
# ---------------------------------------------------------------------------

def evaluate_per_image(data, seg_fn):
    """Per-image evaluation returning list of dicts with iou, dice, j per image."""
    results = []
    for idx, (img, gt) in enumerate(data):
        pred = seg_fn(img) > 0
        tp = int(np.sum(pred & gt))
        fp = int(np.sum(pred & ~gt))
        fn = int(np.sum(~pred & gt))
        tn = int(np.sum(~pred & ~gt))
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        results.append(dict(idx=idx, iou=iou, dice=dice, j=tpr - fpr))
    return results


def run_all_evaluations(all_data):
    """Run every method on every difficulty once. Returns cached results."""
    # cache[name][difficulty] = dict(fprs, tprs, ious, dices)  for sweep methods
    # cache[name][difficulty] = dict(tpr, fpr, iou, dice, j)   for adaptive
    cache = {}

    for name, factory, thresholds, _, _ in SWEEP_METHODS:
        cache[name] = {}
        for difficulty in ALL_SETS:
            print(f"  {name} on {difficulty}...")
            fprs, tprs, ious, dices = evaluate_sweep(
                all_data[difficulty], factory, thresholds)
            cache[name][difficulty] = dict(
                fprs=fprs, tprs=tprs, ious=ious, dices=dices,
                thresholds=thresholds)

    cache["Adaptive HSV"] = {}
    for difficulty in ALL_SETS:
        print(f"  Adaptive HSV on {difficulty}...")
        m = evaluate_aggregate(all_data[difficulty], adaptive_seg)
        cache["Adaptive HSV"][difficulty] = m

    return cache


# ---------------------------------------------------------------------------
# Figure 1: Comparative ROC curves
# ---------------------------------------------------------------------------

def generate_roc(cache):
    print("Generating ROC curves...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    for ax, difficulty in zip(axes, ALL_SETS):
        # Sweep methods
        for name, _, _, marker, color in SWEEP_METHODS:
            r = cache[name][difficulty]
            J = r['tprs'] - r['fprs']
            best = int(np.argmax(J))
            ax.plot(r['fprs'], r['tprs'], marker, ms=3, lw=1.2, color=color,
                    label=f"{name} (best J={J[best]:.3f})", markevery=2)
            ax.plot(r['fprs'][best], r['tprs'][best], '*', ms=12, color=color)

        # Adaptive HSV (single operating point on the HSV+RANSAC curve)
        m = cache["Adaptive HSV"][difficulty]
        ax.plot(m['fpr'], m['tpr'], 'D', ms=11, color='tab:orange',
                markeredgecolor='black', markeredgewidth=1.0,
                label=f"Adaptive HSV (J={m['j']:.3f})", zorder=5)

        ax.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.4)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{difficulty} ({difficulty})")
        ax.set_xlim(-0.005, 0.15)
        ax.set_ylim(0.5, 1.02)
        ax.legend(loc="lower right", fontsize=7.5)
        ax.grid(alpha=0.3)

    fig.suptitle("ROC Curves — Segmentation Method Comparison", fontsize=14,
                 fontweight='bold', y=1.01)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "task1_roc_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 2: IoU bar chart
# ---------------------------------------------------------------------------

def generate_iou_bar(cache):
    print("Generating IoU bar chart...")

    # Collect best IoU per method per difficulty
    methods_results = {}
    for name, _, _, _, _ in SWEEP_METHODS:
        methods_results[name] = {}
        for d in ALL_SETS:
            methods_results[name][d] = float(np.max(cache[name][d]['ious']))

    methods_results["Adaptive HSV"] = {}
    for d in ALL_SETS:
        methods_results["Adaptive HSV"][d] = cache["Adaptive HSV"][d]['iou']

    # Plot
    method_names = list(methods_results.keys())
    n_methods = len(method_names)
    x = np.arange(len(ALL_SETS))
    width = 0.15
    colors = ['tab:blue', 'tab:green', 'tab:purple', 'tab:red', 'tab:orange']

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, (name, color) in enumerate(zip(method_names, colors)):
        vals = [methods_results[name][d] for d in ALL_SETS]
        offset = (i - (n_methods - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=name, color=color, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                    f"{v:.3f}", ha='center', va='bottom', fontsize=7.5,
                    fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(ALL_SETS, fontsize=12)
    ax.set_ylabel("IoU (Intersection over Union)", fontsize=11)
    ax.set_title("Best IoU by Method and Difficulty", fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "task1_iou_bar.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out}")

    # Print IoU table
    print("\nIoU Table:")
    print(f"{'Method':<24} {'Easy':>8} {'Medium':>8} {'Hard':>8} {'Mean':>8}")
    for name in method_names:
        vals = [methods_results[name][d] for d in ALL_SETS]
        print(f"{name:<24} {vals[0]:>8.3f} {vals[1]:>8.3f} {vals[2]:>8.3f} {np.mean(vals):>8.3f}")

    # Collect Dice and J at best-J threshold for sweep methods, directly for adaptive
    print("\nDice Table:")
    print(f"{'Method':<24} {'Easy':>8} {'Medium':>8} {'Hard':>8} {'Mean':>8}")
    dice_results = {}
    j_results = {}
    for name in method_names:
        dice_results[name] = {}
        j_results[name] = {}
        for d in ALL_SETS:
            if name == "Adaptive HSV":
                dice_results[name][d] = cache["Adaptive HSV"][d]['dice']
                j_results[name][d] = cache["Adaptive HSV"][d]['j']
            else:
                r = cache[name][d]
                J_arr = r['tprs'] - r['fprs']
                best = int(np.argmax(J_arr))
                dice_results[name][d] = float(r['dices'][best])
                j_results[name][d] = float(J_arr[best])
        vals = [dice_results[name][d] for d in ALL_SETS]
        print(f"{name:<24} {vals[0]:>8.3f} {vals[1]:>8.3f} {vals[2]:>8.3f} {np.mean(vals):>8.3f}")

    print("\nYouden's J Table:")
    print(f"{'Method':<24} {'Easy':>8} {'Medium':>8} {'Hard':>8} {'Mean':>8}")
    for name in method_names:
        vals = [j_results[name][d] for d in ALL_SETS]
        print(f"{name:<24} {vals[0]:>8.3f} {vals[1]:>8.3f} {vals[2]:>8.3f} {np.mean(vals):>8.3f}")


# ---------------------------------------------------------------------------
# Figure 3: Pipeline visualisation
# ---------------------------------------------------------------------------

def generate_pipeline():
    print("Generating pipeline visualisation...")

    # Try images until we find one where the segmenter succeeds
    for difficulty in ["Easy", "Medium"]:
        paths = sorted(glob.glob(os.path.join(DATASET, difficulty, "images", "*.png")))
        for img_path in paths[::5]:  # sample every 5th
            img = cv2.imread(img_path)
            gt = cv2.imread(img_path.replace("images", "masks"), cv2.IMREAD_GRAYSCALE)
            img_float = img.astype(np.float32) / 255.0
            test_seg = SEGMENTERS['adaptive_hsv'](
                h_low=80, h_high=130, v_low=20, v_high=240,
                morph_close_ksize=31, s_candidates=list(range(5, 50, 3)),
                ransac_iter=1500, ransac_thresh=2.0,
            )
            test_seg.segment(img_float)
            if test_seg.ellipse_fit is not None:
                print(f"  Using {img_path}")
                break
        else:
            continue
        break

    seg = SEGMENTERS['adaptive_hsv'](
        h_low=80, h_high=130, v_low=20, v_high=240,
        morph_close_ksize=31, s_candidates=list(range(5, 50, 3)),
        ransac_iter=1500, ransac_thresh=2.0,
    )

    img_uint8 = img.copy()
    h, w = img_uint8.shape[:2]
    img_area = h * w

    blurred = cv2.GaussianBlur(img_uint8, (5, 5), 2.0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    final_mask = seg.segment(img_float)
    chosen_s = seg._chosen_s_low
    ellipse = seg.ellipse_fit

    lower = np.array([80, chosen_s, 20])
    upper = np.array([130, 255, 240])
    hsv_mask = cv2.inRange(hsv, lower, upper)

    ok, ck = 5, 31
    morph_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))
    morph_mask = cv2.morphologyEx(morph_mask, cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)))

    contours, _ = cv2.findContours(morph_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if len(c) >= 5 and cv2.contourArea(c) >= 0.005 * img_area]

    contour_img = img.copy()
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        cv2.drawContours(contour_img, [biggest], -1, (0, 255, 0), 2)

    ellipse_img = img.copy()
    if ellipse is not None:
        cv2.ellipse(ellipse_img, ellipse, (0, 255, 0), 2)

    overlay = img.copy()
    if final_mask is not None:
        mask_bool = final_mask > 0
        overlay[mask_bool] = (overlay[mask_bool] * 0.5 + np.array([0, 180, 0]) * 0.5).astype(np.uint8)
    if ellipse is not None:
        cv2.ellipse(overlay, ellipse, (0, 255, 0), 2)

    stages = [
        ("(a) Input image", img),
        ("(b) HSV colour mask\n" + f"(s_low={chosen_s})", cv2.cvtColor(hsv_mask, cv2.COLOR_GRAY2BGR)),
        ("(c) Morphological\ncleanup", cv2.cvtColor(morph_mask, cv2.COLOR_GRAY2BGR)),
        ("(d) Largest contour", contour_img),
        ("(e) RANSAC ellipse fit", ellipse_img),
        ("(f) Final mask + GT", overlay),
    ]

    fig, axes = plt.subplots(1, len(stages), figsize=(3.2 * len(stages), 3.2))
    for ax, (title, vis) in zip(axes, stages):
        ax.imshow(vis[:, :, ::-1])
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle("Adaptive HSV + RANSAC Segmentation Pipeline", fontsize=13,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "task1_pipeline.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 4: Best and worst segmentation examples
# ---------------------------------------------------------------------------

def generate_best_worst(all_data, all_paths):
    """Show 2 best and 2 worst segmentation results per difficulty for Adaptive HSV."""
    print("Generating best/worst examples...")

    n_examples = 2  # best + worst per difficulty
    fig, axes = plt.subplots(len(ALL_SETS), 2 * n_examples, figsize=(4.0 * 2 * n_examples, 4.0 * len(ALL_SETS)))

    for row, difficulty in enumerate(ALL_SETS):
        data = all_data[difficulty]
        paths = all_paths[difficulty]
        per_img = evaluate_per_image(data, adaptive_seg)

        # Sort by IoU
        ranked = sorted(per_img, key=lambda x: x['iou'])
        worst = ranked[:n_examples]
        best = ranked[-n_examples:][::-1]  # highest first

        examples = best + worst
        labels = [f"Best {i+1}" for i in range(n_examples)] + \
                 [f"Worst {i+1}" for i in range(n_examples)]

        for col, (ex, label) in enumerate(zip(examples, labels)):
            ax = axes[row][col]
            idx = ex['idx']
            img, gt = data[idx]

            # Run segmentation to get the mask
            pred = adaptive_seg(img) > 0

            # Overlay: green = TP, red = FN, blue = FP
            vis = img.copy()
            tp_mask = pred & gt
            fp_mask = pred & ~gt
            fn_mask = ~pred & gt

            vis[tp_mask] = (vis[tp_mask] * 0.5 + np.array([0, 180, 0]) * 0.5).astype(np.uint8)
            vis[fp_mask] = (vis[fp_mask] * 0.4 + np.array([180, 0, 0]) * 0.6).astype(np.uint8)
            vis[fn_mask] = (vis[fn_mask] * 0.4 + np.array([0, 0, 180]) * 0.6).astype(np.uint8)

            ax.imshow(vis[:, :, ::-1])
            fname = os.path.basename(paths[idx])
            ax.set_title(f"{difficulty} — {label}\n{fname}  IoU={ex['iou']:.3f}", fontsize=9)
            ax.axis("off")

    # Add colour legend at bottom
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=(0, 0.7, 0), label='True Positive'),
        Patch(facecolor=(0.7, 0, 0), label='False Positive'),
        Patch(facecolor=(0, 0, 0.7), label='False Negative'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Adaptive HSV — Best and Worst Segmentation Results", fontsize=14,
                 fontweight='bold', y=1.01)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "task1_best_worst.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------

def save_results_json(cache):
    """Export all evaluation results to evals/results.json."""
    os.makedirs("evals", exist_ok=True)
    export = {"methods": [], "best_by_j": [], "best_by_iou": []}

    # Per-threshold data for sweep methods
    for name, _, thresholds, _, _ in SWEEP_METHODS:
        for difficulty in ALL_SETS:
            r = cache[name][difficulty]
            J = r['tprs'] - r['fprs']
            best_j = int(np.argmax(J))
            best_iou = int(np.argmax(r['ious']))
            export["methods"].append({
                "method": name, "difficulty": difficulty,
                "thresholds": [int(t) for t in thresholds],
                "fprs": r['fprs'].tolist(), "tprs": r['tprs'].tolist(),
                "ious": r['ious'].tolist(), "dices": r['dices'].tolist(),
                "best_j_idx": best_j, "best_iou_idx": best_iou,
            })
            export["best_by_j"].append({
                "method": name, "difficulty": difficulty,
                "threshold": int(thresholds[best_j]),
                "tpr": float(r['tprs'][best_j]), "fpr": float(r['fprs'][best_j]),
                "j": float(J[best_j]), "iou": float(r['ious'][best_j]),
                "dice": float(r['dices'][best_j]),
            })
            export["best_by_iou"].append({
                "method": name, "difficulty": difficulty,
                "threshold": int(thresholds[best_iou]),
                "tpr": float(r['tprs'][best_iou]), "fpr": float(r['fprs'][best_iou]),
                "j": float(J[best_iou]), "iou": float(r['ious'][best_iou]),
                "dice": float(r['dices'][best_iou]),
            })

    # Adaptive HSV (single operating point)
    for difficulty in ALL_SETS:
        m = cache["Adaptive HSV"][difficulty]
        entry = {
            "method": "Adaptive HSV", "difficulty": difficulty,
            "threshold": "auto",
            "tpr": float(m['tpr']), "fpr": float(m['fpr']),
            "j": float(m['j']), "iou": float(m['iou']),
            "dice": float(m['dice']),
        }
        export["best_by_j"].append(entry)
        export["best_by_iou"].append(entry)

    json_path = "evals/results.json"
    with open(json_path, "w") as f:
        json.dump(export, f, indent=2)
    print(f"Results saved to {json_path}")


# ---------------------------------------------------------------------------
# --worst: per-image analysis
# ---------------------------------------------------------------------------

def run_worst_analysis(all_data, all_paths, n_worst):
    """Print and save per-image worst-case analysis for Adaptive HSV."""
    print(f"\n{'=' * 90}")
    print(f"  WORST {n_worst} IMAGES PER DIFFICULTY (Adaptive HSV, by IoU)")
    print(f"{'=' * 90}")

    worst_export = {}
    for difficulty in ALL_SETS:
        data = all_data[difficulty]
        paths = all_paths[difficulty]
        per_img = evaluate_per_image(data, adaptive_seg)

        # Attach filenames
        for item in per_img:
            item['path'] = os.path.basename(paths[item['idx']])

        per_img.sort(key=lambda x: x['iou'])
        display = per_img[:n_worst]

        print(f"\n--- Adaptive HSV | {difficulty} ({len(per_img)} images) ---")
        print(f"  {'#':>3}  {'Image':<35} {'IoU':>6}  {'Dice':>6}  {'J':>6}")
        print(f"  {'---':>3}  {'-' * 35} {'------':>6}  {'------':>6}  {'------':>6}")
        for rank, item in enumerate(display, 1):
            print(f"  {rank:>3}  {item['path']:<35} {item['iou']:>6.3f}  {item['dice']:>6.3f}  {item['j']:>6.3f}")

        all_ious = [x['iou'] for x in per_img]
        print(f"       {'MEAN':<35} {np.mean(all_ious):>6.3f}")
        print(f"       {'STD':<35} {np.std(all_ious):>6.3f}")

        worst_export[difficulty] = [
            {k: v for k, v in item.items() if k != 'idx'}
            for item in display
        ]

    os.makedirs("evals", exist_ok=True)
    worst_json = "evals/worst_images.json"
    with open(worst_json, "w") as f:
        json.dump(worst_export, f, indent=2)
    print(f"\nWorst-image results saved to {worst_json}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate Task 1 figures and results")
    parser.add_argument("--worst", type=int, default=0,
                        help="Show N worst images per difficulty (e.g. --worst 5)")
    args = parser.parse_args()

    print("Loading test data...")
    all_data = {}
    all_paths = {}
    for d in ALL_SETS:
        data, paths = load_set(d)
        all_data[d] = data
        all_paths[d] = paths
        print(f"  {d}: {len(data)} images")

    print("\nRunning evaluations (once)...")
    cache = run_all_evaluations(all_data)

    generate_roc(cache)
    generate_iou_bar(cache)
    generate_pipeline()
    generate_best_worst(all_data, all_paths)
    save_results_json(cache)

    if args.worst > 0:
        run_worst_analysis(all_data, all_paths, args.worst)

    print("\nDone! All figures saved to figures/")


if __name__ == "__main__":
    main()
