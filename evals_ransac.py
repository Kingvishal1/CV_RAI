"""
RANSAC parameter sweep: vary ransac_iter and ransac_thresh for
Adaptive HSV and Canny+Adaptive HSV, compare against previous best results.

Run:  python evals_ransac.py
"""
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import cv2
import matplotlib.pyplot as plt
import numpy as np

from segmentation.segmentation import SEGMENTERS

DATASET = "Dataset_25"
ALL_SETS = ["Easy", "Medium", "Hard"]

# RANSAC parameter grid
RANSAC_ITERS = [100, 300, 500, 800, 1000, 1500, 2000]
RANSAC_THRESHOLDS = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0]

# Fixed HSV params (blue globe)
HSV_PARAMS = dict(h_low=80, h_high=130, v_low=20, v_high=240)
S_CANDIDATES = list(range(5, 50, 3))


def _get_image_paths():
    paths = {}
    for s in ALL_SETS:
        paths[s] = sorted(glob.glob(os.path.join(DATASET, s, "images", "*.png")))
    return paths


def evaluate_method(image_paths, seg_fn):
    """Run segmentation on all images, return aggregate metrics."""
    TP = FP = FN = TN = 0
    for p in image_paths:
        img = cv2.imread(p)
        gt = cv2.imread(p.replace("images", "masks"), cv2.IMREAD_GRAYSCALE) > 0
        img_float = img.astype(np.float32) / 255.0
        pred = seg_fn(img_float) > 0
        TP += np.sum(pred & gt)
        FP += np.sum(pred & ~gt)
        FN += np.sum(~pred & gt)
        TN += np.sum(~pred & ~gt)

    tpr = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    fpr = FP / (FP + TN) if (FP + TN) > 0 else 0.0
    iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0.0
    dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0
    j = tpr - fpr
    return dict(tpr=tpr, fpr=fpr, iou=iou, dice=dice, j=j)


def _worker(args):
    """Worker: (difficulty, method_name, method_type, ransac_iter, ransac_thresh, image_paths)"""
    difficulty, method_name, method_type, r_iter, r_thresh, image_paths = args

    if method_type == "adaptive_hsv":
        def seg_fn(img):
            segm = SEGMENTERS['adaptive_hsv'](
                **HSV_PARAMS, morph_close_ksize=31,
                s_candidates=S_CANDIDATES,
                ransac_iter=r_iter, ransac_thresh=r_thresh,
            )
            return segm.segment(img)
    elif method_type == "canny_adaptive_hsv":
        def seg_fn(img):
            segm = SEGMENTERS['canny_adaptive_hsv'](
                **HSV_PARAMS, morph_close_ksize=31,
                s_candidates=S_CANDIDATES,
                ransac_iter=r_iter, ransac_thresh=r_thresh,
                canny_low=50, canny_high=100, dilate_iter=5,
                edge_close_ksize=15, canny_weight=0.3,
            )
            return segm.segment(img)
    else:
        raise ValueError(f"Unknown method_type: {method_type}")

    metrics = evaluate_method(image_paths, seg_fn)
    return difficulty, method_name, r_iter, r_thresh, metrics


def main():
    paths_by_set = _get_image_paths()
    total = sum(len(v) for v in paths_by_set.values())
    print(f"{total} test images across {list(paths_by_set.keys())}")

    # Build jobs
    jobs = []
    for difficulty in ALL_SETS:
        for r_iter in RANSAC_ITERS:
            for r_thresh in RANSAC_THRESHOLDS:
                name = f"Adaptive i={r_iter} t={r_thresh}"
                jobs.append((difficulty, name, "adaptive_hsv", r_iter, r_thresh, paths_by_set[difficulty]))

                name = f"Canny+Adaptive i={r_iter} t={r_thresh}"
                jobs.append((difficulty, name, "canny_adaptive_hsv", r_iter, r_thresh, paths_by_set[difficulty]))

    n_workers = min(len(jobs), mp.cpu_count())
    print(f"Running {len(jobs)} evaluations across {n_workers} workers...")
    t0 = time.perf_counter()

    results = {}  # (difficulty, method_name) -> metrics
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_worker, job): job for job in jobs}
        done = 0
        for future in as_completed(futures):
            difficulty, method_name, r_iter, r_thresh, metrics = future.result()
            results[(difficulty, method_name)] = metrics
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{len(jobs)} done...")

    elapsed = time.perf_counter() - t0
    print(f"\nAll {len(jobs)} evaluations done in {elapsed:.1f}s\n")

    # --- Build 2D heatmap data: (ransac_iter, ransac_thresh) -> avg IoU ---
    for method_type, method_label in [("Adaptive", "Adaptive"),
                                       ("Canny+Adaptive", "Canny+Adaptive")]:
        print(f"\n{'=' * 90}")
        print(f"  {method_label} — Avg IoU across difficulties")
        print(f"{'=' * 90}")

        # Header
        label = "iter\\thresh"
        header = f"{label:>12}"
        for t in RANSAC_THRESHOLDS:
            header += f"  {t:>6.1f}"
        print(header)
        print("-" * (12 + 8 * len(RANSAC_THRESHOLDS)))

        best_iou = -1
        best_config = None

        for r_iter in RANSAC_ITERS:
            row = f"{r_iter:>12d}"
            for r_thresh in RANSAC_THRESHOLDS:
                name = f"{method_label} i={r_iter} t={r_thresh}"
                ious = []
                for d in ALL_SETS:
                    key = (d, name)
                    if key in results:
                        ious.append(results[key]["iou"])
                avg_iou = np.mean(ious) if ious else 0.0
                row += f"  {avg_iou:>6.3f}"
                if avg_iou > best_iou:
                    best_iou = avg_iou
                    best_config = (r_iter, r_thresh)
            print(row)

        print(f"\nBest: iter={best_config[0]}, thresh={best_config[1]}, Avg IoU={best_iou:.4f}")

    # --- Detailed table: per-difficulty for top configs ---
    print(f"\n\n{'=' * 100}")
    print(f"  DETAILED RESULTS — Top configs per method")
    print(f"{'=' * 100}")
    print(f"{'Method':<35} {'Diff':<8} {'TPR':>6}  {'FPR':>6}  {'J':>6}  {'IoU':>6}  {'Dice':>6}")
    print(f"{'-' * 100}")

    for method_label in ["Adaptive", "Canny+Adaptive"]:
        # Find top 3 configs by avg IoU
        config_scores = []
        for r_iter in RANSAC_ITERS:
            for r_thresh in RANSAC_THRESHOLDS:
                name = f"{method_label} i={r_iter} t={r_thresh}"
                ious = [results[(d, name)]["iou"] for d in ALL_SETS if (d, name) in results]
                if ious:
                    config_scores.append((np.mean(ious), r_iter, r_thresh))
        config_scores.sort(reverse=True)

        for rank, (avg_iou, r_iter, r_thresh) in enumerate(config_scores[:5]):
            name = f"{method_label} i={r_iter} t={r_thresh}"
            for d in ALL_SETS:
                m = results[(d, name)]
                tag = f"{'*' if rank == 0 else ' '}{name}"
                print(f"{tag:<35} {d:<8} {m['tpr']:>6.3f}  {m['fpr']:>6.3f}  {m['j']:>6.3f}  {m['iou']:>6.3f}  {m['dice']:>6.3f}")
            print()

    # --- Heatmap plots ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("RANSAC Parameter Sweep — IoU Heatmaps", fontsize=14, fontweight='bold')

    for col, difficulty in enumerate(ALL_SETS):
        for row, method_label in enumerate(["Adaptive", "Canny+Adaptive"]):
            ax = axes[row, col]
            grid = np.zeros((len(RANSAC_ITERS), len(RANSAC_THRESHOLDS)))
            for i, r_iter in enumerate(RANSAC_ITERS):
                for j, r_thresh in enumerate(RANSAC_THRESHOLDS):
                    name = f"{method_label} i={r_iter} t={r_thresh}"
                    key = (difficulty, name)
                    grid[i, j] = results[key]["iou"] if key in results else 0

            im = ax.imshow(grid, aspect='auto', cmap='YlOrRd',
                           vmin=grid.min() - 0.02, vmax=grid.max() + 0.01)
            ax.set_xticks(range(len(RANSAC_THRESHOLDS)))
            ax.set_xticklabels([f"{t:.0f}" for t in RANSAC_THRESHOLDS])
            ax.set_yticks(range(len(RANSAC_ITERS)))
            ax.set_yticklabels(RANSAC_ITERS)
            ax.set_xlabel("RANSAC Threshold")
            ax.set_ylabel("RANSAC Iterations")
            ax.set_title(f"{method_label} — {difficulty}")

            # Annotate cells
            for i in range(len(RANSAC_ITERS)):
                for j in range(len(RANSAC_THRESHOLDS)):
                    ax.text(j, i, f"{grid[i, j]:.3f}", ha='center', va='center',
                            fontsize=7, color='black' if grid[i, j] > grid.mean() else 'white')

            fig.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    out_path = "evals/ransac_sweep.png"
    os.makedirs("evals", exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved {out_path}")

    # Save JSON
    export = {"results": [], "grid": {}}
    for key, metrics in results.items():
        difficulty, name = key
        export["results"].append({"method": name, "difficulty": difficulty, **metrics})

    for method_label in ["Adaptive", "Canny+Adaptive"]:
        grid_data = {}
        for d in ALL_SETS:
            grid_data[d] = {}
            for r_iter in RANSAC_ITERS:
                grid_data[d][str(r_iter)] = {}
                for r_thresh in RANSAC_THRESHOLDS:
                    name = f"{method_label} i={r_iter} t={r_thresh}"
                    key = (d, name)
                    if key in results:
                        grid_data[d][str(r_iter)][str(r_thresh)] = results[key]
        export["grid"][method_label] = grid_data

    json_path = "evals/ransac_sweep.json"
    with open(json_path, "w") as f:
        json.dump(export, f, indent=2)
    print(f"Saved {json_path}")

    plt.show()


if __name__ == "__main__":
    main()
