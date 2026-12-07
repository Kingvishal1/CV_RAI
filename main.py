import time
import segmentation.segmentation as seg
from segmentation.segmentation import SEGMENTERS
from segmentation.perspective import warp_ellipse_to_disk
import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# Production Configs — Eval Results (355 images: Easy/Medium/Hard)
#
# Method 1: B-R + RANSAC (mc=9, R1500, t=3, color_thresh=11)
#   Easy:   J=0.945  IoU=0.881  Dice=0.937
#   Medium: J=0.906  IoU=0.803  Dice=0.891
#   Hard:   J=0.639  IoU=0.604  Dice=0.753
#
# Method 2: Adaptive HSV (auto per-image threshold via RANSAC inlier ratio)
#   Easy:   J=0.985  IoU=0.981  Dice=0.990
#   Medium: J=0.940  IoU=0.859  Dice=0.924
#   Hard:   J=0.684  IoU=0.647  Dice=0.786
#   Avg IoU=0.829 (vs 0.775 best fixed-threshold)
#
# Fixed-threshold HSV configs (kept for reference):
#   best_easy_med  T=40  Avg IoU=0.775  (Easy=0.922, Med=0.818, Hard=0.584)
#   balanced       T=34  Avg IoU=0.767  (Easy=0.862, Med=0.839, Hard=0.599)
#   best_hard      T=28  Avg IoU=0.766  (Easy=0.862, Med=0.827, Hard=0.610)
# ============================================================================

# Fixed-threshold configs (for comparison / fallback)
HSV_FIXED_CONFIGS = {
    'best_easy_med': dict(
        blur_ksize=5, blur_sigma=2.0,
        h_low=80, h_high=130,
        s_low=40, s_high=255,
        v_low=30, v_high=220,
        morph_close_ksize=31,
        use_ransac=True, ransac_iter=1500, ransac_thresh=3.0,
    ),
    'balanced': dict(
        blur_ksize=5, blur_sigma=2.0,
        h_low=80, h_high=130,
        s_low=34, s_high=255,
        v_low=20, v_high=240,
        morph_close_ksize=31,
        use_ransac=True, ransac_iter=1500, ransac_thresh=3.0,
    ),
    'best_hard': dict(
        blur_ksize=5, blur_sigma=2.0,
        h_low=80, h_high=130,
        s_low=28, s_high=255,
        v_low=20, v_high=240,
        morph_close_ksize=15,
        use_ransac=True, ransac_iter=1500, ransac_thresh=3.0,
    ),
}


def main():
    img, gray_img = seg.load_image("Dataset_25/Easy/images/000030.png")
    img_u8 = (img * 255).astype(np.uint8)

    # ========== Method 1: B-R + RANSAC Ellipse ==========
    t0 = time.perf_counter()
    br = SEGMENTERS['br_ellipse'](
        blur_ksize=5, blur_sigma=2.0, color_thresh=11,
        morph_close_ksize=9,
        use_ransac=True, ransac_iter=1500, ransac_thresh=3.0,
    )
    mask_br = br.segment(img)
    t_br = time.perf_counter() - t0
    print(f"B-R RANSAC: {t_br*1000:.1f} ms")

    # ========== Method 2: Adaptive HSV (auto threshold per image) ==========
    t0 = time.perf_counter()
    hsv = SEGMENTERS['adaptive_hsv'](
        h_low=80, h_high=130,
        v_low=20, v_high=240,
        morph_close_ksize=31,
        ransac_iter=1500, ransac_thresh=3.0,
        s_candidates=list(range(5, 50, 3)),  # fine search
    )
    mask_hsv = hsv.segment(img)
    t_hsv = time.perf_counter() - t0
    print(f"Adaptive HSV: {t_hsv*1000:.1f} ms (chose s_low={hsv._chosen_s_low}, "
          f"inlier ratio={hsv._ransac_inlier_ratio:.3f}, "
          f"evals={hsv._n_evals}/{len(list(range(5, 50, 3)))})")

    # ========== Method 3: Fixed HSV, no RANSAC (fast, for real-time) ==========
    t0 = time.perf_counter()
    hsv_fast = SEGMENTERS['hsv_ellipse'](
        blur_ksize=5, blur_sigma=2.0,
        h_low=80, h_high=130,
        s_low=34, s_high=255,
        v_low=20, v_high=240,
        morph_close_ksize=31,
    )
    mask_hsv_fast = hsv_fast.segment(img)
    t_fast = time.perf_counter() - t0
    print(f"HSV fixed (no RANSAC): {t_fast*1000:.1f} ms")

    # ========== Perspective Warp ==========
    warped_br = None
    if br.ellipse_fit is not None:
        warped_br = warp_ellipse_to_disk(img_u8, br.ellipse_fit, output_size=256)

    warped_hsv = None
    if hsv.ellipse_fit is not None:
        warped_hsv = warp_ellipse_to_disk(img_u8, hsv.ellipse_fit, output_size=256)

    warped_fast = None
    if hsv_fast.ellipse_fit is not None:
        warped_fast = warp_ellipse_to_disk(img_u8, hsv_fast.ellipse_fit, output_size=256)

    # ========== Centroid of the AO (centre of the fitted ellipse) ==========
    centroids = {}
    for name, segmenter in [("B-R", br), ("HSV", hsv), ("HSV-fast", hsv_fast)]:
        if segmenter.ellipse_fit is not None:
            cx, cy = segmenter.ellipse_fit[0]
            centroids[name] = (cx, cy)
            print(f"{name} centroid: ({cx:.1f}, {cy:.1f})")

    # ========== Display ==========
    fig, axes = plt.subplots(3, 3, figsize=(15, 14))
    fig.suptitle("Segmentation + Perspective Warp", fontsize=16, fontweight='bold')

    # Row 1: B-R + RANSAC Ellipse
    axes[0, 0].imshow(img_u8[:, :, ::-1])
    axes[0, 0].set_title("Original")

    axes[0, 1].imshow(mask_br, cmap="gray")
    axes[0, 1].set_title("B-R RANSAC Mask")

    if warped_br is not None:
        axes[0, 2].imshow(warped_br[:, :, ::-1])
        axes[0, 2].set_title("Warped (256×256)")
    else:
        axes[0, 2].text(0.5, 0.5, "No ellipse", ha='center', va='center')

    # Row 2: Adaptive HSV
    axes[1, 0].imshow(img_u8[:, :, ::-1])
    axes[1, 0].set_title("Original")

    axes[1, 1].imshow(mask_hsv, cmap="gray")
    axes[1, 1].set_title(f"Adaptive HSV (s={hsv._chosen_s_low})")

    if warped_hsv is not None:
        axes[1, 2].imshow(warped_hsv[:, :, ::-1])
        axes[1, 2].set_title("Warped (256×256)")
    else:
        axes[1, 2].text(0.5, 0.5, "No ellipse", ha='center', va='center')

    # Row 3: Fixed HSV (no RANSAC)
    axes[2, 0].imshow(img_u8[:, :, ::-1])
    axes[2, 0].set_title("Original")

    axes[2, 1].imshow(mask_hsv_fast, cmap="gray")
    axes[2, 1].set_title("HSV fixed s=34 (no RANSAC)")

    if warped_fast is not None:
        axes[2, 2].imshow(warped_fast[:, :, ::-1])
        axes[2, 2].set_title("Warped (256×256)")
    else:
        axes[2, 2].text(0.5, 0.5, "No ellipse", ha='center', va='center')

    # Mark the centroid on each mask
    for ax, name in [(axes[0, 1], "B-R"), (axes[1, 1], "HSV"), (axes[2, 1], "HSV-fast")]:
        if name in centroids:
            ax.plot(*centroids[name], 'r+', markersize=15, markeredgewidth=2)

    for ax in axes.flat:
        ax.axis("off")

    axes[0, 0].annotate("B-R + RANSAC", xy=(-0.15, 0.5), xycoords='axes fraction',
                         ha='right', va='center', fontsize=13, fontweight='bold', rotation=90)
    axes[1, 0].annotate("Adaptive HSV", xy=(-0.15, 0.5), xycoords='axes fraction',
                         ha='right', va='center', fontsize=13, fontweight='bold', rotation=90)
    axes[2, 0].annotate("HSV fast", xy=(-0.15, 0.5), xycoords='axes fraction',
                         ha='right', va='center', fontsize=13, fontweight='bold', rotation=90)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
