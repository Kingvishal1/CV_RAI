import time
import segmentation.segmentation as seg
from segmentation.segmentation import SEGMENTERS
import matplotlib.pyplot as plt
import numpy as np


def main():
    img, gray_img = seg.load_image("frames/sunbottom_f1000.png")
    img_u8 = (img * 255).astype(np.uint8)

    # Use sun_yellow config for yellow/orange globes, blue config for blue globes
    SUN_MODE = True  # Set False for blue globe
    if SUN_MODE:
        hsv_h_low, hsv_h_high = 10, 35
        hsv_v_low, hsv_v_high = 100, 255
    else:
        hsv_h_low, hsv_h_high = 80, 130
        hsv_v_low, hsv_v_high = 20, 240

    hsv_common = dict(
        h_low=hsv_h_low, h_high=hsv_h_high,
        v_low=hsv_v_low, v_high=hsv_v_high,
        morph_close_ksize=31,
        ransac_thresh=2.0,
        s_candidates=list(range(5, 50, 3)),
    )

    # Helper: overlay mask on image (green tint on detected pixels)
    def overlay(img, mask):
        vis = img.copy()
        m = (mask > 0)
        vis[m] = (vis[m] * 0.5 + np.array([0, 128, 0], dtype=np.uint8) * 0.5).astype(np.uint8)
        return vis

    # ========== Adaptive HSV at different RANSAC iterations ==========
    ransac_iters = [500, 1000, 1500]
    adaptive_results = []
    for r_iter in ransac_iters:
        t0 = time.perf_counter()
        hsv_seg = SEGMENTERS['adaptive_hsv'](**hsv_common, ransac_iter=r_iter)
        mask = hsv_seg.segment(img)
        elapsed = time.perf_counter() - t0
        adaptive_results.append((r_iter, hsv_seg, mask, elapsed))
        print(f"Adaptive HSV (iter={r_iter}): {elapsed*1000:.1f} ms, "
              f"s_low={hsv_seg._chosen_s_low}, "
              f"inlier={hsv_seg._ransac_inlier_ratio:.3f}, "
              f"evals={hsv_seg._n_evals}")

    # ========== Canny + Adaptive HSV ==========
    t0 = time.perf_counter()
    canny_hsv = SEGMENTERS['canny_adaptive_hsv'](
        **hsv_common, ransac_iter=500,
        canny_low=50, canny_high=100, dilate_iter=5,
        edge_close_ksize=15, canny_weight=0.3,
    )
    mask_canny = canny_hsv.segment(img)
    t_canny = time.perf_counter() - t0
    print(f"Canny+Adaptive HSV: {t_canny*1000:.1f} ms, "
          f"s_low={canny_hsv._chosen_s_low}, "
          f"inlier={canny_hsv._ransac_inlier_ratio:.3f}")

    # ========== Fast HSV (fixed threshold, no RANSAC) ==========
    t0 = time.perf_counter()
    hsv_fast = SEGMENTERS['hsv_ellipse'](
        blur_ksize=5, blur_sigma=2.0,
        h_low=hsv_h_low, h_high=hsv_h_high,
        s_low=34, s_high=255,
        v_low=hsv_v_low, v_high=hsv_v_high,
        morph_close_ksize=31,
    )
    mask_fast = hsv_fast.segment(img)
    t_fast = time.perf_counter() - t0
    print(f"HSV fast (no RANSAC): {t_fast*1000:.1f} ms")

    # ========== Display: 5 rows x 2 cols (overlay + mask) ==========
    n_rows = len(ransac_iters) + 2  # adaptive variants + canny + fast
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4 * n_rows))
    fig.suptitle("Segmentation Comparison — RANSAC iterations", fontsize=16, fontweight='bold')

    # Rows 0-2: Adaptive HSV at different RANSAC iters
    for row, (r_iter, hsv_seg, mask, elapsed) in enumerate(adaptive_results):
        axes[row, 0].imshow(overlay(img_u8, mask)[:, :, ::-1])
        axes[row, 0].set_title(f"Adaptive HSV (iter={r_iter}) — {elapsed*1000:.0f}ms")

        axes[row, 1].imshow(mask, cmap="gray")
        axes[row, 1].set_title(f"s={hsv_seg._chosen_s_low}, inlier={hsv_seg._ransac_inlier_ratio:.3f}")

        if hsv_seg.ellipse_fit is not None:
            cx, cy = hsv_seg.ellipse_fit[0]
            axes[row, 1].plot(cx, cy, 'r+', markersize=15, markeredgewidth=2)

        axes[row, 0].annotate(f"Adaptive\ni={r_iter}", xy=(-0.1, 0.5),
                               xycoords='axes fraction', ha='right', va='center',
                               fontsize=11, fontweight='bold', rotation=90)

    # Row 3: Canny + Adaptive HSV
    row_canny = len(ransac_iters)
    axes[row_canny, 0].imshow(overlay(img_u8, mask_canny)[:, :, ::-1])
    axes[row_canny, 0].set_title(f"Canny+Adaptive HSV — {t_canny*1000:.0f}ms")

    axes[row_canny, 1].imshow(mask_canny, cmap="gray")
    axes[row_canny, 1].set_title(f"s={canny_hsv._chosen_s_low}, inlier={canny_hsv._ransac_inlier_ratio:.3f}")

    if canny_hsv.ellipse_fit is not None:
        axes[row_canny, 1].plot(*canny_hsv.ellipse_fit[0], 'r+', markersize=15, markeredgewidth=2)

    axes[row_canny, 0].annotate("Canny+\nAdaptive", xy=(-0.1, 0.5),
                                 xycoords='axes fraction', ha='right', va='center',
                                 fontsize=11, fontweight='bold', rotation=90)

    # Row 4: Fast HSV (no RANSAC)
    row_fast = len(ransac_iters) + 1
    axes[row_fast, 0].imshow(overlay(img_u8, mask_fast)[:, :, ::-1])
    axes[row_fast, 0].set_title(f"HSV fast (no RANSAC) — {t_fast*1000:.0f}ms")

    axes[row_fast, 1].imshow(mask_fast, cmap="gray")
    axes[row_fast, 1].set_title("Fixed s=34")

    if hsv_fast.ellipse_fit is not None:
        axes[row_fast, 1].plot(*hsv_fast.ellipse_fit[0], 'r+', markersize=15, markeredgewidth=2)

    axes[row_fast, 0].annotate("HSV fast", xy=(-0.1, 0.5),
                                xycoords='axes fraction', ha='right', va='center',
                                fontsize=11, fontweight='bold', rotation=90)

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# A 02 Chessboard found in 17 of 17 images (1280x800)
# Camera Matrix:
#  [[910.7389774    0.         669.37205349]
#  [  0.         914.33939505 351.51591517]
#  [  0.           0.           1.        ]]
#
# Distortion Coefficients:
#  [[ 0.03420352 -0.05245521 -0.00137745  0.00024563  0.        ]]


# A 20 Chessboard found in 17 of 17 images (1280x800)
# Camera Matrix:
#  [[912.38643717   0.         703.86627937]
#  [  0.         915.92244451 366.77685664]
#  [  0.           0.           1.        ]]
#
# Distortion Coefficients:
#  [[ 0.0372167  -0.05143012 -0.00175613  0.00036199  0.        ]]
if __name__ == "__main__":
    main()
