import segmentation.segmentation as seg
from segmentation.segmentation import SEGMENTERS
from segmentation.perspective import warp_ellipse_to_disk
import matplotlib.pyplot as plt
import numpy as np


def main():
    img, gray_img = seg.load_image("Dataset_25/Hard/images/000003.png")
    img_u8 = (img * 255).astype(np.uint8)

    # ========== Method 1: B-R + Ellipse Fit ==========
    br = SEGMENTERS['br_ellipse'](blur_ksize=5, blur_sigma=1.0, color_thresh=22)
    mask_br = br.segment(img)

    # ========== Method 2: Hybrid (Ellipse + Canny) ==========
    hybrid = SEGMENTERS['hybrid'](
        blur_ksize=5, blur_sigma=1.0, color_thresh=22,
        canny_low=50, canny_high=100,
        dilate_iter=10, morph_ksize=5, edge_close_ksize=15,
    )
    mask_hybrid = hybrid.segment(img)

    # ========== Perspective Warp ==========
    warped_br = None
    if br.ellipse_fit is not None:
        warped_br = warp_ellipse_to_disk(img_u8, br.ellipse_fit, output_size=256)

    warped_hybrid = None
    if hybrid.ellipse_fit is not None:
        warped_hybrid = warp_ellipse_to_disk(img_u8, hybrid.ellipse_fit, output_size=256)

    # ========== Centroid of the AO (centre of the fitted ellipse) ==========
    centroids = {}
    for name, segmenter in [("B-R", br), ("Hybrid", hybrid)]:
        if segmenter.ellipse_fit is not None:
            cx, cy = segmenter.ellipse_fit[0]
            centroids[name] = (cx, cy)
            print(f"{name} centroid: ({cx:.1f}, {cy:.1f})")

    # ========== Display ==========
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Segmentation + Perspective Warp", fontsize=16, fontweight='bold')

    # Row 1: B-R + Ellipse
    axes[0, 0].imshow(img_u8[:, :, ::-1])
    axes[0, 0].set_title("Original")

    axes[0, 1].imshow(mask_br, cmap="gray")
    axes[0, 1].set_title("B-R Ellipse Mask")

    if warped_br is not None:
        axes[0, 2].imshow(warped_br[:, :, ::-1])
        axes[0, 2].set_title("Warped (256×256)")
    else:
        axes[0, 2].text(0.5, 0.5, "No ellipse", ha='center', va='center')

    # Row 2: Hybrid
    axes[1, 0].imshow(img_u8[:, :, ::-1])
    axes[1, 0].set_title("Original")

    axes[1, 1].imshow(mask_hybrid, cmap="gray")
    axes[1, 1].set_title("Hybrid Mask")

    if warped_hybrid is not None:
        axes[1, 2].imshow(warped_hybrid[:, :, ::-1])
        axes[1, 2].set_title("Warped (256×256)")
    else:
        axes[1, 2].text(0.5, 0.5, "No ellipse", ha='center', va='center')

    # Mark the centroid on each mask
    for ax, name in [(axes[0, 1], "B-R"), (axes[1, 1], "Hybrid")]:
        if name in centroids:
            ax.plot(*centroids[name], 'r+', markersize=15, markeredgewidth=2)

    for ax in axes.flat:
        ax.axis("off")

    axes[0, 0].annotate("B-R + Ellipse", xy=(-0.15, 0.5), xycoords='axes fraction',
                         ha='right', va='center', fontsize=13, fontweight='bold', rotation=90)
    axes[1, 0].annotate("Hybrid", xy=(-0.15, 0.5), xycoords='axes fraction',
                         ha='right', va='center', fontsize=13, fontweight='bold', rotation=90)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
