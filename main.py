import segmentation.segmentation as seg
from segmentation.segmentation import SEGMENTERS
from segmentation.corners import DETECTORS
from segmentation.filters import FILTERS
import matplotlib.pyplot as plt
import numpy as np

filter_methods = {
    'none': None,
    'gaussian': {'ksize': 5, 'sigma': 1.0},
    'median': {'ksize': 5},
    'bilateral': {'d': 9, 'sigma_color': 75, 'sigma_space': 75},
}

seg_methods = {
    'kmeans': {'k': 2},
    'region_growing': {'seed': (120, 120), 'thresh': 0.3},
    'connected_components': {'threshold': 0.5, 'min_area': 10000, 'connectedness': 8},
    'watershed': {'kernel_size': 10},
}

corner_methods = {
    'harris': {'threshold': 0.01},
    'shi_tomasi': {'max_corners': 200},
    'fast': {'threshold': 20},
    'orb': {'max_features': 500},
}


def apply_filter(img, name, params):
    """Apply a filter or return image unchanged if name is 'none'."""
    if name == 'none' or params is None:
        return img
    filt = FILTERS[name](**params)
    return filt.apply(img)


def to_binary_mask(labels, image):
    """
    Convert multi-label segmentation to a binary mask.
    The foreground label is chosen as the one whose mean pixel
    intensity (in the original image) is highest — assumes the
    object of interest is brighter or more colorful than background.
    """
    if image.ndim == 3:
        brightness = np.mean(image, axis=2)
    else:
        brightness = image

    unique = np.unique(labels)
    best_label = max(unique, key=lambda l: np.mean(brightness[labels == l]))

    mask = (labels == best_label).astype(np.uint8) * 255
    return mask


def main():
    img, gray_img = seg.load_image("Dataset_25/Easy/images/000002.png")

    n_filters = len(filter_methods)
    n_seg = len(seg_methods) + 1      # +1 for original/filtered column
    n_cor = len(corner_methods) + 1   # +1 for no-corners row

    # One figure per filter
    for filt_name, filt_params in filter_methods.items():
        filtered = apply_filter(img, filt_name, filt_params)
        filtered_rgb = filtered[:, :, ::-1] if filtered.ndim == 3 else filtered

        fig, axes = plt.subplots(n_cor, n_seg, figsize=(5 * n_seg, 5 * n_cor))
        fig.suptitle(f"Filter: {filt_name}", fontsize=18, fontweight='bold')

        # --- Row 0: segmentation → binary mask ---
        axes[0, 0].imshow(filtered_rgb if filtered.ndim == 3 else filtered, cmap="gray")
        axes[0, 0].set_title("Filtered")
        axes[0, 0].axis("off")

        masks = {}
        for j, (seg_name, seg_params) in enumerate(seg_methods.items(), start=1):
            segm = SEGMENTERS[seg_name](**seg_params)
            labels = segm.segment(filtered)
            mask = to_binary_mask(labels, filtered)
            masks[seg_name] = mask
            axes[0, j].imshow(mask, cmap="gray")
            axes[0, j].set_title(seg_name)
            axes[0, j].axis("off")

        # --- Rows 1+: corner detection on binary masks ---
        for i, (cor_name, cor_params) in enumerate(corner_methods.items(), start=1):
            # Corners on filtered original
            det = DETECTORS[cor_name](**cor_params)
            det.detect(filtered)
            vis = det.draw(filtered)
            axes[i, 0].imshow(vis[:, :, ::-1] if vis.ndim == 3 else vis, cmap="gray")
            axes[i, 0].set_title(f"{cor_name}\n{len(det.corners)} corners")
            axes[i, 0].axis("off")

            # Corners on each binary mask
            for j, seg_name in enumerate(seg_methods.keys(), start=1):
                mask = masks[seg_name]

                det2 = DETECTORS[cor_name](**cor_params)
                det2.detect(mask)

                # Draw corners on the mask (convert to 3-channel for colored dots)
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                vis2 = det2.draw(mask_bgr)
                axes[i, j].imshow(vis2[:, :, ::-1])
                axes[i, j].set_title(f"{len(det2.corners)} corners")
                axes[i, j].axis("off")

        plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    import cv2
    main()
