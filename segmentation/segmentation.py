import numpy as np
import cv2


def load_image(image_path):
    """Load image and convert to float representation."""
    raw_img = cv2.imread(image_path)
    raw_gray_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
    img = raw_img.astype(np.float32) / 255.
    gray_img = raw_gray_img.astype(np.float32) / 255.
    return img, gray_img


def kmeans(image, k, max_iter=100):
    """
    K-means segmentation using cv2.kmeans.
    Works on both grayscale (H, W) and RGB (H, W, 3) images.

    Parameters
    ----------
    image: input image (float32), grayscale or RGB
    k: number of clusters
    max_iter: maximum iterations

    Returns
    ----------
    centers: cluster centres (k, channels)
    labels: label image (H, W) with values 0..k-1
    """
    h, w = image.shape[:2]

    if image.ndim == 2:
        samples = image.reshape(-1, 1)
    else:
        samples = image.reshape(-1, image.shape[2])

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, 1e-4)
    _, labels, centers = cv2.kmeans(
        samples, k, None, criteria, attempts=10, flags=cv2.KMEANS_PP_CENTERS
    )

    labels = labels.flatten().reshape(h, w).astype(np.uint8)
    return centers, labels


def region_growing(img, seed, thresh, connectedness=4):
    """
    Region growing via cv2.floodFill.

    Parameters
    ----------
    img: grayscale image [H, W], float32 or uint8
    seed: (x, y) seed pixel coordinate
    thresh: intensity tolerance for growing
    connectedness: 4 or 8

    Returns
    ----------
    mask: binary mask [H, W] of the grown region
    """
    h, w = img.shape[:2]
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)

    flags = connectedness
    flags |= (255 << 8)  # fill mask with value 255
    flags |= cv2.FLOODFILL_MASK_ONLY

    work_img = img.copy()
    cv2.floodFill(work_img, mask, seed, 0, loDiff=thresh, upDiff=thresh, flags=flags)

    return mask[1:-1, 1:-1]


def connected_components(binary_img, connectedness=4):
    """
    Connected-component labeling using cv2.connectedComponentsWithStats.

    Parameters
    ----------
    binary_img: binary image [H, W] (nonzero = foreground)
    connectedness: 4 or 8

    Returns
    ----------
    num_labels: number of labels (including background as 0)
    label_map: labeled image [H, W]
    stats: stats array (num_labels, 5) — [x, y, w, h, area] per component
    centroids: centroid array (num_labels, 2)
    """
    binary_uint8 = (binary_img > 0).astype(np.uint8) * 255
    num_labels, label_map, stats, centroids = cv2.connectedComponentsWithStats(
        binary_uint8, connectivity=connectedness
    )
    return num_labels, label_map, stats, centroids


def watershed(img, binary_fg=None, kernel_size=3):
    """
    Watershed segmentation using cv2.watershed.

    Parameters
    ----------
    img: BGR color image (uint8)
    binary_fg: optional binary foreground mask (uint8/float).
               If None, Otsu thresholding is used to generate one.
    kernel_size: morphological kernel size for noise removal

    Returns
    ----------
    labels: label image [H, W] where:
            -1 = boundary, 0 = background, 1+ = segment IDs
    num_segments: number of distinct segments (excluding background)
    """
    if binary_fg is None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary_fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        binary_fg = (binary_fg > 0).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # Remove noise with morphological opening
    opening = cv2.morphologyEx(binary_fg, cv2.MORPH_OPEN, kernel, iterations=2)

    # Sure background — dilate to expand background region
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # Sure foreground — distance transform + threshold
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)

    # Unknown region = sure_bg - sure_fg
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Marker labeling
    num_labels, markers = cv2.connectedComponents(sure_fg)

    # Shift markers so background is 1 (not 0), unknown is 0
    markers = markers + 1
    markers[unknown == 255] = 0

    # Apply watershed
    labels = cv2.watershed(img, markers)

    # Adjust: background=0, boundaries=-1, segments start at 1
    # watershed sets boundaries to -1, background marker was 1
    num_segments = num_labels - 1  # exclude background marker

    return labels, num_segments
