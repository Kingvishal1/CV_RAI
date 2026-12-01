from abc import ABC, abstractmethod
import numpy as np
import cv2


def load_image(image_path):
    """Load image and convert to float representation."""
    raw_img = cv2.imread(image_path)
    raw_gray_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
    img = raw_img.astype(np.float32) / 255.
    gray_img = raw_gray_img.astype(np.float32) / 255.
    return img, gray_img


class Segmenter(ABC):
    """Base interface for all segmentation methods."""

    def __init__(self, **params):
        self.params = params

    @property
    def name(self):
        return self.__class__.__name__

    @abstractmethod
    def segment(self, image):
        """
        Run segmentation on an image.

        Parameters
        ----------
        image: input image (np.ndarray)

        Returns
        ----------
        label_map: (H, W) integer array of segment labels
        """
        pass

    def __repr__(self):
        return f"{self.name}({self.params})"


class KMeansSegmenter(Segmenter):
    """K-means segmentation. Works on grayscale or RGB."""

    def __init__(self, k=2, max_iter=100):
        super().__init__(k=k, max_iter=max_iter)

    def segment(self, image):
        h, w = image.shape[:2]
        k = self.params['k']
        max_iter = self.params['max_iter']

        if image.ndim == 2:
            samples = image.reshape(-1, 1)
        else:
            samples = image.reshape(-1, image.shape[2])

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, 1e-4)
        _, labels, centers = cv2.kmeans(
            samples, k, None, criteria, attempts=10, flags=cv2.KMEANS_PP_CENTERS
        )

        self.centers = centers
        return labels.flatten().reshape(h, w).astype(np.uint8)


class RegionGrowingSegmenter(Segmenter):
    """Region growing via cv2.floodFill."""

    def __init__(self, seed=(0, 0), thresh=0.4, connectedness=4):
        super().__init__(seed=seed, thresh=thresh, connectedness=connectedness)

    def segment(self, image):
        h, w = image.shape[:2]
        seed = self.params['seed']
        thresh = self.params['thresh']
        connectedness = self.params['connectedness']

        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        flags = connectedness | (255 << 8) | cv2.FLOODFILL_MASK_ONLY

        work_img = image.copy()
        cv2.floodFill(work_img, mask, seed, 0, loDiff=thresh, upDiff=thresh, flags=flags)

        return mask[1:-1, 1:-1]


class ConnectedComponentsSegmenter(Segmenter):
    """Connected-component labeling on a binary image."""

    def __init__(self, threshold=0.4, connectedness=4, min_area=0):
        super().__init__(threshold=threshold, connectedness=connectedness, min_area=min_area)

    def segment(self, image):
        threshold = self.params['threshold']
        connectedness = self.params['connectedness']
        min_area = self.params['min_area']

        if image.ndim == 3:
            if image.dtype != np.uint8:
                image = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image = image.astype(np.float32) / 255.0

        binary = (image > threshold).astype(np.uint8) * 255
        num_labels, label_map, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=connectedness
        )

        self.num_labels = num_labels
        self.stats = stats
        self.centroids = centroids

        if min_area > 0:
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] < min_area:
                    label_map[label_map == i] = 0

        return label_map


class WatershedSegmenter(Segmenter):
    """Marker-based watershed segmentation."""

    def __init__(self, binary_fg=None, kernel_size=3, dist_thresh_ratio=0.5):
        super().__init__(kernel_size=kernel_size, dist_thresh_ratio=dist_thresh_ratio)
        self.binary_fg = binary_fg

    def segment(self, image):
        kernel_size = self.params['kernel_size']
        dist_thresh_ratio = self.params['dist_thresh_ratio']

        # Ensure uint8 BGR for cv2.watershed
        if image.dtype != np.uint8:
            img_uint8 = (image * 255).astype(np.uint8)
        else:
            img_uint8 = image

        if self.binary_fg is None:
            gray = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2GRAY)
            _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            fg = (self.binary_fg > 0).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

        opening = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)

        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, dist_thresh_ratio * dist_transform.max(), 255, 0)
        sure_fg = sure_fg.astype(np.uint8)

        unknown = cv2.subtract(sure_bg, sure_fg)

        num_labels, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        labels = cv2.watershed(img_uint8, markers)

        self.num_segments = num_labels - 1
        return labels


# Registry for easy looping
SEGMENTERS = {
    'kmeans': KMeansSegmenter,
    'region_growing': RegionGrowingSegmenter,
    'connected_components': ConnectedComponentsSegmenter,
    'watershed': WatershedSegmenter,
}
