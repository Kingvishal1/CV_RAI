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


class BREllipseSegmenter(Segmenter):
    """
    B-R (blue minus red) colour thresholding with ellipse fit.

    Pipeline:
    1. Gaussian blur
    2. B-R blueness map → threshold → binary mask
    3. Morph open (remove specks) + morph close (fill holes)
    4. Find contours → biggest → convex hull → ellipse fit
    5. Fill the fitted ellipse as the final mask
    """

    def __init__(self, blur_ksize=5, blur_sigma=1.0,
                 color_thresh=22, morph_open_ksize=5, morph_close_ksize=31):
        super().__init__(
            blur_ksize=blur_ksize, blur_sigma=blur_sigma,
            color_thresh=color_thresh,
            morph_open_ksize=morph_open_ksize, morph_close_ksize=morph_close_ksize,
        )

    def segment(self, image):
        if image.dtype != np.uint8:
            img_uint8 = (image * 255).astype(np.uint8)
        else:
            img_uint8 = image.copy()

        # Step 1: Gaussian blur
        bk = self.params['blur_ksize']
        bs = self.params['blur_sigma']
        blurred = cv2.GaussianBlur(img_uint8, (bk, bk), bs)

        # Step 2: B-R colour mask
        B = blurred[:, :, 0].astype(int)
        R = blurred[:, :, 2].astype(int)
        blueness = np.clip(B - R, 0, 255).astype(np.uint8)
        color_mask = (blueness > self.params['color_thresh']).astype(np.uint8)

        # Step 3: Morph cleanup
        ok = self.params['morph_open_ksize']
        ck = self.params['morph_close_ksize']
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN,
                                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE,
                                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)))

        # Step 4: Ellipse fit
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = [c for c in contours if len(c) >= 5]

        ellipse_mask = np.zeros(color_mask.shape, np.uint8)
        ellipse_fit = None
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            hull = cv2.convexHull(biggest)
            ellipse_fit = cv2.fitEllipse(hull if len(hull) >= 5 else biggest)
            cv2.ellipse(ellipse_mask, ellipse_fit, 255, -1)

        # Store intermediates
        self.blurred = blurred
        self.blueness = blueness
        self.color_mask = color_mask * 255
        self.ellipse_mask = ellipse_mask
        self.ellipse_fit = ellipse_fit
        self.contours = contours

        return ellipse_mask


class HybridSegmenter(Segmenter):
    """
    Combines B-R ellipse fit and Canny colour fill.

    Pipeline:
    1. Run both methods independently
    2. Intersect Canny mask with the ellipse — keeps Canny's precise boundary
       but only within the ellipse region (removes false positives)
    3. Union with the ellipse — fills any gaps the Canny missed
       using the ellipse as a shape prior
    4. Final result: ellipse-shaped overall, with Canny-refined edges
    """

    def __init__(self, blur_ksize=5, blur_sigma=1.0,
                 color_thresh=22, canny_low=50, canny_high=100,
                 dilate_iter=10, morph_ksize=5, edge_close_ksize=15,
                 morph_close_ksize=31, ellipse_weight=0.0):
        super().__init__(
            blur_ksize=blur_ksize, blur_sigma=blur_sigma,
            color_thresh=color_thresh,
            canny_low=canny_low, canny_high=canny_high,
            dilate_iter=dilate_iter, morph_ksize=morph_ksize,
            edge_close_ksize=edge_close_ksize,
            morph_close_ksize=morph_close_ksize,
            ellipse_weight=ellipse_weight,
        )

    def segment(self, image):
        if image.dtype != np.uint8:
            img_uint8 = (image * 255).astype(np.uint8)
        else:
            img_uint8 = image.copy()

        bk = self.params['blur_ksize']
        bs = self.params['blur_sigma']
        blurred = cv2.GaussianBlur(img_uint8, (bk, bk), bs)

        # ---- B-R colour mask ----
        B = blurred[:, :, 0].astype(int)
        R = blurred[:, :, 2].astype(int)
        blueness = np.clip(B - R, 0, 255).astype(np.uint8)
        color_mask = (blueness > self.params['color_thresh']).astype(np.uint8)

        mk = self.params['morph_ksize']
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
        mck = self.params['morph_close_ksize']
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mck, mck))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, close_kernel)

        # ---- Ellipse fit ----
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = [c for c in contours if len(c) >= 5]

        ellipse_mask = np.zeros(color_mask.shape, np.uint8)
        ellipse_fit = None
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            hull = cv2.convexHull(biggest)
            ellipse_fit = cv2.fitEllipse(hull if len(hull) >= 5 else biggest)
            cv2.ellipse(ellipse_mask, ellipse_fit, 255, -1)

        # ---- Canny edges (masked to colour region) ----
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        canny_edges = cv2.Canny(gray, self.params['canny_low'], self.params['canny_high'])

        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk * 2 + 1, mk * 2 + 1))
        dilated = cv2.dilate(color_mask * 255, dilate_kernel, iterations=self.params['dilate_iter'])
        masked_edges = cv2.bitwise_and(canny_edges, dilated)

        eck = self.params['edge_close_ksize']
        edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eck, eck))
        masked_edges = cv2.morphologyEx(masked_edges, cv2.MORPH_CLOSE, edge_kernel, iterations=2)
        masked_edges = cv2.dilate(masked_edges, kernel, iterations=1)

        # ---- Canny contour fill ----
        canny_contours, _ = cv2.findContours(masked_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        canny_mask = np.zeros(gray.shape, dtype=np.uint8)
        if canny_contours:
            biggest_canny = max(canny_contours, key=cv2.contourArea)
            cv2.drawContours(canny_mask, [biggest_canny], -1, 255, cv2.FILLED)

        # ---- Combine ----
        w = self.params['ellipse_weight']
        if w > 0 and ellipse_fit is not None:
            inner_ellipse = np.zeros_like(ellipse_mask)
            shrunk = (ellipse_fit[0], (ellipse_fit[1][0] * (1 - w), ellipse_fit[1][1] * (1 - w)), ellipse_fit[2])
            cv2.ellipse(inner_ellipse, shrunk, 255, -1)
            final_mask = cv2.bitwise_or(canny_mask, inner_ellipse)
            final_mask = cv2.bitwise_and(final_mask, ellipse_mask)
        else:
            final_mask = cv2.bitwise_or(canny_mask, ellipse_mask)

        # Store intermediates
        self.blurred = blurred
        self.color_mask = color_mask * 255
        self.ellipse_mask = ellipse_mask
        self.canny_edges = canny_edges
        self.masked_edges = masked_edges
        self.canny_mask = canny_mask
        self.ellipse_fit = ellipse_fit

        return final_mask


# Registry for easy looping
SEGMENTERS = {
    'br_ellipse': BREllipseSegmenter,
    'hybrid': HybridSegmenter,
}
