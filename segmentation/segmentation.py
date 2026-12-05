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


def _ellipse_distance(pts, ellipse):
    """Compute distance of points to an ellipse boundary."""
    (cx, cy), (w, h), angle = ellipse
    a, b = w / 2, h / 2
    if a < 1 or b < 1:
        return np.full(len(pts), np.inf)

    cos_a = np.cos(np.radians(angle))
    sin_a = np.sin(np.radians(angle))

    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    # Rotate points into ellipse-aligned frame
    x_rot = dx * cos_a + dy * sin_a
    y_rot = -dx * sin_a + dy * cos_a
    # Normalised distance from ellipse boundary
    r = np.sqrt((x_rot / a) ** 2 + (y_rot / b) ** 2)
    return np.abs(r - 1.0) * max(a, b)


def ransac_fit_ellipse(contour, n_iter=200, inlier_thresh=5.0, min_samples=6):
    """
    RANSAC ellipse fitting on contour points.

    Parameters
    ----------
    contour : np.ndarray
        Contour points from cv2.findContours, shape (N, 1, 2).
    n_iter : int
        Number of RANSAC iterations.
    inlier_thresh : float
        Max pixel distance from ellipse boundary to count as inlier.
    min_samples : int
        Points to sample per iteration (min 5 for ellipse fit).

    Returns
    -------
    best_ellipse : tuple or None
        ((cx, cy), (w, h), angle) or None if fitting fails.
    """
    pts = contour.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    if n < min_samples:
        return None

    best_ellipse = None
    best_inlier_count = 0

    for _ in range(n_iter):
        idx = np.random.choice(n, min_samples, replace=False)
        sample = pts[idx]
        try:
            ell = cv2.fitEllipse(sample)
        except cv2.error:
            continue

        # Reject degenerate ellipses
        axes = ell[1]
        if min(axes) < 1:
            continue

        dists = _ellipse_distance(pts, ell)
        inlier_count = np.sum(dists < inlier_thresh)

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_ellipse = ell

    # Refit on all inliers of the best model
    if best_ellipse is not None and best_inlier_count >= min_samples:
        dists = _ellipse_distance(pts, best_ellipse)
        inlier_pts = pts[dists < inlier_thresh]
        if len(inlier_pts) >= min_samples:
            try:
                best_ellipse = cv2.fitEllipse(inlier_pts)
            except cv2.error:
                pass

    return best_ellipse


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
                 color_thresh=22, morph_open_ksize=5, morph_close_ksize=31,
                 ransac_iter=200, ransac_thresh=5.0):
        super().__init__(
            blur_ksize=blur_ksize, blur_sigma=blur_sigma,
            color_thresh=color_thresh,
            morph_open_ksize=morph_open_ksize, morph_close_ksize=morph_close_ksize,
            ransac_iter=ransac_iter, ransac_thresh=ransac_thresh,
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

        # Step 4: RANSAC ellipse fit
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = [c for c in contours if len(c) >= 5]

        ellipse_mask = np.zeros(color_mask.shape, np.uint8)
        ellipse_fit = None
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            ellipse_fit = ransac_fit_ellipse(
                biggest,
                n_iter=self.params['ransac_iter'],
                inlier_thresh=self.params['ransac_thresh'],
            )
            if ellipse_fit is not None:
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
                 morph_close_ksize=31, ellipse_weight=0.0,
                 ransac_iter=200, ransac_thresh=5.0):
        super().__init__(
            blur_ksize=blur_ksize, blur_sigma=blur_sigma,
            color_thresh=color_thresh,
            canny_low=canny_low, canny_high=canny_high,
            dilate_iter=dilate_iter, morph_ksize=morph_ksize,
            edge_close_ksize=edge_close_ksize,
            morph_close_ksize=morph_close_ksize,
            ellipse_weight=ellipse_weight,
            ransac_iter=ransac_iter, ransac_thresh=ransac_thresh,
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

        # ---- RANSAC ellipse fit ----
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = [c for c in contours if len(c) >= 5]

        ellipse_mask = np.zeros(color_mask.shape, np.uint8)
        ellipse_fit = None
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            ellipse_fit = ransac_fit_ellipse(
                biggest,
                n_iter=self.params['ransac_iter'],
                inlier_thresh=self.params['ransac_thresh'],
            )
            if ellipse_fit is not None:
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


class CannyColorSegmenter(Segmenter):
    """
    Canny edge detection guided by B-R colour region (no ellipse prior).

    Pipeline:
    1. Gaussian blur
    2. B-R colour mask to locate blue region
    3. Canny edge detection on grayscale
    4. Mask edges to colour region neighbourhood (dilated colour mask)
    5. Morphological closing to connect edge gaps
    6. Find contours → fill largest one as final mask
    """

    def __init__(self, blur_ksize=5, blur_sigma=2.0,
                 color_thresh=22, canny_low=50, canny_high=100,
                 dilate_iter=10, morph_ksize=5, edge_close_ksize=15):
        super().__init__(
            blur_ksize=blur_ksize, blur_sigma=blur_sigma,
            color_thresh=color_thresh,
            canny_low=canny_low, canny_high=canny_high,
            dilate_iter=dilate_iter, morph_ksize=morph_ksize,
            edge_close_ksize=edge_close_ksize,
        )

    def segment(self, image):
        if image.dtype != np.uint8:
            img_uint8 = (image * 255).astype(np.uint8)
        else:
            img_uint8 = image.copy()

        bk = self.params['blur_ksize']
        bs = self.params['blur_sigma']
        blurred = cv2.GaussianBlur(img_uint8, (bk, bk), bs)

        # B-R colour mask (used only to focus Canny, not as shape prior)
        B = blurred[:, :, 0].astype(int)
        R = blurred[:, :, 2].astype(int)
        blueness = np.clip(B - R, 0, 255).astype(np.uint8)
        color_mask = (blueness > self.params['color_thresh']).astype(np.uint8)

        mk = self.params['morph_ksize']
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)

        # Canny edges
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        canny_edges = cv2.Canny(gray, self.params['canny_low'], self.params['canny_high'])

        # Mask edges to colour region neighbourhood
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk * 2 + 1, mk * 2 + 1))
        dilated = cv2.dilate(color_mask * 255, dilate_kernel, iterations=self.params['dilate_iter'])
        masked_edges = cv2.bitwise_and(canny_edges, dilated)

        # Close edge gaps
        eck = self.params['edge_close_ksize']
        edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eck, eck))
        masked_edges = cv2.morphologyEx(masked_edges, cv2.MORPH_CLOSE, edge_kernel, iterations=2)
        masked_edges = cv2.dilate(masked_edges, kernel, iterations=1)

        # Fill largest contour
        contours, _ = cv2.findContours(masked_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        final_mask = np.zeros(gray.shape, dtype=np.uint8)
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            cv2.drawContours(final_mask, [biggest], -1, 255, cv2.FILLED)

        # Store intermediates
        self.blurred = blurred
        self.color_mask = color_mask * 255
        self.canny_edges = canny_edges
        self.masked_edges = masked_edges
        self.final_mask = final_mask

        return final_mask


class HSVEllipseSegmenter(Segmenter):
    """
    HSV colour thresholding with ellipse fit.

    Pipeline:
    1. Gaussian blur
    2. Convert to HSV, threshold H/S/V channels → binary mask
    3. Morph open (remove specks) + morph close (fill holes)
    4. Find contours → biggest → convex hull → ellipse fit
    5. Fill the fitted ellipse as the final mask
    """

    def __init__(self, blur_ksize=5, blur_sigma=1.0,
                 h_low=50, h_high=140, s_low=50, s_high=255, v_low=0, v_high=255,
                 morph_open_ksize=5, morph_close_ksize=31,
                 ransac_iter=200, ransac_thresh=5.0):
        super().__init__(
            blur_ksize=blur_ksize, blur_sigma=blur_sigma,
            h_low=h_low, h_high=h_high,
            s_low=s_low, s_high=s_high,
            v_low=v_low, v_high=v_high,
            morph_open_ksize=morph_open_ksize, morph_close_ksize=morph_close_ksize,
            ransac_iter=ransac_iter, ransac_thresh=ransac_thresh,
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

        # Step 2: HSV threshold
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lower = np.array([self.params['h_low'], self.params['s_low'], self.params['v_low']], dtype=np.uint8)
        upper = np.array([self.params['h_high'], self.params['s_high'], self.params['v_high']], dtype=np.uint8)
        color_mask = (cv2.inRange(hsv, lower, upper) > 0).astype(np.uint8)

        # Step 3: Morph cleanup
        ok = self.params['morph_open_ksize']
        ck = self.params['morph_close_ksize']
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN,
                                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE,
                                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)))

        # Step 4: RANSAC ellipse fit
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = [c for c in contours if len(c) >= 5]

        ellipse_mask = np.zeros(color_mask.shape, np.uint8)
        ellipse_fit = None
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            ellipse_fit = ransac_fit_ellipse(
                biggest,
                n_iter=self.params['ransac_iter'],
                inlier_thresh=self.params['ransac_thresh'],
            )
            if ellipse_fit is not None:
                cv2.ellipse(ellipse_mask, ellipse_fit, 255, -1)

        # Store intermediates
        self.blurred = blurred
        self.color_mask = color_mask * 255
        self.ellipse_mask = ellipse_mask
        self.ellipse_fit = ellipse_fit
        self.contours = contours

        return ellipse_mask


# Registry for easy looping
SEGMENTERS = {
    'br_ellipse': BREllipseSegmenter,
    'hybrid': HybridSegmenter,
    'canny_color': CannyColorSegmenter,
    'hsv_ellipse': HSVEllipseSegmenter,
}
