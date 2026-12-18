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

    # Fixed seed for reproducible results (seeded per-call from contour size)
    rng = np.random.RandomState(seed=n % (2**31))

    best_ellipse = None
    best_inlier_count = 0

    for _ in range(n_iter):
        idx = rng.choice(n, min_samples, replace=False)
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

    # Compute inlier ratio for the final ellipse
    inlier_ratio = 0.0
    if best_ellipse is not None:
        dists = _ellipse_distance(pts, best_ellipse)
        inlier_ratio = float(np.sum(dists < inlier_thresh)) / n

    return best_ellipse, inlier_ratio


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
                 min_area_ratio=0.005, max_aspect_ratio=2.5,
                 refine_mask=False,
                 use_ransac=False, ransac_iter=200, ransac_thresh=5.0):
        super().__init__(
            blur_ksize=blur_ksize, blur_sigma=blur_sigma,
            color_thresh=color_thresh,
            morph_open_ksize=morph_open_ksize, morph_close_ksize=morph_close_ksize,
            min_area_ratio=min_area_ratio, max_aspect_ratio=max_aspect_ratio,
            refine_mask=refine_mask,
            use_ransac=use_ransac, ransac_iter=ransac_iter, ransac_thresh=ransac_thresh,
        )

    def segment(self, image):
        if image.dtype != np.uint8:
            img_uint8 = (image * 255).astype(np.uint8)
        else:
            img_uint8 = image.copy()

        h, w = img_uint8.shape[:2]
        img_area = h * w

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

        # Step 4: Contour filtering + ellipse fit
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        min_area = self.params['min_area_ratio'] * img_area
        max_ar = self.params['max_aspect_ratio']
        contours = [c for c in contours if len(c) >= 5 and cv2.contourArea(c) >= min_area]

        ellipse_mask = np.zeros(color_mask.shape, np.uint8)
        ellipse_fit = None
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            if self.params['use_ransac']:
                ellipse_fit, self._ransac_inlier_ratio = ransac_fit_ellipse(
                    biggest,
                    n_iter=self.params['ransac_iter'],
                    inlier_thresh=self.params['ransac_thresh'],
                )
            else:
                hull = cv2.convexHull(biggest)
                ellipse_fit = cv2.fitEllipse(hull if len(hull) >= 5 else biggest)

            if ellipse_fit is not None:
                axes = ellipse_fit[1]
                ar = max(axes) / max(min(axes), 1)
                if ar <= max_ar:
                    cv2.ellipse(ellipse_mask, ellipse_fit, 255, -1)
                else:
                    ellipse_fit = None

        # Step 5: Optionally refine — intersect ellipse with colour mask
        if self.params['refine_mask'] and ellipse_fit is not None:
            final_mask = cv2.bitwise_and(ellipse_mask, color_mask * 255)
        else:
            final_mask = ellipse_mask

        # Store intermediates
        self.blurred = blurred
        self.blueness = blueness
        self.color_mask = color_mask * 255
        self.ellipse_mask = ellipse_mask
        self.ellipse_fit = ellipse_fit
        self.contours = contours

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
                 min_area_ratio=0.005, max_aspect_ratio=2.5,
                 use_ransac=False, ransac_iter=200, ransac_thresh=5.0):
        super().__init__(
            blur_ksize=blur_ksize, blur_sigma=blur_sigma,
            h_low=h_low, h_high=h_high,
            s_low=s_low, s_high=s_high,
            v_low=v_low, v_high=v_high,
            morph_open_ksize=morph_open_ksize, morph_close_ksize=morph_close_ksize,
            min_area_ratio=min_area_ratio, max_aspect_ratio=max_aspect_ratio,
            use_ransac=use_ransac, ransac_iter=ransac_iter, ransac_thresh=ransac_thresh,
        )

    def segment(self, image):
        if image.dtype != np.uint8:
            img_uint8 = (image * 255).astype(np.uint8)
        else:
            img_uint8 = image.copy()

        h, w = img_uint8.shape[:2]
        img_area = h * w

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

        # Step 4: Contour filtering + ellipse fit
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        min_area = self.params['min_area_ratio'] * img_area
        max_ar = self.params['max_aspect_ratio']
        contours = [c for c in contours if len(c) >= 5 and cv2.contourArea(c) >= min_area]

        ellipse_mask = np.zeros(color_mask.shape, np.uint8)
        ellipse_fit = None
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            if self.params['use_ransac']:
                ellipse_fit, self._ransac_inlier_ratio = ransac_fit_ellipse(
                    biggest,
                    n_iter=self.params['ransac_iter'],
                    inlier_thresh=self.params['ransac_thresh'],
                )
            else:
                hull = cv2.convexHull(biggest)
                ellipse_fit = cv2.fitEllipse(hull if len(hull) >= 5 else biggest)

            if ellipse_fit is not None:
                axes = ellipse_fit[1]
                ar = max(axes) / max(min(axes), 1)
                if ar <= max_ar:
                    cv2.ellipse(ellipse_mask, ellipse_fit, 255, -1)
                else:
                    ellipse_fit = None

        # Store intermediates
        self.blurred = blurred
        self.color_mask = color_mask * 255
        self.ellipse_mask = ellipse_mask
        self.ellipse_fit = ellipse_fit
        self.contours = contours

        return ellipse_mask


class AdaptiveHSVSegmenter(Segmenter):
    """
    Adaptive HSV segmenter — picks the best s_low threshold per image
    by running RANSAC at several thresholds and choosing the one with
    the highest inlier ratio (best ellipse fit quality).

    No global threshold needed — fully automatic per-image.
    """

    def __init__(self, blur_ksize=5, blur_sigma=2.0,
                 h_low=80, h_high=130,
                 s_candidates=None, s_high=255,
                 v_low=20, v_high=240,
                 morph_open_ksize=5, morph_close_ksize=31,
                 min_area_ratio=0.005, max_aspect_ratio=2.5,
                 ransac_iter=1500, ransac_thresh=2.0):
        if s_candidates is None:
            s_candidates = list(range(10, 50, 5))  # [10, 15, 20, 25, 30, 35, 40, 45]
        super().__init__(
            blur_ksize=blur_ksize, blur_sigma=blur_sigma,
            h_low=h_low, h_high=h_high,
            s_candidates=s_candidates, s_high=s_high,
            v_low=v_low, v_high=v_high,
            morph_open_ksize=morph_open_ksize, morph_close_ksize=morph_close_ksize,
            min_area_ratio=min_area_ratio, max_aspect_ratio=max_aspect_ratio,
            ransac_iter=ransac_iter, ransac_thresh=ransac_thresh,
        )

    def _eval_s_low(self, hsv, s_low, img_area):
        """Evaluate a single s_low candidate. Returns (ellipse, inlier_ratio)."""
        lower = np.array([self.params['h_low'], s_low, self.params['v_low']])
        upper = np.array([self.params['h_high'], self.params['s_high'], self.params['v_high']])
        mask = cv2.inRange(hsv, lower, upper)

        ok = self.params['morph_open_ksize']
        ck = self.params['morph_close_ksize']
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        min_area = self.params['min_area_ratio'] * img_area
        max_ar = self.params['max_aspect_ratio']
        contours = [c for c in contours if len(c) >= 5 and cv2.contourArea(c) >= min_area]

        if not contours:
            return None, 0.0

        biggest = max(contours, key=cv2.contourArea)
        ellipse, inlier_ratio = ransac_fit_ellipse(
            biggest,
            n_iter=self.params['ransac_iter'],
            inlier_thresh=self.params['ransac_thresh'],
        )

        if ellipse is not None:
            axes = ellipse[1]
            ar = max(axes) / max(min(axes), 1)
            if ar > max_ar:
                return None, 0.0

        return ellipse, inlier_ratio

    def segment(self, image):
        if image.dtype != np.uint8:
            img_uint8 = (image * 255).astype(np.uint8)
        else:
            img_uint8 = image.copy()

        h, w = img_uint8.shape[:2]
        img_area = h * w

        # Step 1: Gaussian blur
        bk = self.params['blur_ksize']
        bs = self.params['blur_sigma']
        blurred = cv2.GaussianBlur(img_uint8, (bk, bk), bs)

        # Step 2: Convert to HSV
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Step 3: Coarse-to-fine search over s_low candidates
        candidates = self.params['s_candidates']
        n = len(candidates)
        cache = {}

        # Coarse pass: evaluate every 3rd candidate
        coarse_step = max(1, n // 4)
        coarse_indices = list(range(0, n, coarse_step))
        if (n - 1) not in coarse_indices:
            coarse_indices.append(n - 1)

        best_idx = coarse_indices[0]
        best_ratio = -1.0
        for idx in coarse_indices:
            cache[idx] = self._eval_s_low(hsv, candidates[idx], img_area)
            if cache[idx][1] > best_ratio:
                best_ratio = cache[idx][1]
                best_idx = idx

        # Fine pass: evaluate neighbours around the coarse winner
        fine_lo = max(0, best_idx - coarse_step)
        fine_hi = min(n - 1, best_idx + coarse_step)
        for idx in range(fine_lo, fine_hi + 1):
            if idx not in cache:
                cache[idx] = self._eval_s_low(hsv, candidates[idx], img_area)

        # Pick overall best from all evaluated candidates
        best_ellipse = None
        best_inlier_ratio = -1.0
        best_s_low = None

        for idx, (ellipse, inlier_ratio) in cache.items():
            if inlier_ratio > best_inlier_ratio:
                best_inlier_ratio = inlier_ratio
                best_ellipse = ellipse
                best_s_low = candidates[idx]

        # Fill the best ellipse
        ellipse_mask = np.zeros((h, w), np.uint8)
        if best_ellipse is not None:
            cv2.ellipse(ellipse_mask, best_ellipse, 1, -1)

        self.ellipse_fit = best_ellipse
        self._ransac_inlier_ratio = best_inlier_ratio
        self._chosen_s_low = best_s_low
        self._n_evals = len(cache)

        return ellipse_mask


# Registry for easy looping
SEGMENTERS = {
    'br_ellipse': BREllipseSegmenter,
    'canny_color': CannyColorSegmenter,
    'hsv_ellipse': HSVEllipseSegmenter,
    'adaptive_hsv': AdaptiveHSVSegmenter,
}
