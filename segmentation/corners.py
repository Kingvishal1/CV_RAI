from abc import ABC, abstractmethod
import numpy as np
import cv2


class CornerDetector(ABC):
    """Base interface for all corner detection methods."""

    def __init__(self, **params):
        self.params = params

    @property
    def name(self):
        return self.__class__.__name__

    @abstractmethod
    def detect(self, image):
        """
        Detect corners in a grayscale image.

        Parameters
        ----------
        image: grayscale image (H, W), float32 or uint8

        Returns
        ----------
        corners: list of (x, y) pixel coordinates
        """
        pass

    def draw(self, image, color=(0, 0, 255), radius=3):
        """Draw detected corners on a copy of the image."""
        if image.ndim == 2:
            vis = cv2.cvtColor(
                (image * 255).astype(np.uint8) if image.dtype != np.uint8 else image,
                cv2.COLOR_GRAY2BGR,
            )
        else:
            vis = image.copy()
            if vis.dtype != np.uint8:
                vis = (vis * 255).astype(np.uint8)

        for x, y in self.corners:
            cv2.circle(vis, (x, y), radius, color, -1)
        return vis

    def __repr__(self):
        return f"{self.name}({self.params})"


class HarrisDetector(CornerDetector):
    """Harris corner detector via cv2.cornerHarris."""

    def __init__(self, block_size=2, ksize=3, k=0.04, threshold=0.01):
        super().__init__(block_size=block_size, ksize=ksize, k=k, threshold=threshold)

    def detect(self, image):
        gray = self._to_gray(image)

        response = cv2.cornerHarris(
            gray, self.params['block_size'], self.params['ksize'], self.params['k']
        )

        thresh = self.params['threshold'] * response.max()
        ys, xs = np.where(response > thresh)
        self.corners = list(zip(xs.tolist(), ys.tolist()))
        self.response = response
        return self.corners

    @staticmethod
    def _to_gray(image):
        if image.ndim == 3:
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.dtype != np.float32:
            image = image.astype(np.float32)
        return image


class ShiTomasiDetector(CornerDetector):
    """Shi-Tomasi (Good Features to Track) via cv2.goodFeaturesToTrack."""

    def __init__(self, max_corners=500, quality_level=0.01, min_distance=10):
        super().__init__(
            max_corners=max_corners, quality_level=quality_level, min_distance=min_distance
        )

    def detect(self, image):
        gray = self._to_gray(image)

        pts = cv2.goodFeaturesToTrack(
            gray,
            self.params['max_corners'],
            self.params['quality_level'],
            self.params['min_distance'],
        )

        if pts is not None:
            self.corners = [(int(p[0][0]), int(p[0][1])) for p in pts]
        else:
            self.corners = []
        return self.corners

    @staticmethod
    def _to_gray(image):
        if image.ndim == 3:
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.dtype != np.float32:
            image = image.astype(np.float32)
        return image


class FASTDetector(CornerDetector):
    """FAST corner detector via cv2.FastFeatureDetector."""

    def __init__(self, threshold=10, non_max_suppression=True):
        super().__init__(threshold=threshold, non_max_suppression=non_max_suppression)

    def detect(self, image):
        gray = self._to_gray(image)

        fast = cv2.FastFeatureDetector_create(
            threshold=self.params['threshold'],
            nonmaxSuppression=self.params['non_max_suppression'],
        )
        keypoints = fast.detect(gray, None)

        self.corners = [(int(kp.pt[0]), int(kp.pt[1])) for kp in keypoints]
        return self.corners

    @staticmethod
    def _to_gray(image):
        if image.ndim == 3:
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        return image


class ORBDetector(CornerDetector):
    """ORB keypoint detector via cv2.ORB."""

    def __init__(self, max_features=500):
        super().__init__(max_features=max_features)

    def detect(self, image):
        gray = self._to_gray(image)

        orb = cv2.ORB_create(nfeatures=self.params['max_features'])
        keypoints = orb.detect(gray, None)

        self.corners = [(int(kp.pt[0]), int(kp.pt[1])) for kp in keypoints]
        self.keypoints = keypoints
        return self.corners

    @staticmethod
    def _to_gray(image):
        if image.ndim == 3:
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        return image


DETECTORS = {
    'harris': HarrisDetector,
    'shi_tomasi': ShiTomasiDetector,
    'fast': FASTDetector,
    'orb': ORBDetector,
}
