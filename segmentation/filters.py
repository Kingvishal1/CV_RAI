from abc import ABC, abstractmethod
import numpy as np
import cv2


class Filter(ABC):
    """Base interface for all image filters."""

    def __init__(self, **params):
        self.params = params

    @property
    def name(self):
        return self.__class__.__name__

    @abstractmethod
    def apply(self, image):
        """
        Apply filter to an image.

        Parameters
        ----------
        image: input image (grayscale or color)

        Returns
        ----------
        filtered: filtered image, same shape as input
        """
        pass

    def __repr__(self):
        return f"{self.name}({self.params})"


class MeanFilter(Filter):
    """Mean (box) smoothing filter via cv2.blur."""

    def __init__(self, ksize=3):
        super().__init__(ksize=ksize)

    def apply(self, image):
        k = self.params['ksize']
        return cv2.blur(image, (k, k))


class GaussianFilter(Filter):
    """Gaussian smoothing filter via cv2.GaussianBlur."""

    def __init__(self, ksize=5, sigma=1.0):
        assert ksize % 2 == 1, "kernel size must be odd!"
        super().__init__(ksize=ksize, sigma=sigma)

    def apply(self, image):
        k = self.params['ksize']
        s = self.params['sigma']
        return cv2.GaussianBlur(image, (k, k), s, s)


class MedianFilter(Filter):
    """Median filter via cv2.medianBlur."""

    def __init__(self, ksize=5):
        assert ksize % 2 == 1, "kernel size must be odd!"
        super().__init__(ksize=ksize)

    def apply(self, image):
        return cv2.medianBlur(image, self.params['ksize'])


class BilateralFilter(Filter):
    """Bilateral filter via cv2.bilateralFilter (edge-preserving smoothing)."""

    def __init__(self, d=9, sigma_color=75, sigma_space=75):
        super().__init__(d=d, sigma_color=sigma_color, sigma_space=sigma_space)

    def apply(self, image):
        img = image
        if img.dtype == np.float32 or img.dtype == np.float64:
            img = (img * 255).astype(np.uint8)
        result = cv2.bilateralFilter(
            img, self.params['d'], self.params['sigma_color'], self.params['sigma_space']
        )
        if image.dtype == np.float32 or image.dtype == np.float64:
            result = result.astype(np.float32) / 255.0
        return result


class SobelFilter(Filter):
    """Sobel edge detection filter. Returns gradient magnitude."""

    def __init__(self, ksize=3):
        assert ksize in (1, 3, 5, 7), "Sobel ksize must be 1, 3, 5 or 7!"
        super().__init__(ksize=ksize)

    def apply(self, image):
        gray = self._to_gray(image)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=self.params['ksize'])
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=self.params['ksize'])
        self.sobel_x = sobel_x
        self.sobel_y = sobel_y
        return cv2.magnitude(sobel_x, sobel_y)

    @staticmethod
    def _to_gray(image):
        if image.ndim == 3:
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return image


class CannyFilter(Filter):
    """Canny edge detector via cv2.Canny."""

    def __init__(self, low=50, high=150):
        super().__init__(low=low, high=high)

    def apply(self, image):
        gray = self._to_gray(image)
        return cv2.Canny(gray, self.params['low'], self.params['high'])

    @staticmethod
    def _to_gray(image):
        if image.ndim == 3:
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        return image


FILTERS = {
    'mean': MeanFilter,
    'gaussian': GaussianFilter,
    'median': MedianFilter,
    'bilateral': BilateralFilter,
    'sobel': SobelFilter,
    'canny': CannyFilter,
}
