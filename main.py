import segmentation.segmentation as seg
from segmentation.filters import FILTERS
import matplotlib.pyplot as plt
import numpy as np
import cv2

from segmentation.utils import hough_circle_mask

def main():
    img, gray_img = seg.load_image("Dataset_25/Easy/images/000002.png")

    blurred = FILTERS['gaussian'](ksize=9, sigma=5.0).apply(gray_img)
    edges = FILTERS['sobel'](ksize=3).apply(blurred)
    mask = hough_circle_mask(blurred)

    overlay = img[:, :, ::-1].copy()  # BGR -> RGB
    overlay[mask == 0] *= 0.3         # darken background

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    panels = [(gray_img, "Grayscale"), (blurred, "Gaussian blur"), (edges, "Sobel magnitude"),
              (mask, "Hough circle mask"), (overlay, "Mask on image")]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
