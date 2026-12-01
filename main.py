import segmentation.segmentation as seg
import matplotlib.pyplot as plt
import numpy as np
import cv2

from segmentation.utils import color_ellipse_mask
from segmentation.filters import FILTERS


# def darken_background(img, mask):
#     overlay = img[:, :, ::-1].copy()  # BGR -> RGB
#     overlay[mask == 0] *= 0.3
#     return overlay


def main():
    img, gray_img = seg.load_image("Dataset_25/Easy/images/000009.png")
    print(img.shape)

    # Blurr the image first
    img_u8 = (img * 255).astype(np.uint8)
    blurred_img = FILTERS["gaussian"](ksize=5, sigma=1.0).apply(img_u8)

    # Extract the B and R values then formulate B - R
    B = blurred_img[:, :, 0].astype(int)
    R = blurred_img[:, :, 2].astype(int)
    blueness = np.clip(B - R, 0, 255).astype(np.uint8)

    # Get the approximate mask
    mask = (blueness > 22).astype(np.uint8)

    # Clean the mask by removing the specs of white in background.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # Keep the biggest blob and fit an ellipse around it
    contours = [c for c in contours if len(c) >= 5] # fitEllipse when more than 5 points
    best = None

    if contours:
        biggest = max(contours, key=cv2.contourArea) # max by area
        hull = cv2.convexHull(biggest)
        best = cv2.fitEllipse(hull if len(hull) >= 5 else biggest)

    # Final mask generation
    final = np.zeros(mask.shape, np.uint8)
    if best is not None:
        cv2.ellipse(final, best, 1, -1)

    vis = img_u8[:, :, ::-1].copy()
    cv2.drawContours(vis, contours, -1, (255, 0, 0), 2)
    if best is not None:
        cv2.ellipse(vis, best, (0, 255, 0), 4)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].imshow(vis);   axes[0].set_title(f"{len(contours)} blobs (red), chosen (green)")
    axes[1].imshow(final, cmap="gray"); axes[1].set_title("Final mask")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    
    # # Method A: colour (HSV) + ellipse fit
    # mask = color_ellipse_mask(img)

    # fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    # panels = [(img[:, :, ::-1], "Original"), (mask, "HSV ellipse mask"),
    #           (darken_background(img, mask), "Mask on image")]
    # for ax, (im, title) in zip(axes, panels):
    #     ax.imshow(im, cmap="gray")
    #     ax.set_title(title)
    #     ax.axis("off")


if __name__ == "__main__":
    main()