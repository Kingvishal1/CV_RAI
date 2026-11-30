import segmentation.segmentation as seg
import matplotlib.pyplot as plt

from segmentation.utils import color_ellipse_mask


def darken_background(img, mask):
    overlay = img[:, :, ::-1].copy()  # BGR -> RGB
    overlay[mask == 0] *= 0.3
    return overlay


def main():
    img, gray_img = seg.load_image("Dataset_25/Easy/images/000002.png")

    # Method A: colour (HSV) + ellipse fit
    mask = color_ellipse_mask(img)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    panels = [(img[:, :, ::-1], "Original"), (mask, "HSV ellipse mask"),
              (darken_background(img, mask), "Mask on image")]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
