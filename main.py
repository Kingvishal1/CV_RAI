import segmentation.segmentation as seg
from segmentation.segmentation import SEGMENTERS
import matplotlib.pyplot as plt
import numpy as np

methods = {
    'kmeans': {'k': 4},
    'connected_components': {'threshold': 100, 'min_area': 1000, 'connectedness': 8},
    'watershed': {'kernel_size': 3},
}

def main():
    img, gray_img = seg.load_image("Dataset_25/Easy/images/000002.png")

    n = len(methods) + 1
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))

    axes[0].imshow(img[:, :, ::-1])
    axes[0].set_title("Original")
    axes[0].axis("off")

    for ax, (name, params) in zip(axes[1:], methods.items()):
        segm = SEGMENTERS[name](**params)
        labels = segm.segment(img)
        ax.imshow(labels, cmap="nipy_spectral")
        ax.set_title(f"{segm.name}\n{labels.max()+1} segments")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
