import segmentation.segmentation as seg

from segmentation.segmentation import SEGMENTERS

methods = {
    'kmeans': {'k': 4},
    'connected_components': {'threshold': 100, 'min_area': 1000, 'connectedness': 8},
    'watershed': {'kernel_size': 3},
}

def main():
    img, gray_img = seg.load_image("Dataset_25/Easy/images/000002.png")
    for name, params in methods.items():
        segm = SEGMENTERS[name](**params)
        labels = segm.segment(img)
        print(f"{segm.name}: {labels.max()} segments")


if __name__ == "__main__":
    main()
