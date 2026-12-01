"""
Task 1c: ROC curve for our segmentation method on the test set (Easy, Medium, Hard).

All parameters are fixed except one: the B - R threshold.
For each threshold, the full pipeline runs on every image and is compared with
the ground-truth mask pixel by pixel, giving one (FPR, TPR) point.

Run:  python evals.py      -> prints the table and saves roc.png
"""
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from segmentation.filters import FILTERS


DATASET = "Dataset_25"
SETS = ["Easy", "Medium", "Hard"]
THRESHOLDS = list(range(0, 62, 2))      # the one parameter we vary


def segment(img_u8, thresh):
    """Same pipeline as main.py. img_u8: BGR uint8 image. Returns a 0/1 mask."""
    # blur
    blurred_img = FILTERS["gaussian"](ksize=5, sigma=1.0).apply(img_u8)

    # blueness = B - R
    B = blurred_img[:, :, 0].astype(int)
    R = blurred_img[:, :, 2].astype(int)
    blueness = np.clip(B - R, 0, 255).astype(np.uint8)

    # threshold (the parameter we vary)
    mask = (blueness > thresh).astype(np.uint8)

    # open removes specks, close fills cloud/land holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))

    # biggest blob -> convex hull -> ellipse
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if len(c) >= 5]
    final = np.zeros(mask.shape, np.uint8)
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(biggest)
        best = cv2.fitEllipse(hull if len(hull) >= 5 else biggest)
        cv2.ellipse(final, best, 1, -1)
    return final


def load_test_set():
    data = []
    for s in SETS:
        for p in sorted(glob.glob(os.path.join(DATASET, s, "images", "*.png"))):
            img = cv2.imread(p)
            gt = cv2.imread(p.replace("images", "masks"), cv2.IMREAD_GRAYSCALE) > 0
            data.append((img, gt))
    return data


def main():
    data = load_test_set()
    print(f"{len(data)} test images")

    tprs, fprs = [], []
    for T in THRESHOLDS:
        TP = FP = FN = TN = 0
        for img, gt in data:
            pred = segment(img, T) > 0
            TP += np.sum(pred & gt)       # globe correctly found
            FP += np.sum(pred & ~gt)      # background wrongly marked as globe
            FN += np.sum(~pred & gt)      # globe missed
            TN += np.sum(~pred & ~gt)     # background correctly left out
        tpr = TP / (TP + FN)
        fpr = FP / (FP + TN)
        tprs.append(tpr)
        fprs.append(fpr)
        print(f"T={T:2d}  TPR={tpr:.3f}  FPR={fpr:.3f}  J={tpr - fpr:.3f}")

    # best operating point: Youden's J = TPR - FPR
    tprs, fprs = np.array(tprs), np.array(fprs)
    J = tprs - fprs
    best = int(np.argmax(J))
    print(f"\nBest threshold (Youden's J): T={THRESHOLDS[best]}  "
          f"TPR={tprs[best]:.3f}  FPR={fprs[best]:.3f}  J={J[best]:.3f}")

    # ROC plot
    plt.figure(figsize=(7, 6))
    plt.plot(fprs, tprs, "o-", ms=4, label="Colour (B - R threshold)")
    for T, x, y in zip(THRESHOLDS, fprs, tprs):
        if T % 10 == 0:
            plt.annotate(f"T={T}", (x, y), textcoords="offset points", xytext=(6, -10), fontsize=8)
    plt.plot(fprs[best], tprs[best], "r*", ms=15, label=f"best J (T={THRESHOLDS[best]})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8, label="random")
    plt.xlabel("False positive rate (background marked as globe)")
    plt.ylabel("True positive rate (globe found)")
    plt.title("ROC curve on the test set")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc.png", dpi=110)
    plt.show()


if __name__ == "__main__":
    main()
