import numpy as np
import cv2

def color_ellipse_mask(img, hue=(90, 135), s_min=40, v_min=40, close_ksize=31):
    """
    Method A (colour): threshold blue in HSV, clean up with morphology, keep the
    blob that is most ellipse-shaped, and return its fitted ellipse as a filled 0/1 mask.
    img: BGR image, float [0,1] or uint8.
    """
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)

    # 1. colour threshold in HSV (s_min is the key parameter: higher = stricter)
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (hue[0], s_min, v_min), (hue[1], 255, 255))

    # 2. morphology: open removes specks, close joins the ocean across white clouds
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize)))

    # 3. pick the blob that looks most like an ellipse (not just the biggest)
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best, best_score = None, 0
    for c in contours:
        area = cv2.contourArea(c)
        if len(c) < 5 or area < 500:
            continue
        ellipse = cv2.fitEllipse(cv2.convexHull(c))
        score = _ellipse_fit_iou(c, ellipse) ** 4 * np.sqrt(area)  # shape matters most, size breaks ties
        if score > best_score:
            best, best_score = ellipse, score

    # 4. output the fitted ellipse, filled (also covers occluded parts)
    mask = np.zeros(img.shape[:2], np.uint8)
    if best is not None:
        cv2.ellipse(mask, best, 1, -1)
    return mask


def _ellipse_fit_iou(contour, ellipse):
    """How well a blob matches its fitted ellipse: IoU of the two filled shapes (1 = perfect)."""
    x, y, w, h = cv2.boundingRect(contour)
    pad = int(max(ellipse[1])) + 5
    blob = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    ell = blob.copy()
    cv2.drawContours(blob, [contour - [x - pad, y - pad]], -1, 1, -1)
    (cx, cy), axes, angle = ellipse
    cv2.ellipse(ell, ((cx - x + pad, cy - y + pad), axes, angle), 1, -1)
    union = np.logical_or(blob, ell).sum()
    return np.logical_and(blob, ell).sum() / union if union else 0.0