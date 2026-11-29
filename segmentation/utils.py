import numpy as np
import cv2

def hough_circle_mask(blurred, scale=0.25, canny_high=100, acc_thresh=50):
    """Find the strongest circle with Hough and return it as a filled 0/1 mask."""
    g = (blurred * 255).astype(np.uint8)
    small = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mn = min(small.shape)

    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.5, minDist=mn * 0.2,
                               param1=canny_high,   # Canny high threshold
                               param2=acc_thresh,   # accumulator threshold (lower = more circles)
                               minRadius=int(0.05 * mn), maxRadius=int(0.9 * mn))

    mask = np.zeros(g.shape, np.uint8)
    if circles is not None:
        x, y, r = circles[0][0]  # strongest circle
        cv2.circle(mask, (int(x / scale), int(y / scale)), int(r / scale), 1, -1)
    return mask