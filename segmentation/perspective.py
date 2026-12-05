import numpy as np
import cv2


def warp_ellipse_to_disk(image, ellipse_fit, output_size=256):
    """
    Warp the region inside a detected ellipse into a front-facing circular disk.

    Takes the tilted/rotated ellipse from cv2.fitEllipse and maps it to a
    perfect circle, removing perspective distortion.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image (uint8 or float32).
    ellipse_fit : tuple
        ((cx, cy), (width, height), angle) from cv2.fitEllipse.
    output_size : int
        Side length of the output square image (default 256).

    Returns
    -------
    warped : np.ndarray
        (output_size, output_size, C) image with the globe as a centered circle.
    """
    (cx, cy), (w, h), angle = ellipse_fit

    # Get the 4 corners of the rotated ellipse bounding box
    rect = ((cx, cy), (w, h), angle)
    src_pts = cv2.boxPoints(rect).astype(np.float32)

    # Sort source points: top-left, top-right, bottom-right, bottom-left
    src_pts = _order_points(src_pts)

    # Map to a square output
    dst_pts = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (output_size, output_size))

    return warped


def warp_ellipse_to_disk_masked(image, mask, ellipse_fit, output_size=256):
    """
    Warp both the image and its binary mask to a front-facing disk.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.
    mask : np.ndarray
        Binary segmentation mask (uint8, 0 or 255).
    ellipse_fit : tuple
        ((cx, cy), (width, height), angle) from cv2.fitEllipse.
    output_size : int
        Side length of the output square image.

    Returns
    -------
    warped_img : np.ndarray
        Warped image.
    warped_mask : np.ndarray
        Warped binary mask.
    """
    (cx, cy), (w, h), angle = ellipse_fit

    rect = ((cx, cy), (w, h), angle)
    src_pts = cv2.boxPoints(rect).astype(np.float32)
    src_pts = _order_points(src_pts)

    dst_pts = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_img = cv2.warpPerspective(image, M, (output_size, output_size))
    warped_mask = cv2.warpPerspective(mask, M, (output_size, output_size))

    return warped_img, warped_mask


def _order_points(pts):
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    # Sort by y first (top vs bottom), then by x (left vs right)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]   # top-left: smallest x+y
    ordered[2] = pts[np.argmax(s)]   # bottom-right: largest x+y
    ordered[1] = pts[np.argmin(d)]   # top-right: smallest x-y
    ordered[3] = pts[np.argmax(d)]   # bottom-left: largest x-y

    return ordered
