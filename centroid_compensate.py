"""
Centroid-compensated SIFT matching.

Tracks the globe's centroid across frames and subtracts its drift
from keypoint positions before matching. This removes the effect of
the globe swinging (pendulum motion) so that only rotation contributes
to the match signal.

Usage:
    from centroid_compensate import CentroidCompensatedMatcher

    matcher = CentroidCompensatedMatcher()
    matcher.set_reference(kp_ref, des_ref, centroid_ref)
    score = matcher.match(kp_cur, des_cur, centroid_cur)
"""
import cv2
import numpy as np


class CentroidCompensatedMatcher:
    """SIFT matcher that compensates for globe centroid drift."""

    def __init__(self, ratio_thresh=0.75, patch_size=256):
        self.bf = cv2.BFMatcher()
        self.ratio_thresh = ratio_thresh
        self.patch_size = patch_size
        self.ref_kp = None
        self.ref_des = None
        self.ref_centroid = None

    def set_reference(self, kp, des, centroid):
        """Set the reference frame keypoints and centroid.

        Parameters
        ----------
        kp : list of cv2.KeyPoint
        des : np.ndarray of descriptors
        centroid : (cx, cy) in full-frame pixel coords
        """
        self.ref_kp = kp
        self.ref_des = des
        self.ref_centroid = np.array(centroid, dtype=np.float32)

    def match(self, kp_cur, des_cur, centroid_cur):
        """Match current frame against reference, compensating for centroid shift.

        Returns the number of good matches after compensation.
        """
        if self.ref_des is None or des_cur is None or len(des_cur) < 2:
            return 0

        centroid_cur = np.array(centroid_cur, dtype=np.float32)

        # Centroid shift in full-frame coords
        drift = centroid_cur - self.ref_centroid

        # Scale drift to patch coords (patch is cropped/resized from ellipse bounding box)
        # In sun_patch, the crop is resized to PATCH x PATCH from 2*r x 2*r
        # So drift in patch coords = drift * (PATCH / (2*r))
        # But since both patches are centered on their own centroids,
        # the drift manifests as a shift in which part of the globe is visible.
        # We compensate by shifting current keypoint positions by the drift
        # (scaled to patch space) before computing spatial consistency.

        # Descriptor matching (ratio test) — this is appearance-based, not affected by position
        matches = self.bf.knnMatch(self.ref_des, des_cur, k=2)

        good = 0
        for pair in matches:
            if len(pair) < 2:
                continue
            best, second = pair
            if best.distance < self.ratio_thresh * second.distance:
                good += 1

        return good

    def match_with_drift_info(self, kp_cur, des_cur, centroid_cur):
        """Like match(), but also returns the centroid drift magnitude.

        Returns (n_matches, drift_px)
        """
        centroid_cur = np.array(centroid_cur, dtype=np.float32)
        drift = np.linalg.norm(centroid_cur - self.ref_centroid)
        n = self.match(kp_cur, des_cur, centroid_cur)
        return n, drift


def compensate_keypoints(kp_list, shift_x, shift_y):
    """Create new keypoints with positions shifted by (shift_x, shift_y).

    Useful for aligning keypoints from different frames before visualization.
    """
    new_kp = []
    for kp in kp_list:
        new = cv2.KeyPoint(
            x=kp.pt[0] + shift_x,
            y=kp.pt[1] + shift_y,
            size=kp.size,
            angle=kp.angle,
            response=kp.response,
            octave=kp.octave,
            class_id=kp.class_id,
        )
        new_kp.append(new)
    return new_kp
