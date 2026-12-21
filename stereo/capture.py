"""
Capture synchronized stereo pairs and video from two USB cameras.

Run:  python stereo_capture.py
Keys: S = save image pair,  R = start/stop recording video,  Q = quit

Adjust CAM_LEFT and CAM_RIGHT indices for your setup.
"""
import cv2
import sys
import os

CAM_LEFT = 0
CAM_RIGHT = 1
WIDTH, HEIGHT = 640, 480
OUT_DIR = "stereo_frames"

# --- Detect available cameras ---
print("Detecting cameras...")
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  Camera {i}: {w}x{h}")
        cap.release()

cap_left = cv2.VideoCapture(CAM_LEFT)
cap_right = cv2.VideoCapture(CAM_RIGHT)

cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap_left.isOpened() or not cap_right.isOpened():
    print(f"Failed to open cameras {CAM_LEFT} and/or {CAM_RIGHT}")
    sys.exit(1)

os.makedirs(OUT_DIR, exist_ok=True)
pair_idx = 0
video_idx = 0
recording = False
writer_left = None
writer_right = None
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps_out = 30.0

print(f"\nCapturing from cameras {CAM_LEFT} (left) and {CAM_RIGHT} (right)")
print("Press S to save image pair, R to start/stop video recording, Q to quit\n")

while True:
    ok_l, left = cap_left.read()
    ok_r, right = cap_right.read()
    if not ok_l or not ok_r:
        print("Failed to read from cameras")
        break

    # Write frames if recording
    if recording and writer_left is not None:
        writer_left.write(left)
        writer_right.write(right)

    # Show side by side
    combined = cv2.hconcat([left, right])
    cv2.putText(combined, "LEFT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(combined, "RIGHT", (WIDTH + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    if recording:
        cv2.putText(combined, "REC", (WIDTH - 60, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.circle(combined, (WIDTH - 70, 25), 8, (0, 0, 255), -1)
    cv2.imshow("Stereo — S save, R record, Q quit", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        left_path = os.path.join(OUT_DIR, f"left_{pair_idx:03d}.png")
        right_path = os.path.join(OUT_DIR, f"right_{pair_idx:03d}.png")
        cv2.imwrite(left_path, left)
        cv2.imwrite(right_path, right)
        print(f"Saved pair {pair_idx}: {left_path}, {right_path}")
        pair_idx += 1
    elif key == ord('r'):
        if not recording:
            left_vid = os.path.join(OUT_DIR, f"video_left_{video_idx:03d}.mp4")
            right_vid = os.path.join(OUT_DIR, f"video_right_{video_idx:03d}.mp4")
            writer_left = cv2.VideoWriter(left_vid, fourcc, fps_out, (WIDTH, HEIGHT))
            writer_right = cv2.VideoWriter(right_vid, fourcc, fps_out, (WIDTH, HEIGHT))
            recording = True
            print(f"Recording started: {left_vid}, {right_vid}")
        else:
            recording = False
            writer_left.release()
            writer_right.release()
            writer_left = None
            writer_right = None
            print(f"Recording stopped (video {video_idx})")
            video_idx += 1
    elif key == ord('q'):
        break

if recording and writer_left is not None:
    writer_left.release()
    writer_right.release()
    print(f"Recording stopped (video {video_idx})")

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()
print(f"\n{pair_idx} pairs, {video_idx + (1 if recording else 0)} videos saved to {OUT_DIR}/")
