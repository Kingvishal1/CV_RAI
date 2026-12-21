"""Extract a single frame from a video file.

Usage: python extract_frame.py <video_path> [frame_number]

Example:
    python extract_frame.py videos/landing.mp4 1000
    python extract_frame.py videos/landing.mp4        # defaults to frame 1000
"""
import sys
import os
import cv2

video_path = sys.argv[1]
frame_num = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

cap = cv2.VideoCapture(video_path)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Video: {video_path}")
print(f"Total frames: {total}, FPS: {fps:.1f}, Duration: {total/fps:.1f}s")

if frame_num >= total:
    print(f"Frame {frame_num} out of range, using last frame ({total - 1})")
    frame_num = total - 1

cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
ret, frame = cap.read()
cap.release()

if not ret:
    print("Failed to read frame")
    sys.exit(1)

base = os.path.splitext(os.path.basename(video_path))[0]
out_path = f"frames/{base}_f{frame_num}.png"
os.makedirs("frames", exist_ok=True)
cv2.imwrite(out_path, frame)
print(f"Saved {out_path} ({frame.shape[1]}x{frame.shape[0]})")
