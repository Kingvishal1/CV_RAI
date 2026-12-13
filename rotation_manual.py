"""
Task 3b: manual rotation-cycle estimate.

Plays the video with green crosshair lines through the centre and the current time
at the top. Skip through until a landmark on the AO crosses the vertical line, step
frame by frame to the exact crossing, and press M to log the time. No automatic
results are used, so this is an independent check for 3c.

Run:  python rotation_manual.py
Keys: SPACE = pause / play
      D / A = skip forward / back 10 s      L / J = skip forward / back 60 s
      . / , = one frame forward / back (pauses)
      M = mark the current time             Q = stop and print the cycles
"""
import cv2
import numpy as np

VIDEO = "Dataset_25/sun_long_1.mp4"
DISPLAY_WIDTH = 1100
SKIP_SHORT_S = 10
SKIP_LONG_S = 60

cap = cv2.VideoCapture(VIDEO)
ok, frame = cap.read()
if not ok:
    raise FileNotFoundError(f"Couldn't read video: {VIDEO}")
fps = cap.get(cv2.CAP_PROP_FPS)
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
delay = int(1000 / fps)

frame_idx = 1          # number of frames read so far; current frame = frame_idx - 1
paused = False
marks = []


def seek(target):
    """Jump to frame `target` (0-based) and read it so the display updates even when paused."""
    global frame, frame_idx
    target = int(min(max(target, 0), n_frames - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ok, f = cap.read()
    if ok:
        frame, frame_idx = f, target + 1


while True:
    if not paused:
        ok, f = cap.read()
        if not ok:
            break
        frame = f
        frame_idx += 1

    scale = DISPLAY_WIDTH / frame.shape[1]
    view = cv2.resize(frame, None, fx=scale, fy=scale)
    h, w = view.shape[:2]

    # Green crosshair through the centre
    cv2.line(view, (0, h // 2), (w, h // 2), (0, 255, 0), 1)
    cv2.line(view, (w // 2, 0), (w // 2, h), (0, 255, 0), 1)

    # Time and marks at the top
    t_sec = (frame_idx - 1) / fps
    status = "   PAUSED" if paused else ""
    text = f"t = {t_sec:.2f} s{status}   marks: {len(marks)}"
    cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
    cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Task 3b - SPACE pause, D/A 10s, L/J 60s, ./, frame, M mark, Q stop", view)
    key = cv2.waitKey(1 if paused else delay) & 0xFF
    cur = frame_idx - 1
    if key == ord(' '):
        paused = not paused
    elif key == ord('d'):
        seek(cur + SKIP_SHORT_S * fps)
    elif key == ord('a'):
        seek(cur - SKIP_SHORT_S * fps)
    elif key == ord('l'):
        seek(cur + SKIP_LONG_S * fps)
    elif key == ord('j'):
        seek(cur - SKIP_LONG_S * fps)
    elif key == ord('.'):
        paused = True
        seek(cur + 1)
    elif key == ord(','):
        paused = True
        seek(cur - 1)
    elif key == ord('m'):
        marks.append(t_sec)
        print(f"Mark {len(marks)}: t = {t_sec:.2f} s")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if marks:
    marks = np.sort(marks)
    print("\nMarked times (s):", np.round(marks, 2).tolist())
    if len(marks) > 1:
        cycles = np.diff(marks)
        print("Each rotation (s):", np.round(cycles, 2).tolist())
        print(f"Rotation period: {(marks[-1] - marks[0]) / len(cycles):.2f} s over {len(cycles)} rotations "
              f"(cycles vary by +/- {cycles.std():.2f} s)")
