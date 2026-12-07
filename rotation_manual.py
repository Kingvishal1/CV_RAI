"""
Task 3b: manual rotation-cycle estimate.

Plays the video with green crosshair lines through the centre and the current time
at the top. Pause when a landmark on the AO crosses the line and write the time down.

Run:  python rotation_manual.py
Keys: SPACE = pause / play,  Q = stop
"""
import cv2

VIDEO = "Dataset_25/sun1.mp4"
DISPLAY_WIDTH = 1100

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps)

paused = False
frame_idx = 0
frame = None

while True:
    if not paused or frame is None:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

    scale = DISPLAY_WIDTH / frame.shape[1]
    view = cv2.resize(frame, None, fx=scale, fy=scale)
    h, w = view.shape[:2]

    # Green crosshair through the centre
    cv2.line(view, (0, h // 2), (w, h // 2), (0, 255, 0), 1)
    cv2.line(view, (w // 2, 0), (w // 2, h), (0, 255, 0), 1)

    # Time at the top
    text = f"t = {frame_idx / fps:.2f} s" + ("   PAUSED" if paused else "")
    cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    cv2.imshow("Task 3b - SPACE pause, Q stop", view)
    key = cv2.waitKey(delay) & 0xFF
    if key == ord(' '):
        paused = not paused
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
