"""
Task 3b: manual rotation-cycle estimate.

Plays the video with green crosshair lines through the centre and the current time
at the top. Pause when a landmark on the AO crosses the line and write the time down.

Run:  python rotation_manual.py
Keys: SPACE = pause / play,  F = jump to next peak (-5s),  Q = stop
"""
import cv2

VIDEO = "suntest1234.mp4"
DISPLAY_WIDTH = 1100

# Peak times from automatic detection — F jumps to 5s before each one (paused)
PEAK_TIMES = [58.82, 509.35, 948.61, 1401.64, 1792.10, 2290.18, 2695.65]
LEAD_TIME = 0  # seconds before peak to jump to

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps)

paused = False
frame_idx = 0
frame = None
peak_idx = 0  # which peak to jump to next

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
    t_sec = frame_idx / fps
    status = "   PAUSED" if paused else ""
    peak_info = f"   [next F -> peak {peak_idx}/{len(PEAK_TIMES)}]" if peak_idx < len(PEAK_TIMES) else "   [no more peaks]"
    text = f"t = {t_sec:.2f} s{status}{peak_info}"
    cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
    cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Task 3b - SPACE pause, F next peak, Q stop", view)
    key = cv2.waitKey(delay) & 0xFF
    if key == ord(' '):
        paused = not paused
    elif key == ord('f'):
        if peak_idx < len(PEAK_TIMES):
            target = max(0, PEAK_TIMES[peak_idx] - LEAD_TIME)
            frame_idx = int(target * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            paused = True
            print(f"Jumped to t = {target:.2f} s (5s before peak at {PEAK_TIMES[peak_idx]:.2f} s)")
            peak_idx += 1
        else:
            print("No more peaks")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
