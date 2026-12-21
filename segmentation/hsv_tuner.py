"""
Interactive HSV + Gaussian Blur + Sobel tuner with OpenCV trackbars.
Adjust sliders in real time to find optimal parameters, then copy them to main.py.

Controls:
  - 6 HSV sliders (H/S/V lower and upper)
  - Blur kernel size and sigma
  - Sobel kernel size
  - Morph kernel size
  - Press 'q' to quit and print final values
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import segmentation.segmentation as seg


def nothing(x):
    pass


def main(image_path="Dataset_25/Easy/images/000002.png"):
    img, _ = seg.load_image(image_path)

    if img.dtype != np.uint8:
        img_uint8 = (img * 255).astype(np.uint8)
    else:
        img_uint8 = img.copy()

    cv2.namedWindow("HSV Tuner", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("HSV Tuner", 1200, 600)

    # HSV sliders
    cv2.createTrackbar("H Lower", "HSV Tuner", 50, 180, nothing)
    cv2.createTrackbar("H Upper", "HSV Tuner", 140, 180, nothing)
    cv2.createTrackbar("S Lower", "HSV Tuner", 50, 255, nothing)
    cv2.createTrackbar("S Upper", "HSV Tuner", 255, 255, nothing)
    cv2.createTrackbar("V Lower", "HSV Tuner", 0, 255, nothing)
    cv2.createTrackbar("V Upper", "HSV Tuner", 255, 255, nothing)

    # Blur sliders (kernel size as half-size, actual = 2*val+1)
    cv2.createTrackbar("Blur K", "HSV Tuner", 2, 15, nothing)
    cv2.createTrackbar("Blur Sigma", "HSV Tuner", 10, 100, nothing)

    # Sobel ksize (0=1, 1=3, 2=5, 3=7)
    cv2.createTrackbar("Sobel K", "HSV Tuner", 1, 3, nothing)

    # Morph kernel size
    cv2.createTrackbar("Morph K", "HSV Tuner", 3, 15, nothing)

    while True:
        h_lo = cv2.getTrackbarPos("H Lower", "HSV Tuner")
        h_hi = cv2.getTrackbarPos("H Upper", "HSV Tuner")
        s_lo = cv2.getTrackbarPos("S Lower", "HSV Tuner")
        s_hi = cv2.getTrackbarPos("S Upper", "HSV Tuner")
        v_lo = cv2.getTrackbarPos("V Lower", "HSV Tuner")
        v_hi = cv2.getTrackbarPos("V Upper", "HSV Tuner")

        blur_half = cv2.getTrackbarPos("Blur K", "HSV Tuner")
        blur_k = blur_half * 2 + 1  # ensure odd
        blur_sigma = cv2.getTrackbarPos("Blur Sigma", "HSV Tuner") / 10.0

        sobel_idx = cv2.getTrackbarPos("Sobel K", "HSV Tuner")
        sobel_k = [1, 3, 5, 7][sobel_idx]

        morph_half = cv2.getTrackbarPos("Morph K", "HSV Tuner")
        morph_k = max(morph_half * 2 + 1, 3)

        # Step 1: Gaussian blur
        blurred = cv2.GaussianBlur(img_uint8, (blur_k, blur_k), blur_sigma)

        # Step 2: HSV thresholding
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lower = np.array([h_lo, s_lo, v_lo], dtype=np.uint8)
        upper = np.array([h_hi, s_hi, v_hi], dtype=np.uint8)
        color_mask = cv2.inRange(hsv, lower, upper)

        # Step 3: Sobel edges inside HSV mask only
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        masked_gray = cv2.bitwise_and(gray, gray, mask=color_mask)
        sobel_x = cv2.Sobel(masked_gray, cv2.CV_32F, 1, 0, ksize=sobel_k)
        sobel_y = cv2.Sobel(masked_gray, cv2.CV_32F, 0, 1, ksize=sobel_k)
        edges = cv2.magnitude(sobel_x, sobel_y)
        edges = np.clip(edges / max(edges.max(), 1) * 255, 0, 255).astype(np.uint8)
        _, edge_mask = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Combine: HSV mask + edges within it
        combined = cv2.bitwise_or(color_mask, edge_mask)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

        # Build display: original | blurred | edges | HSV mask | final
        h, w = img_uint8.shape[:2]
        edge_bgr = cv2.cvtColor(edge_mask, cv2.COLOR_GRAY2BGR)
        color_bgr = cv2.cvtColor(color_mask, cv2.COLOR_GRAY2BGR)
        final_bgr = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)

        # Overlay mask on original
        overlay = img_uint8.copy()
        overlay[combined == 0] = overlay[combined == 0] // 3

        top_row = np.hstack([img_uint8, blurred, edge_bgr])
        bot_row = np.hstack([color_bgr, final_bgr, overlay])
        display = np.vstack([top_row, bot_row])

        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        labels = ["Original", "Blurred", "Sobel Edges",
                   "HSV Mask", "Final Mask", "Overlay"]
        for i, label in enumerate(labels):
            col = (i % 3) * w + 10
            row = (i // 3) * h + 30
            cv2.putText(display, label, (col, row), font, 0.8, (0, 255, 0), 2)

        cv2.imshow("HSV Tuner", display)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            print("\n=== Final Parameters ===")
            print(f"'hsv_lower': ({h_lo}, {s_lo}, {v_lo}),")
            print(f"'hsv_upper': ({h_hi}, {s_hi}, {v_hi}),")
            print(f"'blur_ksize': {blur_k}, 'blur_sigma': {blur_sigma},")
            print(f"'sobel_ksize': {sobel_k},")
            print(f"'morph_ksize': {morph_k},")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "Dataset_25/Easy/images/000002.png"
    main(path)
