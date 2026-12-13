# CV_RAI
Computer Vision Final Project 

## Task 2A and 2B: AO centroid tracking

This entry point uses the team's adaptive HSV segmenter and Sun profile for
every frame from either input. It measures the binary mask with image moments.

```bash
# Watch the centroid and automatic HSV outline on the longer studio recording.
python task2_centroid.py --video "/path/to/video_left_000_1.mp4" --out task2_long_left

# Optional USB Arducam input.
python task2_centroid.py --camera 0 --out task2_camera
```

Use a new output directory for each run. Press **Q** or **Esc** in the preview,
or use `--no-preview` for a headless run and stop it with **Ctrl+C**.
The CSV records raw centroids, displacement from the first valid centroid and
missing detections as NaN. The plot shows horizontal and vertical displacement
and the 2D trajectory. The summary includes peak-to-peak displacement and a
dominant period when the data supports one. Live times use the host monotonic
clock at frame receipt. Recorded-video times use frame index divided by the
file's FPS, so use a constant-frame-rate clip for accurate timing. To monitor
camera motion, optionally pass `--background-roi X0 Y0 X1 Y1` for a textured
stationary patch clear of the object. The Drive file only needs to be readable
through its local path.
