# Vision-Based Measurement of Helios for Drone Landing

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-contrib-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)
![Course](https://img.shields.io/badge/UCL-COMP0241-500778)

COMP0241 - Computer Vision and Sensing - Final Project, UCL.

Helios, the rotating model of the Sun in the Marshgate atrium (UCL East), is treated as an astronomical object (AO) and measured with cameras to help plan a drone landing on it. The code follows the four tasks of the project brief:

| Task | Goal | Main scripts |
|---|---|---|
| **1. Extract the AO** (30%) | Segment the AO as a binary mask, combine methods, evaluate with ROC curves and tune parameters | `segmentation/` |
| **2. Centre and height** (25%) | Find the AO centre, measure its swing, and estimate the height of its lowest point | `tracking/centre.py`, `stereo/sun_measurement.py` |
| **3. Rotation cycle** (35%) | Manual, automatic, fast and real-time rotation estimates, and a two-view comparison | `rotation/` |
| **4. Landing speed** (10%) | Diameter, radius consistency and surface speed against latitude | `stereo/sun_measurement.py` |

## Setup

Python 3.10+ is recommended.

```bash
git clone https://github.com/Kingvishal1/CV_RAI.git
cd CV_RAI
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

`opencv-contrib-python` is needed for SIFT.

## Dataset

The dataset is not stored in the repository. Download it from: **[Dataset_25 (OneDrive)](https://liveuclac-my.sharepoint.com/:u:/g/personal/ucab434_ucl_ac_uk/IQBwzQeAlZpeR4KCG_75YeZAAXEuIySIGbxrW-sBgkp9rzs?e=sfSlEl)**

Unzip it into the repository root so it looks like this:

```
Dataset_25/
├── Easy/  Medium/  Hard/        # labelled images (images/) and ground-truth masks (masks/)
├── sunbottom.mp4                # AO filmed from directly below (centre + swing)
├── stereo_up/
│   ├── video_left_000.mp4       # stereo pair (distance, diameter, surface speed)
│   └── video_right_000.mp4
├── dualperspectives/
│   ├── view1.mp4                # two synchronised 2550 s views (rotation, used in the report)
│   └── view2.mp4
├── sun_long_1.mp4               # earlier long rotation recordings (default in rotation/auto.py and rotation/manual.py)
├── sun_long_2.mp4
├── sun1.mp4                     # short side-view clips for testing segmentation
└── sun2.mp4
```

## Repository structure

| Path | Task | What it is |
|---|---|---|
| `segmentation/segmentation.py` | 1 | All segmentation methods: B-R Ellipse, HSV Ellipse, Canny+Colour, HSV+RANSAC and **Adaptive HSV** (tries several saturation thresholds, fits an ellipse to each with RANSAC and keeps the best fit). Used by every other script. |
| `segmentation/evaluate.py` | 1 | Evaluates all methods on the labelled dataset (IoU, Dice, Youden's J, ROC) and saves the figures and `evals/results.json`. |
| `segmentation/hsv_tuner.py` | 1 | Interactive sliders for tuning HSV, blur and morphology on one image. |
| `main.py` | 1 | Quick demo comparing Adaptive HSV at different RANSAC iterations on one image. Uses the blue globe colour limits by default, or the sun limits with `--sun`. |
| `tracking/centre.py` | 2a, 2b | Finds the AO centre in each frame (ellipse centre) and measures the swing over time. |
| `stereo/depth.py` | 2c, 4 | Stereo calibration data, rectification, disparity and depth helpers. |
| `stereo/sun_measurement.py` | 2c, 4a, 4b | Stereo distance to the AO's lowest point, diameter, 10-axis circularity and (with `--velocity`) surface speed. |
| `stereo/capture.py` | data | Records synchronised stereo images or video from two USB cameras. |
| `rotation/manual.py` | 3b | Video player with a crosshair, for timing a landmark by hand. |
| `rotation/auto.py` | 3a, 3c–3f | Automatic rotation period (SIFT matches against a reference frame), per-frame timing, and real-time angular velocity (SIFT + Kabsch). |
| `utils/extract_frame.py` | – | Saves a single frame from a video. |
| `evals/` | 1 | Saved evaluation results (`results.json`, `ransac_sweep.json`), ROC plots and `save_table.py` for making result tables. |
| `report_figures/`, `figures/` | – | Figures used in the report and README. |

## How to run

Run everything from the repository root. Most scripts take their video path and settings from constants at the top of the file (`VIDEO`, `STEP`, `SHOW`, ...), so edit those to change the input. In any live window, press **Q** to stop.

### Task 1: Extract the AO from images

- **1a. Two or more methods:** B-R Ellipse (colour), HSV Ellipse (colour) and Canny+Colour (edges), all in `segmentation/segmentation.py`.
- **1b. Combined method:** Adaptive HSV joins HSV colour thresholding with a RANSAC ellipse fit (geometry) and picks the saturation threshold per image.
- **1c. ROC curves:** each method sweeps one threshold (blueness for B-R and Canny, saturation for HSV) over the Easy, Medium and Hard test sets.
- **1d. Parameter search:** a grid over RANSAC iterations and inlier distance for Adaptive HSV. The saved results are in `evals/ransac_sweep.json` and `evals/ransac_sweep.png`.

```bash
python -m segmentation.evaluate               # 1a-1c: all methods, ROC curves, metrics -> figures/ and evals/results.json
python -m segmentation.evaluate --worst 5     # also show the 5 worst images per method
python -m segmentation.hsv_tuner Dataset_25/Easy/images/000016.png   # tune HSV limits by hand on one image
python main.py                                # single-image demo (blue globe colour limits)
python main.py --sun                          # same demo with the sun (yellow/orange) colour limits
```

### Task 2: Centre point and height

- **2a. Geometric centre:** the centre of the Adaptive HSV ellipse in each frame.
- **2b. Swing over time:** the centre is tracked through `sunbottom.mp4` with a static camera, and its displacement from the mean is plotted.
- **2c. Height:** a calibrated stereo pair gives the distance to the AO's lowest point, checked against a laser measurement (`--gt-bottom`).

```bash
python -m tracking.centre                     # 2a + 2b -> report_figures/sunbottom_centre.png, sunbottom_swing.png
python -m stereo.sun_measurement --left Dataset_25/stereo_up/video_left_000.mp4 --right Dataset_25/stereo_up/video_right_000.mp4 --step 60   # 2c
```
`tracking/centre.py` uses every 20th frame. Set `SHOW = False` to run faster.

### Task 3: Rotation cycle

- **3a. Method:** SIFT features on a crop of the AO. Matching every frame with a reference frame gives one peak per rotation (period). Matching each frame with the one from 10 s earlier and fitting a 3D rotation (Kabsch) gives the angular velocity.
- **3b. Manual estimate:** time a landmark crossing the crosshair by hand.
- **3c. Automatic estimate:** peaks in the match count give each rotation length.
- **3d. Faster than the video:** `rotation/auto.py` prints `FPS: x / Processing time: y` for every frame and a timing summary at the end. Use `STEP = 1` and `SHOW = False`.
- **3e. Real-time angular velocity:** uses only the current and past frames, so it gives a value for every frame.
- **3f. Two views:** run `rotation/auto.py` on `view1.mp4` and then `view2.mp4` (the two synchronised cameras) and compare.

```bash
python -m rotation.manual      # 3b: D / A = skip 10 s, M = mark a crossing, Q = stop and print the rotations
python -m rotation.auto        # 3c-3e (3f: run once per view)
```
The report uses `Dataset_25/dualperspectives/view1.mp4` (and `view2.mp4` for 3f), so set `VIDEO` at the top of both files.

**Example output.** A single frame of the live window from `rotation/auto.py`, shown only as an example:

![Live window of rotation/auto.py](figures/rotation_auto.png)

- **Left:** the segmented AO, with the fitted ellipse in green.
- **Right:** the 256×256 crop used for SIFT, with the detected features in yellow (only inside the central circle).
- **Below the crop:** the number of matches with the reference frame, and live stats: video FPS, processing time per frame, time in the video, the current angular velocity and the rotation period it implies.

### Task 4: Landing speed

- **4a. Diameter and radius consistency:** the stereo distance and the ellipse size give the diameter, and 10 diameters at 18° steps give a circularity score.
- **4b. Surface linear velocity:** angular velocity from SIFT + Kabsch on the stereo video, then v(φ) = ωR cos φ at different latitudes.

```bash
python -m stereo.sun_measurement --left Dataset_25/stereo_up/video_left_000.mp4 --right Dataset_25/stereo_up/video_right_000.mp4 --step 60                                  # 4a
python -m stereo.sun_measurement --left Dataset_25/stereo_up/video_left_000.mp4 --right Dataset_25/stereo_up/video_right_000.mp4 --velocity --step 30 --max-frames 3000   # 4b
```
- `--step`: use every n-th frame pair
- `--gt-bottom`: laser distance in metres used for the error (default 21.181)
- `--velocity`: estimate angular velocity and surface speed instead of the distance and diameter

Figures are saved to the current folder.

### Other tools

```bash
python -m stereo.capture                                   # record stereo pairs (S = save pair, R = record, Q = quit)
python utils/extract_frame.py Dataset_25/sunbottom.mp4 1000
python evals/save_table.py evals/results.json
```

## Authors

| Name | Email |
|---|---|
| Affan Mohammed | ucab434@ucl.ac.uk |
| Raunak Bhatia | ucabrb5@ucl.ac.uk |
| Vishal Ramaprabhu | ucabvr1@ucl.ac.uk |
