# Vision-Based Measurement of Helios for Drone Landing

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-contrib-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)
![Course](https://img.shields.io/badge/UCL-COMP0241-500778)

COMP0241 - Computer Vision and Sensing - Final Project, UCL.

Helios, the 9 m rotating model of the Sun in the Marshgate atrium (UCL East), is treated as an astronomical object (AO) and measured with cameras. The code:

1. segments the AO from the background and compares several methods
2. tracks its centre and measures how much it swings
3. estimates its distance with a stereo camera pair
4. estimates its rotation period and angular velocity, offline and in real time
5. measures its diameter, roundness and surface speed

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

| Path | What it is |
|---|---|
| `segmentation/segmentation.py` | All segmentation methods: B-R Ellipse, HSV Ellipse, Canny+Colour, HSV+RANSAC and **Adaptive HSV** (tries several saturation thresholds, fits an ellipse to each with RANSAC and keeps the best fit). Used by every other script. |
| `segmentation/evaluate.py` | Evaluates all methods on the labelled dataset (IoU, Dice, Youden's J, ROC) and saves the report figures and `evals/results.json`. |
| `segmentation/hsv_tuner.py` | Interactive sliders for tuning HSV, blur and morphology on one image. |
| `tracking/centre.py` | Finds the AO centre in each frame (ellipse centre) and measures the swing over time. |
| `stereo/depth.py` | Stereo calibration data, rectification, disparity and depth helpers. |
| `stereo/sun_measurement.py` | Stereo measurement of the distance to the AO's lowest point, its diameter, the 10-axis circularity and (with `--velocity`) the surface speed. |
| `stereo/capture.py` | Records synchronised stereo images or video from two USB cameras. |
| `rotation/manual.py` | Video player with a crosshair, for timing a landmark by hand (manual rotation period). |
| `rotation/auto.py` | Automatic rotation period (SIFT matches against a reference frame) and real-time angular velocity (SIFT + Kabsch). Also prints the processing time per frame. |
| `utils/extract_frame.py` | Saves a single frame from a video. |
| `evals/` | Saved evaluation results (`results.json`, `ransac_sweep.json`), ROC plots and `save_table.py` for making result tables. |
| `report_figures/` | Figures used in the report. |
| `main.py` | Quick demo comparing Adaptive HSV at different RANSAC iterations on one image. Uses the blue globe colour limits by default, or the sun limits with `--sun`. |

## How to run

Run everything from the repository root. Most scripts take their video path and settings from constants at the top of the file (`VIDEO`, `STEP`, `SHOW`, ...), so edit those to change the input. In any live window, press **Q** to stop.

### 1. Segmentation

```bash
python -m segmentation.evaluate               # all methods on Easy/Medium/Hard, saves figures/ and evals/results.json
python -m segmentation.evaluate --worst 5     # also show the 5 worst images per method
python -m segmentation.hsv_tuner Dataset_25/Easy/images/000002.png
python main.py                                # quick single-image demo (blue globe colour limits)
python main.py --sun                          # same demo with the sun (yellow/orange) colour limits
```

### 2. Centre and swing

```bash
python -m tracking.centre
```
Uses `Dataset_25/sunbottom.mp4` and every 20th frame, and saves `report_figures/sunbottom_centre.png` and `report_figures/sunbottom_swing.png`. Set `SHOW = False` to run faster.

### 3. Stereo distance, diameter and surface speed

```bash
python -m stereo.sun_measurement --left Dataset_25/stereo_up/video_left_000.mp4 --right Dataset_25/stereo_up/video_right_000.mp4 --step 60
python -m stereo.sun_measurement --left Dataset_25/stereo_up/video_left_000.mp4 --right Dataset_25/stereo_up/video_right_000.mp4 --velocity --step 30 --max-frames 3000
```
- `--step`: use every n-th frame pair
- `--gt-bottom`: laser distance in metres used for the error (default 21.181)
- `--velocity`: estimate angular velocity and surface speed instead of the distance

Figures are saved to the current folder.

### 4. Rotation period and angular velocity

```bash
python -m rotation.manual      # D / A = skip 10 s, M = mark a crossing, Q = stop and print the rotations
python -m rotation.auto        # automatic period + real-time angular velocity
```
The report uses `Dataset_25/dualperspectives/view1.mp4` (and `view2.mp4` for the comparison), so set `VIDEO` at the top of both files. For the timing results, use `STEP = 1` and `SHOW = False`.

**Example output.** A single frame of the live window from `rotation/auto.py` on `view1.mp4`, shown only as an example:

![Live window of rotation/auto.py](report_figures/rotation_auto_live.png)

- **Left:** the segmented AO, with the fitted ellipse in green.
- **Right:** the 256×256 crop used for SIFT, with the detected features in yellow (only inside the central circle).
- **Below the crop:** the number of matches with the reference frame, and live stats: video FPS, processing time per frame, time in the video, the current angular velocity and the rotation period it implies.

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
