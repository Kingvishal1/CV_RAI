# 🌍 Computer Vision for Rotational Motion Analysis and 3D Measurement

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![SIFT](https://img.shields.io/badge/SIFT-feature%20matching-6A1B9A)
![Stereo Vision](https://img.shields.io/badge/Stereo%20Vision-3D%20measurement-F57C00)

This project investigates how computer vision and camera-based sensing can be used to analyse a suspended, rotating model of **Gaia**, referred to in the project specification as the **Astronomical Object (AO)**, at UCL Marshgate. Developed for the **COMP0241 Computer Vision Final Group Project**, the system combines robust image segmentation, geometric centre tracking, rotation estimation and calibrated stereo reconstruction. The course scenario motivates these measurements as inputs to hypothetical future drone-landing planning; the project does not implement or execute a drone landing.

Instead of relying on a single appearance-based measurement, the project combines **colour and geometric segmentation**, temporal analysis of the object's centre, **SIFT-based rotation tracking**, and **stereo depth estimation** to characterise the object's position, movement, dimensions and surface velocity. The algorithms are organised into four tasks, progressing from binary image masks to physical measurements relevant to landing-speed estimation.

## ⚡ How It Works (TL;DR)

**RGB images and video** → colour/edge segmentation and RANSAC ellipse fitting → **centre and swing estimation** → SIFT feature matching and rotation analysis → **calibrated stereo reconstruction** → diameter, radius consistency and latitude-dependent surface velocity.

## ⚙️ Tech Stack

**Computer vision:** OpenCV · HSV colour space · Canny edge detection · RANSAC · SIFT · StereoSGBM  
**Geometry and signal processing:** NumPy · SciPy · FFT · Kabsch rotation estimation · stereo triangulation  
**Data and experiments:** Matplotlib · JSON evaluation results · RGB cameras · stereo image/video pairs

## 🧩 Design & Implementation

### 1. 🎨 Robust AO Extraction (Task 1)

`segmentation/segmentation.py` implements the segmentation methods through a shared `Segmenter` interface and the `SEGMENTERS` registry. The objective is to isolate the AO from the background as a binary mask while accounting for variation in illumination, texture and background clutter.

| Method | Responsibility |
|---|---|
| **B–R ellipse** | Colour-difference segmentation and ellipse fitting |
| **Canny colour** | Edge-based segmentation with colour information |
| **HSV ellipse** | HSV thresholding combined with geometric fitting |
| **Adaptive HSV** | Coarse-to-fine saturation threshold selection using ellipse inlier ratios |

RANSAC estimates an ellipse from sampled contour points and rejects inconsistent observations. The adaptive HSV method searches candidate saturation thresholds and selects the ellipse with the strongest inlier support. The final ellipse is filled to produce the segmentation mask.

`generate_task1_figures.py` evaluates methods against ground-truth masks across Easy, Medium and Hard subsets, sweeps thresholds, and generates ROC curves, IoU comparisons, pipeline visualisations and best/worst examples. The saved `evals/` files also preserve broader method comparisons and a RANSAC parameter sweep.

The evaluation uses true-positive rate (TPR), false-positive rate (FPR), Youden's J, intersection over union (IoU) and Dice score:

$$J = TPR-FPR, \qquad IoU = \frac{TP}{TP+FP+FN}$$

$$Dice = \frac{2TP}{2TP+FP+FN}$$

### 2. 🎯 Geometric Centre, Swing and Height (Task 2)

`centre_tracking.py` segments the object in successive video frames and extracts the fitted ellipse centre $(c_x,c_y)$. The centre provides an image-space estimate of the projection of the object's rotation axis.

- **2a — Centre estimation:** extract the fitted ellipse centre and visualise it on the original image.
- **2b — Swing analysis:** compute horizontal and vertical displacements from the mean centre, maximum displacement and the centre trajectory. Estimate the dominant swing period using a windowed FFT of horizontal displacement.
- **2c — Height estimation:** `sun_distance.py` rectifies the stereo images, segments the Sun model in both views and estimates its centre depth from the horizontal disparity between the fitted ellipse centres. The estimated sphere radius is subtracted from the centre depth to obtain the camera-relative bottom-distance estimate.

For centre observations $\mathbf{c}_i$, the displacement magnitude is

$$d_i=\lVert \mathbf{c}_i-\bar{\mathbf{c}}\rVert_2.$$

The centre-tracking script uses a configured 9 m reference diameter to convert pixel displacements into approximate physical distances. This scale is an assumption, not an independently measured diameter result.

**Stereo-based height estimation (Task 2c).** The implementation in `bottom_distance()` computes

$$d_c=x_L-x_R, \qquad Z=\frac{fB}{d_c},$$

where $x_L$ and $x_R$ are the rectified ellipse centre coordinates, $f=P_1[0,0]$ is the rectified focal length in pixels, and $B=\lVert\mathbf{T}\rVert$ is the calibrated stereo baseline. Pairs with missing ellipses or non-positive centre disparity are rejected.

Using the full fitted ellipse axis lengths $a_L,b_L,a_R,b_R$ in pixels, the mean projected radius and estimated physical radius are

$$r_{\mathrm{px}}=\frac{a_L+b_L+a_R+b_R}{8}, \qquad R=Z\sin\left(\tan^{-1}\left(\frac{r_{\mathrm{px}}}{f}\right)\right).$$

The bottom-distance estimate is then

$$D_{\mathrm{bottom}}=Z-R.$$

The calibration translation is expressed in millimetres, so $Z$, $R$ and $D_{\mathrm{bottom}}$ are initially in millimetres and converted to metres for reporting. Across valid sampled stereo pairs, the script reports the median, mean and standard deviation of the bottom distance and compares it against a configurable reference (`--gt-bottom`, default 21.181 m), including mean absolute error and percentage error.

**Geometric assumption:** $Z-R$ is a camera-relative depth estimate under the spherical model, not automatically the vertical height above the ground. For an upward-looking rig aligned with the vertical, ground clearance is approximately $H=h_{\mathrm{cam}}+D_{\mathrm{bottom}}$, where $h_{\mathrm{cam}}$ is the camera height above the ground. This conversion is not implemented explicitly in the script; other camera orientations require a camera-to-ground coordinate transformation. The reference value is the script's configured comparison distance, not evidence by itself of independent sensor validation.

### 3. 🔄 Rotation Cycle and Angular Velocity (Task 3)

`rotation_manual.py` provides an independent manual estimate by recording timestamps when a visible landmark crosses a reference line. `rotation_auto.py` uses SIFT descriptors extracted from a normalised globe patch to track recurring appearance and estimate angular motion.

| Subtask | Approach |
|---|---|
| **3a** | SIFT-based feature correspondence and geometric rotation estimation |
| **3b** | Manual timestamping of landmark crossings |
| **3c** | Reference-frame match-count peaks and intervals between peaks |
| **3d** | Per-frame timing, processing FPS and comparison against video frame interval |
| **3e** | Angular velocity from current and past observations using spherical projection and Kabsch alignment |
| **3f** | Compare estimates across synchronised viewpoints; run the estimator separately on each view |

The automatic pipeline selects a reference frame, extracts local features, matches descriptors and identifies recurring peaks in match count. The interval between successive peaks estimates the rotation period. For incremental motion, matched points are mapped onto a sphere and aligned using singular value decomposition.

$$\omega = \frac{\Delta\theta}{\Delta t}, \qquad T=\frac{2\pi}{|\omega|}$$

Here $\omega$ is expressed in radians per second and $T$ in seconds. The scripts also report angular velocity in degrees per second.

**Methodological note:** the incremental angular-velocity estimator uses current and past frames, while the full-video peak analysis is an offline estimate. Timing instrumentation is provided, but real-time performance and cross-view synchronisation must be established from actual recordings and hardware measurements; the uploaded branch does not contain a dedicated synchronisation script.

### 4. 📐 Stereo Geometry, Diameter and Surface Velocity (Task 4)

`stereo_capture.py` records stereo image pairs and videos from two cameras. `stereo_depth.py` contains camera intrinsics, distortion coefficients and relative extrinsics, rectifies stereo pairs, computes disparity with StereoSGBM and reprojects pixels into 3D.

For rectified focal length $f$, baseline $B$ and disparity $d$, depth is

$$Z=\frac{fB}{d}.$$

`sun_distance.py` extends the pipeline to estimate centre depth, distance to the globe bottom, diameter from projected ellipse axes, and radius consistency using contour measurements along ten axes. A robust 3D sphere fit provides an additional diameter estimate from reconstructed points.

For Task 4b, the script combines the measured radius with SIFT/Kabsch angular-velocity estimation. Assuming rotation around the vertical axis, surface speed at latitude $\phi$ is

$$v(\phi)=|\omega|R\cos\phi.$$

The equator has the greatest tangential speed, while the rotational contribution approaches zero at the poles. This is a surface-motion estimate relevant to matching the landing site's velocity, rather than a complete drone trajectory or flight controller.

### 5. 📊 Evaluation and Research Experiments

`evals/` contains saved ROC plots, numerical results, HSV comparisons and RANSAC sweep outputs. `report_figures/` contains rotation match-count and angular-velocity plots. The centre-tracking and stereo scripts generate additional plots when run on the appropriate recordings.

## 📁 Repository Guide

```text
CV_RAI/
├── README.md                          # Main project documentation
├── COMP0241_Final Project_26.pdf      # Project specification
├── requirements.txt                   # Python dependencies
├── segmentation/
│   └── segmentation.py               # Segmentation and RANSAC ellipse fitting
├── generate_task1_figures.py          # Task 1 evaluation and visualisations
├── centre_tracking.py                 # Task 2a/2b centre and swing analysis
├── track_centroid.py                  # Configurable video centroid tracking
├── rotation_manual.py                 # Task 3 manual rotation measurement
├── rotation_auto.py                   # Task 3 automatic rotation and timing
├── stereo_capture.py                  # Dual-camera capture
├── stereo_depth.py                    # Calibrated stereo reconstruction
├── sun_distance.py                    # Bottom distance, diameter and velocity
├── extract_frame.py                   # Video-frame extraction utility
├── evals/
│   ├── results.json                   # Saved segmentation evaluations
│   ├── results_HSV.json               # HSV evaluation results
│   ├── ransac_sweep.json              # Parameter sweep data
│   ├── save_table.py                  # Results-table generation
│   └── *.png                          # ROC, sweep and results plots
├── report_figures/                    # Saved rotation analysis figures
├── centroid_track.png                 # Saved centroid visualisation
├── roc.png                            # Saved ROC plot
└── LICENSE
```

## 🚀 Getting Started

### 1. Prerequisites

- **Git** and **Python 3** (Python 3.12 is a reasonable starting point for this branch).
- A graphical desktop for interactive OpenCV windows.
- Course dataset and captured videos for offline evaluation; two cameras for stereo acquisition.

### 2. Clone the repository

```bash
git clone --branch segmentation --single-branch https://github.com/Kingvishal1/CV_RAI.git
cd CV_RAI
```

### 3. Create the environment

```bash
python -m venv .venv
```

### 4. Activate the environment

```bash
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project expects the course dataset separately; it is excluded by `.gitignore`. Place the data in the following layout (with the corresponding images, masks and recordings):

```text
CV_RAI/
└── Dataset_25/
    ├── Easy/images/ and masks/
    ├── Medium/images/ and masks/
    ├── Hard/images/ and masks/
    ├── sunbottom.mp4
    └── dualperspectives/view1.mp4
```

### 5. ▶️ Task 1 — AO Segmentation

```bash
python generate_task1_figures.py
```

Generates segmentation evaluation figures and parameter-search outputs.

### 6. ▶️ Task 2 — Centre Tracking, Swing and Height

**Tasks 2a/2b — Geometric centre and swing analysis**

```bash
python centre_tracking.py
```

Set `VIDEO` in the script to your recording, or use the configurable centroid-tracking utility:

```bash
python track_centroid.py path/to/video.mp4 100
```

**Task 2c — Height estimation**

```bash
python sun_distance.py --left path/to/left.mp4 --right path/to/right.mp4
```

Use the calibrated stereo recordings and the appropriate reference distance (`--gt-bottom`). See the camera/ground geometry assumptions in Design & Implementation.

### 7. ▶️ Task 3 — Rotation Cycle and Angular Velocity

**Task 3b — Manual estimation**

```bash
python rotation_manual.py
```

Set `VIDEO` to the required recording. Use **A/D** to move backward/forward by 10 seconds, **M** to mark a crossing and **Q** to finish.

**Tasks 3c–3f — Automatic estimation, timing and view comparison**

```bash
python rotation_auto.py
```

Set `VIDEO` to the required recording. Set `SHOW = False` for timing experiments without live visualisation. For the view comparison, process the temporally aligned recordings separately.

### 8. ▶️ Task 4 — Stereo Geometry and Surface Velocity

**Task 4a — Diameter and radius consistency**

```bash
python stereo_depth.py path/to/left.png path/to/right.png --sun
python stereo_depth.py path/to/left.mp4 path/to/right.mp4 --sun --step 10
python sun_distance.py --left path/to/left.mp4 --right path/to/right.mp4
```

**Task 4b — Surface linear velocity**

```bash
python sun_distance.py --left path/to/left.mp4 --right path/to/right.mp4 --velocity --fps 30
```

Replace the example paths and FPS with those of your recordings. The stereo calibration is specific to the original camera arrangement and 640 × 480 image geometry; recalibrate for a different rig or resolution.

**Optional — Capture new stereo data**

```bash
python stereo_capture.py
```

Adjust camera indices as necessary. Use **S** to save a pair, **R** to start/stop recording and **Q** to quit.

## 🧪 Running Your Own Experiments

**1. Evaluate segmentation and inspect failure cases**

```bash
python generate_task1_figures.py --worst 5
```

This regenerates evaluation outputs, including `evals/results.json`; retain a copy of the original results before running a new experiment.

**2. Generate a results table**

```bash
python evals/save_table.py evals/results.json evals/results_table.png
```

**3. Compare centre trajectories and rotation estimates**

Change the video paths, frame sampling and visualisation settings in the tracking scripts. Compare manual and automatic rotation periods, per-frame execution time and estimates from temporally aligned camera views.

**4. Evaluate metric measurements**

Use calibrated stereo pairs, compare diameter estimates from ellipse projection, contour radii and sphere fitting, and assess the bottom-distance estimate against an independently measured reference. Propagate the measured radius and angular velocity into the surface-speed calculation.

## 📈 Results

### AO Segmentation (Task 1)

Selected recorded configurations from the branch's `evals/results.json` (`best_by_j` entries). Values are IoU percentages rounded to two decimal places; configurations are not necessarily the best-IoU entry for each difficulty.

| Method | Easy | Medium | Hard |
|---|---:|---:|---:|
| DC V20-240 mc15 R1500 | 88.07% | 80.70% | 61.03% |
| Canny colour | 76.63% | 75.41% | 56.80% |
| Adaptive V20-240 | 94.44% | 84.48% | 63.25% |
| Adaptive fine | 98.12% | 86.74% | 63.62% |

Adaptive fine improves IoU over the listed colour-difference and Canny configurations across the three difficulty levels. Performance falls substantially on the Hard subset, demonstrating the remaining sensitivity to challenging scenes.

![Segmentation ROC comparison](evals/roc_1.png)

![RANSAC parameter sweep](evals/ransac_sweep.png)

### Centre and Swing Analysis (Task 2)

![Centroid tracking](centroid_track.png)

The tracking pipeline produces centre coordinates, horizontal and vertical displacement, maximum swing displacement and a dominant swing-period estimate.

### Rotation Analysis (Task 3)

![Automatic rotation match counts](report_figures/auto_matches.png)

![Angular velocity estimation](report_figures/auto_omega.png)

The saved figures illustrate reference-frame matching and angular-velocity estimation. The timing output supports comparison with the recording's frame interval.

### Stereo Measurements and Surface Velocity (Task 4)

The stereo pipeline reports depth, bottom distance, diameter, contour-radius consistency, sphere-fit measurements and latitude-dependent surface speed. Numerical final measurements for Tasks 2–4 are not tabulated here because the raw recordings and final report are not included in the reviewed branch archive. Reproduce these measurements using the original calibrated data and reference measurements.

## 🔧 External Code Sources

- **COMP0241 final project specification and course dataset** — task definitions and evaluation inputs.
- **OpenCV** — image/video input, colour conversion, filtering, contour and ellipse primitives, SIFT, stereo rectification, StereoSGBM and 3D reprojection.
- **NumPy and SciPy** — numerical geometry, signal analysis, singular value decomposition and peak detection.
- **Matplotlib** — evaluation plots and measurement visualisation.

The project integrates these established library primitives with project-specific segmentation, tracking, rotation estimation and measurement pipelines. See the repository source and `LICENSE` for implementation details.
