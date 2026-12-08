# CV_RAI
Computer Vision Final Project

## Task 2(a) and 2(b) centroid and swing analysis

Install the dependencies with `python -m pip install -r requirements.txt` and place
`sunbottom.mp4` and `sun2.mp4` under `dataset/videos/`. From the repository
root, use a fresh output directory for each reproduction run.

```bash
mkdir -p results/task2/reproduction/sunbottom results/task2/reproduction/sun2
(
  cd results/task2/reproduction/sunbottom &&
  MPLBACKEND=Agg python -B ../../../../track_centroid.py ../../../../dataset/videos/sunbottom.mp4 1 --hsv-preset sunbottom --start-frame 200 --trim-end-seconds 15
)
(
  cd results/task2/reproduction/sun2 &&
  MPLBACKEND=Agg python -B ../../../../track_centroid.py ../../../../dataset/videos/sun2.mp4 1 --hsv-preset sun2 --start-frame 200 --trim-end-seconds 15
)
```

These commands sample every frame in the retained interval, frames 200–8906 for
`sunbottom.mp4` and 200–38910 for `sun2.mp4`. Each run writes
`centroid_data.csv`, `centroid_track.png`, `swing_analysis.png`,
`shape_analysis.png` and `frequency_analysis.png` in its working directory.
The preset defaults to `sun2` for `sun2.mp4` and `sunbottom` otherwise.
`--hsv-preset` selects the settings explicitly.

To reproduce just the frequency analysis, run the following command with the
desired CSV path. The analysis requires uniformly spaced paired centroid
measurements and saves the spectrum next to the CSV.

```bash
MPLBACKEND=Agg python -B track_centroid.py --frequency-csv results/task2/reproduction/sun2/centroid_data.csv
```
