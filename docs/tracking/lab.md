# T4 camera laboratory

This is a manual diagnostic tool for Member 4, not the submitted integrated application. It needs a GUI-capable OpenCV install and a local webcam or recorded video. It cannot run interactively on the headless GitHub CI runner. No real camera run has been verified by the assistant.

From repository root, switch to feature/t4-tracking, activate your Python 3.11 environment and install requirements. Print or display an instructor example (not a solution image). For example 1 use 10 rows and 10 columns; for example 2 use 12 and 12.

```bash
python -m scripts.tracking_lab --source 0 --rows 10 --cols 10
python -m scripts.tracking_lab --source path/to/video.mp4 --rows 10 --cols 10
```

- Click the actual grid's four corners in TL, TR, BR, BL order in the frozen image, then Enter. R retries or resets; Q exits.
- Hold the grid still, fully visible and sharp. Press C only when the grid is clear, to establish a reference. Red means a potentially occluded cell, green is a valid tracked quad.
- Translate, rotate, tilt, change distance, add a shadow, cover about a quarter with a hand or pen, then uncover. After tracking loss use R to reselect manually. This does not measure automatic re-detection.
- Save results/tracking/lab.csv, record camera model and lighting, use video with independent corner annotations for error. Fit residual is not ground-truth corner error. Do not compare camera lab timings directly to headless synthetic benchmarks.

For the report, use actual measured frames and notes. Minimum readable cell size and maximum readable tilt must be measured with the real T3 reader. Avoid treating the mask as guaranteed hand segmentation.
