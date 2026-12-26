# T4 camera and recorded-video laboratory

No real camera or real recorded video was accessible to the assistant. The GUI lab is prepared for local execution; generated encoded clips based on instructor examples were actually replayed and measured in CI. They are not physical-camera footage.

From repository root on feature/t4-tracking with Python 3.11 and requirements installed:

```bash
python -m scripts.t4.tracking_lab --source 0 --rows 10 --cols 10
python -m scripts.t4.tracking_lab --source path/to/video.mp4 --rows 10 --cols 10
```

Select the four grid corners in the frozen frame (TL, TR, BR, BL in the same text orientation), then Enter. The diagnostic reference is now acquired automatically when stable, fully visible and all cell-quality checks pass. R resets/reselects and Q exits. Red is candidate occlusion and green is a valid tracked quadrilateral. Try translations, a slow complete rotation, sudden 90°/180°, tilt, distance, blur, shadows, pen/hand occlusion and removal. Save results/tracking/lab.csv. This lab does not implement T2 detection or T3 recognition. R is manual reinitialization after loss.

## Independent physical-video measurement
Record a 720p video of the printed puzzle, keeping the grid fully in frame initially. Save it locally (for example test.mp4). Then:

```bash
python -m scripts.t4.evaluate_tracking_video --source test.mp4 --annotations truth.json --annotate --rows 10 --cols 10 --every 15
python -m scripts.t4.evaluate_tracking_video --source test.mp4 --annotations truth.json
```

On every selected frame click the corners in the original text orientation (even after rotation), Enter to save, N to label absent, R to retry, Q to finish. This ground truth is independent of the tracker. The evaluator outputs video_metrics.csv and video_summary.json in results/tracking/video_eval. Optional --oracle-reinitialize measures segmented tracking with labeled recovery; these initializations are counted, excluded from corner accuracy. Without it, loss is counted until the end of the recording. These are T4 tracking measurements, not T2 re-detection or whole-app results.

## Reproduce controlled evidence
```bash
python -m scripts.t4.reference_tracking_validation
python -m scripts.t4.benchmark_t4_session
python -m pytest -q
```

Use actual recordings and T3 outputs for minimum readable cell size and physical tilt acceptance; the clarity threshold alone cannot establish either.
