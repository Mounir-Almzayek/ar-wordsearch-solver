# T4 experiments

## Reproducible synthetic benchmark — 2026-12-12

Source commit: 245818a29ef2f1c5d0a43ae719dca135b3d399c6.
[GitHub Actions evidence](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48988855456).
[CSV and JSON artifact](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48988855456/artifacts/16623165151) (7-day retention).

Run:

```bash
python -m scripts.benchmark_tracking --frames 120 --output results/tracking
```

Actual runner: GitHub-hosted Ubuntu x86_64, Python 3.11.18, OpenCV 5.1.0, one OpenCV thread. Seed 7. 1280×720 grayscale input; 11×11 synthetic letters in a 440×440 canonical raster. Each scenario has 120 frames. Ground-truth homographies are independent of LK/RANSAC. Oracle initialization/re-detection simulates T2; stable/reader-ready signals simulate T3; this is **not** end-to-end application performance. Timing excludes synthetic frame generation, T2 detection, T3 recognition, T1 capture and T5 display. Occlusion scenario includes canonical warp and mask computation.

| Scenario | Valid poses | Oracle detection requests | Median T4 ms | P95 T4 ms | Median tracked corner RMSE px | P95 tracked corner RMSE px | Mask IoU median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 100% | 2.50% (3/120) | 4.70 | 7.66 | 0.00 | 0.00 | — |
| Motion (near full rotation, scale and perspective change) | 98.33% | 6.67% (8/120) | 6.04 | 7.14 | 2.19 | 6.15 | — |
| Synthetic quarter-width occlusion | 100% | 2.50% (3/120) | 19.27 | 22.34 | 0.00 | 0.00018 | 0.720 |

The static policy is below the required 20% detection ratio in this controlled synthetic test only. Motion loses pose in two of 120 frames. The coarse cell mask has imperfect overlap: it deliberately covers whole suspicious cells and may miss subtle occlusion or over-mask a neighboring cell. The benchmark includes neither real hand occlusion nor real shadows. These results are not a claim that the full application's median FPS, reading accuracy, tilt, or minimum readable cell size meet the official assignment.

The same diagnostic run executed 24 tests successfully (0.94s). Its overall workflow failed only due to two Ruff formatting changes in the newly added benchmark script; those formatting changes are applied in the subsequent commit. The standard CI workflow is restored unmodified from main.

## Remaining experiments

- Live video with real rotations, translations, scale changes, specular highlights, shadow, motion blur, hand/pen occlusion and swaps; independently annotate corners and actual masks.
- Calibrate sharpness, identity and occlusion thresholds on held-out recordings; report false positives and failures.
- Integrate actual T1/T2/T3/T5 and measure full-system median FPS, p95 frame time, full detection ratio, recovery frames and reprojection error.
- Measure minimum readable projected cell size and maximum tilt with T3 ground truth. These cannot be established from a mock reader.
- Record CPU, frame size, OpenCV version, commit, configuration, source, sample count and raw CSV/JSON; do not fabricate unmeasured results.
