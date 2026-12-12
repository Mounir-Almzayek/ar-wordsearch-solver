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

## v2 results — actual GitHub runner, 2026-12-12
Measured source commit: 6828d8815a7e0cb5cff3ccf64bebe402809bbcdd. [Run and logs](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48990286496), [CSV/JSON artifacts](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48990286496/artifacts/16623342344) (7-day retention). Python 3.11.18, OpenCV 5.1.0, x86_64, one OpenCV thread; same 720p seed-7, 120-frame-per-scenario isolated benchmark as v1. Runner timing is variable; do not interpret ratios as hardware-independent speedups.

| Scenario | Valid poses | Oracle detection requests | Median T4 ms | P95 T4 ms | Median tracked corner RMSE px | P95 corner RMSE px | Mask IoU median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 100% | 2.50% | 3.10 | 5.08 | 0.00 | 0.00 | — |
| Motion | 98.33% | 6.67% | 3.91 | 4.49 | 2.19 | 6.15 | — |
| Quarter-width occlusion | 100% | 2.50% | 6.00 | 9.45 | 0.00 | 0.00018 | 0.917 |

Same controlled occluder improved median mask IoU from 0.720 to 0.917 (+19.6 percentage points). Median occlusion-path time was 19.27 ms in v1 versus 6.00 ms in this v2 run (not a controlled CPU speed comparison). Motion accuracy was unchanged and remains a target for real calibration.

### New composed session benchmark
```bash
python -m scripts.benchmark_t4_session
``
240 frames at 1280×720. Paper A, absence at frames 80–89, paper B starting at 90, 40 quarter-width occlusion frames and 20 shadow frames. Oracle T2, mock T3 with known letters and oracle clear-grid assertion; no real search or AR. Timing includes T4 session, warp, stability, identity/occlusion, voting, but excludes frame generation and actual other modules.

| Measure | Observed |
| --- | ---: |
| Search requests | 2, at frames 7 and 100 |
| Old-version overlay eligible frames after disappearance | 0 |
| Recovery after paper B appears | 10 frames |
| Actual detector callback requests | 9 / 240 (3.75%) |
| Frames with reader calls | 28 / 240 (11.67%) |
| Median / p95 T4 session | 6.38 / 8.04 ms |
| Occluded frames with valid pose | 40 / 40 |
| Occluded frames with overlay eligibility | 40 / 40 (mask still required) |

State histogram: SEARCH 10, LOCK 15, READ 3, TRACK 211, LOST 1. Diagnostic run passed 33 tests; formatting-only issue was subsequently corrected. No claim is made of end-to-end accuracy, physical-camera performance, or actual automatic replacement/clear-grid verification. Keep the issue open until live tests and team integration.
