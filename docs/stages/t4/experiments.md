# T4 experiments

The current implementation is maintained in one branch. Results are identified by the measured Git commit and experiment configuration, not by release labels. Earlier measurements below are historical comparison baselines, not separate maintained implementations.

## Reference-image calibration, rotation and automatic session validation
Measured commit: 293faa8f03d2e1c66b8c9f303f3a34066ea9f451. [Diagnostic logs](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48993462136); [CSV/JSON evidence](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48993462136/artifacts/16625001045) (7-day retention). Python 3.11, OpenCV 5.1.0, Ubuntu x86_64, one OpenCV thread. Both original instructor images were manually corner-annotated and rectified, without using solution images. Example 1 (10×10) and example 2 (12×12) are a small development/check set, not an independent statistically representative holdout. Six conditions per image: clean, dim, half-shadow, Gaussian blur, opaque quarter cover, blank. Brightness/occlusion variants are generated. With provisional thresholds contrast ≥24, ink fraction 0.018–0.48, projected cell ≥12 px, three stable observations, all 12 controlled clarity checks agreed with their expected label. The 12-pixel threshold is a quality heuristic, NOT measured minimum readable cell size. Camera-dependent calibration and T3 validation remain necessary.

| Source | LK-only median / p95 RMSE | Hybrid median / p95 RMSE | LK-only accurate ≤5 px | Hybrid accurate ≤5 px | Hybrid oracle recoveries |
| --- | --- | --- | ---: | ---: | ---: |
| example_1.png, 125 encoded 720p frames | 6.49 / 13.81 px | 0.79 / 2.88 px | 48 | 122 | 3 |
| example_2.jpg, 125 encoded 720p frames | 6.20 / 12.17 px | 0.94 / 2.79 px | 51 | 125 | 0 |

Rotation sequence: gradual 0–360°; known planar transforms generate MJPG AVI clips. Initialization and post-loss oracle reseeding use provided corner ground truth and are counted; the sequence counts include the initial pose. Combined accurate frames 99/250 (39.6%) vs 247/250 (98.8%). Separate abrupt rotation pairs 15/30/45/90/135/180° on each image: LK-only 1/12 within 5 px; hybrid 10/12, with two safe failures (15° and 135° on example 1). LK incorrectly accepted ~508 px error on 180° rotations; hybrid corrected to 0.27 and 0.12 px. Do not claim all rotations always recover. Hybrid has higher tail cost: p95 isolated tracking approximately 56–57 ms on the runner versus ~7 ms for LK; recovery may exceed a frame budget. The separate recorded-video evaluator on generated example 2 scored 124/124 annotated non-initial frames within 5 px, median 0.95 px, p95 2.79 px, one initialization, no misses. No actual absent frames in that evaluator clip.

Automatic session benchmark: 240 720p frames, oracle T2/T3 but **no oracle clear-grid input**. Searches at frames 9 and 102, zero old-version eligible frames after disappearance, 12 frames until replacement recovery, 9 detector calls, 24 reader calls, 40/40 occluded valid poses. Median 10.62 ms, p95 15.47 ms. Controlled results only, not complete app FPS or physical camera evidence. Diagnostic run: 39 tests passed; formatting diff was applied afterward. Standard CI restored.

## Remaining experiments

- Live video with real rotations, translations, scale changes, specular highlights, shadow, motion blur, hand/pen occlusion and swaps; independently annotate corners and actual masks.
- Calibrate sharpness, identity and occlusion thresholds on held-out recordings; report false positives and failures.
- Integrate actual T1/T2/T3/T5 and measure full-system median FPS, p95 frame time, full detection ratio, recovery frames and reprojection error.
- Measure minimum readable projected cell size and maximum tilt with T3 ground truth. These cannot be established from a mock reader.
- Record CPU, frame size, OpenCV version, commit, configuration, source, sample count and raw CSV/JSON; do not fabricate unmeasured results.


## Historical comparison measurements

These runs predate automatic clarity and hybrid recovery. Their results are retained for reproducibility and should not be presented as measurements of the current code.

### Initial LK and occlusion baseline — 2026-12-12

Source commit: 245818a29ef2f1c5d0a43ae719dca135b3d399c6.
[GitHub Actions evidence](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48988855456).
[CSV and JSON artifact](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48988855456/artifacts/16623165151) (7-day retention).

Run:

```bash
python -m scripts.t4.benchmark_tracking --frames 120 --output results/tracking
```

Actual runner: GitHub-hosted Ubuntu x86_64, Python 3.11.18, OpenCV 5.1.0, one OpenCV thread. Seed 7. 1280×720 grayscale input; 11×11 synthetic letters in a 440×440 canonical raster. Each scenario has 120 frames. Ground-truth homographies are independent of LK/RANSAC. Oracle initialization/re-detection simulates T2; stable/reader-ready signals simulate T3; this is **not** end-to-end application performance. Timing excludes synthetic frame generation, T2 detection, T3 recognition, T1 capture and T5 display. Occlusion scenario includes canonical warp and mask computation.

| Scenario | Valid poses | Oracle detection requests | Median T4 ms | P95 T4 ms | Median tracked corner RMSE px | P95 tracked corner RMSE px | Mask IoU median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 100% | 2.50% (3/120) | 4.70 | 7.66 | 0.00 | 0.00 | — |
| Motion (near full rotation, scale and perspective change) | 98.33% | 6.67% (8/120) | 6.04 | 7.14 | 2.19 | 6.15 | — |
| Synthetic quarter-width occlusion | 100% | 2.50% (3/120) | 19.27 | 22.34 | 0.00 | 0.00018 | 0.720 |

The static policy is below the required 20% detection ratio in this controlled synthetic test only. Motion loses pose in two of 120 frames. The coarse cell mask has imperfect overlap: it deliberately covers whole suspicious cells and may miss subtle occlusion or over-mask a neighboring cell. The benchmark includes neither real hand occlusion nor real shadows. These results are not a claim that the full application's median FPS, reading accuracy, tilt, or minimum readable cell size meet the official assignment.

The same diagnostic run executed 24 tests successfully (0.94s). Its overall workflow failed only due to two Ruff formatting changes in the newly added benchmark script; those formatting changes are applied in the subsequent commit. The standard CI workflow is restored unmodified from main.

### Structure-aware occlusion and session baseline — 2026-12-12
Measured source commit: 6828d8815a7e0cb5cff3ccf64bebe402809bbcdd. [Run and logs](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48990286496), [CSV/JSON artifacts](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/actions/runs/48990286496/artifacts/16623342344) (7-day retention). Python 3.11.18, OpenCV 5.1.0, x86_64, one OpenCV thread; same 720p seed-7, 120-frame-per-scenario isolated benchmark as the initial baseline. Runner timing is variable; do not interpret ratios as hardware-independent speedups.

| Scenario | Valid poses | Oracle detection requests | Median T4 ms | P95 T4 ms | Median tracked corner RMSE px | P95 corner RMSE px | Mask IoU median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 100% | 2.50% | 3.10 | 5.08 | 0.00 | 0.00 | — |
| Motion | 98.33% | 6.67% | 3.91 | 4.49 | 2.19 | 6.15 | — |
| Quarter-width occlusion | 100% | 2.50% | 6.00 | 9.45 | 0.00 | 0.00018 | 0.917 |

Same controlled occluder improved median mask IoU from 0.720 to 0.917 (+19.6 percentage points). Median occlusion-path time was 19.27 ms in the initial baseline versus 6.00 ms in this diagnostic run (not a controlled CPU speed comparison). Motion accuracy was unchanged and remains a target for real calibration.

#### Session benchmark with external clarity assertion
```bash
python -m scripts.t4.benchmark_t4_session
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


## Teammate integration

See [team-integration.md](team-integration.md) for the 2026-12-20 reference-image composition with actual T2 and T3 code, rather than mock detector/reader callbacks.

## Bounded adaptive recovery, 2026-12-26

The tracker renews sparse or clustered LK correspondences only in informative blocks that match the original ORB keyframe. It keeps the original reference and refuses a renewal that degrades coverage. The stability gate uses actual capture timestamps, with a bounded factor and a reset after gaps longer than 250 ms. The integrated thresholds are deliberately limited to a 1.25 multiplier. A failed LK/ORB and verified continuation triggers rate-limited same-frame detection; the prior content is blocked and asynchronous reader epochs are invalidated before a fresh solution can appear.

Reproduce with `python -m scripts.t4.benchmark_tracking --frames 120`, `python -m scripts.t4.benchmark_t4_session`, and `python -m scripts.t5.t5_app_benchmark`. The [raw before/after record](../../evidence/t4-adaptive-recovery-2026-12-26.json) is from the same Windows laptop and deterministic generated scenes, not a physical-camera trial. The oracle T4 runs had 120/120 valid static poses, 108/120 motion poses and 120/120 occluded poses in both versions. The whole-application runs had 762 versus 766 drawn frames out of 855, 0/30 on an empty scene in both, 0.73 versus 0.57 simulated seconds until the second page's first overlay, and 4.71 px maximum word-path error in both. Median processing FPS was 14.6 versus 14.9; p95 processing time was 211.2 versus 154.0 ms. These are single-run timing observations rather than proof of a statistically significant speedup. The complete oracle session had zero old-version overlay-eligible frames on swaps in both versions, with 12 versus 13 frames to confirm a new page. Thus improved recovery is targeted, not a guarantee of no losses. The four regression cases specifically verify renewal, time normalization, same-frame detection and background-epoch invalidation. Live capture acceptance remains separate.
