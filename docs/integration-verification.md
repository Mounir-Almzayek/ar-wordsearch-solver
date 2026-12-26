# Integration verification — 2026-12-26

This candidate combines the main/T1 and the original T2, T3, T4 and T5 heads without merging the experimental preview. Original student commits and AI-assistance history are retained. The candidate is not final submission or human approval.

## Changes

- T2 is an importable package (`ar_wordsearch.grid`); preserved the original diagnostic entry points. The T2 detector uses `cv2.getPerspectiveTransform` and `cv2.warpPerspective`, preserving the continuous cell-boundary and raster-center convention. The NumPy DLT is retained as a degeneracy check and independent comparison.
- T3 formatting corrected without changing recognition logic.
- T5 discards the previous track's fusion history and resets fused-cell memory after loss. Unknown/invalid readings do not count as identity matches or become invented letters. The strict initial grid may take longer to stabilize when cells are unreadable.
- OpenCV runtime threads default to one, configurable on the CLI. This avoids excessive thread contention in this environment; not a universal camera speed guarantee.
- Added independent generated geometry tests (8–16 rows/columns, rectangular grids, blank/empty rectangle, corner position, neighbor count, projective reference) and identity regression tests. Existing recorded experiments are kept as historical results.

## Controlled evidence

Python 3.12.16; OpenCV headless 5.1.0; NumPy 2.5.5; Linux cloud CPU. Original source blobs were individually verified. No physical camera or participant footage was available. Unit and integration suite passed 287 tests on the final local configuration (including CLI threading option); GitHub CI is a separate check. Ruff lint, format, compilation passed.

[Raw benchmark JSON](evidence/integration-controlled-2026-12-26.json): 855 processed synthetic frames, two supplied pages plus a generated unseen 16x16 puzzle, seed 20261226. With one OpenCV thread: median processing 16.2 FPS, p95 125.1 ms, 3.51% detection calls across mixed scenes. 766/855 frames showed overlay (including 30 intentionally empty frames); no overlay on empty frames. Visible controlled word paths had reported worst error 4.47 px; absent ROBOT not found in the reported page results. Simulated hand overlap up to 0.415% remains nonzero. The benchmark uses its own generated ground-truth solver; it does not substitute for independent physical-camera annotation. The same candidate without limiting OpenCV threads measured 13.1 FPS in a separate run. Timing is hardware dependent.

## Remaining final acceptance

Physical 720p webcam validation on a newly printed puzzle, independent word/path accuracy and timing, static detection ratio, real occlusion/reacquisition, continuous 2–4 minute live demo and final 3–5 page report. Existing team's camera results are historical, not proof for this candidate. No student approval is implied. Do not mark the original task issues complete until verified.

## Windows camera and input orientation follow-up

- On the original integrated commit `e23cf8e`, Windows Python 3.12.10 / OpenCV 5.0.0 passed all 287 tests. The built-in camera delivered valid 1280×720 DirectShow frames. A 45-second interactive session processed 416 unique frames at a median about 10 FPS; capture was about 9.33 FPS, below 15. The overlay was drawn in 46 frames. Seven words were reported EXACT, one UNCERTAIN and one NOT_FOUND; these are application statuses, not independently validated correctness. No private camera frames were retained. A separate MJPG 720p probe requested 30 FPS but measured about 10.34 FPS. Other capture modes and lighting remain unverified.
- `--input-mirrored` now explicitly normalizes a reflected camera or video before detection, recognition, tracking and projection. Default input remains unchanged; `--mirror` still affects display only. Do not automatically flip ordinary sources or assume all front-camera drivers mirror input. Two CLI regressions and an end-to-end reflected-image test passed, including expected word presence and projected path error below five pixels. Linux full suite: 290 passed, no skips; Ruff and compilation passed. Physical mirrored-source validation and 15 FPS live acceptance remain pending.

### Windows re-test of updated candidate

2026-12-26 12:45 Damascus, exact commit `4fe3b19`: all 290 tests passed in 126.45 s on Windows. GitHub CI run 51924504080 succeeded. Built-in camera at 1280×720 DirectShow: default, MJPG-requested and YUY2-requested modes each yielded 50 distinct frames in approximately five seconds, about 10 FPS; negotiated format remained YUY2, reported 30 FPS. MSMF/MJPG timed out after 18 seconds. These are capture-only measurements, not controller FPS. With the user holding an illuminated page still, capture measured 10.05 FPS over 47 frames; subsequent 15-second pipeline test processed 134 frames, median 10.21 FPS, capture 9.99 FPS. LOCK 5, READ 20, TRACK 109; overlay drawn on 109/134 (81.3%), with no lost state during that interval. Application reported seven EXACT words, EDGE UNCERTAIN and ROBOT NOT_FOUND; independent printed-sheet ground truth remains unverified. No private images stored or transmitted. The stationary live test demonstrates stable lock under those conditions, not robustness to movement or final acceptance. The 15 FPS requirement remains unmet by this specific capture device/mode; consider a separately validated 720p phone camera source.
