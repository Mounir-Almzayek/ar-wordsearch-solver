# T2 / T3 / T4 integration review

Date: 2026-12-20. Scope: T4 issue #4; no changes to teammates' branches, shared contracts, or main.

This is a dated historical review of the December 20 branches, not the current integrated architecture. T2 now resides in `ar_wordsearch/grid`.

## Reviewed inputs

- T2: `feature/t2-grid-detection` at `c1e5dadb1f23a4b277792104a945ff59be1fe1d8` (PR #7).
- T3: `feature/t3-letter-recognition` at `44e147ad1d206e8b8660bb01ea8eb0cc83f298af` (no open PR at review time).
- T4 baseline: `d3782d661a375e785cae0999dc28cbad216f4161`.
- T1 and T5 remained at the scaffold HEAD `8db1eac941cd003dde18dedb85597e09e674b1f0`.
- Official assignment PDF and the two supplied original example images. Manual annotations from T3 are used **only for evaluation**, never for detecting or reading a grid.

## Findings and ownership

| Finding | Resolution / owner |
| --- | --- |
| T2's `Detection.corners_f` describes its surrounding quadrilateral, not the cropped canonical letter lattice. Its `grid.H_g2f` maps continuous boundaries; T4/OpenCV samples raster centers. | T4 adapter derives the correct corners from the homography, applying the half-pixel translation and actual per-axis resize inverse. Requires team agreement on the eventual shared convention. |
| T2's cell map is nested; T3 expects flat zero-based cells. T2 lives under `scripts/t2` and uses sibling top-level imports. | Diagnostic uses regular regions derived from the tracked canonical shape, preserving row/column and half-open bounds. T2 owner should package the implementation under `ar_wordsearch/grid`, add public API/tests, and review the explicit OpenCV perspective-transform requirement (it currently uses its own NumPy homography/warp). |
| T3 returns valid readings with low heuristic confidence, and tolerant search requires low-confidence top-three alternatives. T4's original all-cell 0.35 floor excluded the current reader's legitimate evidence. | Session and voter share a configurable floor; preserve candidate objects with their unmodified original confidence. Reject missing/unsupported cells and require exact current agreement for candidate-bearing commits. The lab floor 0.001 is deliberately exploratory; do not make a production claim or silently relax the conservative default without calibration. |
| Independent geometric corner ordering may change at a quarter-turn; changing cell raster can strand the old identity reference. | Align periodic detection to the tracked corners, preserving the raster and axes, including non-square shapes. Actual incompatible dimensions retire the old token and bootstrap. Break interrupted identity confirmations. |
| Re-ranking four text orientations on every stable read is expensive and needlessly repeats provisional word search. | Optional memo caches only the uniquely selected orientation while canonical texture agrees. Every observation still runs the actual reader. Ambiguous ranking does not authorize reading. Memo is provisional; workspace diagnostics measure it, and T3/T5 must agree on final integration. |
| T1 has no actual video/preprocessing/search code yet; T3's word report is a standalone evaluation helper, not the final T1 engine. | Diagnostic uses OpenCV Otsu threshold and T3's existing search helper; no replacement T1 code. Integrate the final T1 engine once available. |
| T5 has not implemented overlay or current-token cache binding. | T4 offers pose, mask, eligibility, token and matching candidate evidence. Eligibility is not rendered AR. T5 must bind words/results to the token and perform projection and occlusion masking in the same raster. |

The assignment requires English capitals, 8..16 rows and columns, classical CV only, explicit five tracking states, ≤20% detection on static scenes, tolerant search, and a single 720p live application with median ≥15 FPS. Optional Arabic work in T3 is separate and not needed for this required task.

## Reproduction

Assemble the pinned teammate trees in a **temporary integration checkout**, leaving their feature branches and main untouched. Run from that checkout with the repository requirements (local measurement: Python 3.12, OpenCV 5.1.0, NumPy 2.5.5, pytest 8.3.5, Ruff 0.11.13). Use the script from T4 and actual teammate modules; it imports T2's current standalone path only in the diagnostic lab.

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m scripts.t4.evaluate_t4_team_integration --turns 0 --frames 30
python -m scripts.t4.evaluate_t4_team_integration --turns 1 --frames 30
python -m scripts.t4.evaluate_t4_team_integration --turns 2 --frames 30
python -m scripts.t4.evaluate_t4_team_integration --turns 3 --frames 30
python -m scripts.t4.evaluate_t4_team_integration --rank-every-read --frames 30
```

All inputs are original photographs/images (not the solution images), digitally quarter-turned and letterboxed to 1280×720. Each case repeats a static frame 30 times, with T2 detection at 0.75 scale and a 48 px canonical cell, current T3 four-font reader, actual T4 automatic clarity/stability/voting and original candidate evidence. Orientation ranking uses distinct exact hits, with ties rejected. The supplied words file is read by T3's evaluation helper. Independently transcribed letters and word presence/paths check the results after processing. Repeated static frames are a controlled continuity test, not statistically independent camera observations or dynamic video. The strict texture skip is a provisional optimization: a near-identical replacement may remain uncertain until a periodic audit has sufficient independent votes.

## Results

The temporary combined checkout initially passed 70 existing tests after restoring all assets. With T4 changes it passed 79 tests and lint. Isolated T4 checkout: 48 tests, lint, formatting and compilation passed. Formatting check identified five pre-existing T3 files needing formatting with pinned Ruff; those are not modified by T4. T2 has no automated tests in its branch. Separate probes found correct dimensions for six generated grids (8×8, 10×10, 12×12, 16×16, 8×16, 16×8), rejected blank and framed prose, and detected both original examples; these are limited development probes, not a held-out evaluation.

With four rotations over both reference images, all 8 static sessions reached TRACK with automatic clarity, a single search request, one detector call in 30 frames (3.33%), and one orientation rank pass over three separate reader executions (first search at frame 9 in all cases). Across repeated rotations, 960/976 letters matched the transcriptions (98.36%). The same two underlying examples are reused, so this is not broad recognition accuracy. 54 exact, 10 uncertain and 8 absent results; every reported path and presence matched the reference; the same absent word is reused. At 0° the two examples had 98/100 and 142/144 correct letters. No rendered overlay was tested.

| Input CCW | Example 1 correct | Example 2 correct |
| --- | ---: | ---: |
| 0° | 98/100 | 142/144 |
| 90° | 100/100 | 140/144 |
| 180° | 98/100 | 142/144 |
| 270° | 100/100 | 140/144 |

Baseline at 0° without orientation memo: p95 session 1321 ms / 2016 ms, median actual reader call 1310 ms / 2000 ms. With texture-gated memo before the audit scheduling improvement: p95 234 ms / 352 ms, median actual reader call 223 ms / 335 ms (one full initial rank remains). The current session also avoids redundant reader calls on strictly matching clear grid texture, but forces a fresh reader audit every 45 frames at the next scheduled probe, or challenges on visual changes. It makes three instead of five reader calls in all eight 30-frame cases; step medians 7.87–11.33 ms, p95 222.94–349.37 ms, measured serial processing 9.97–14.63 FPS including first-lock work. A separate 90-frame upright static replay (including first lock and a forced audit) reached 24.30 / 18.46 serial FPS, with two detections (2.22%), six reads, one orientation rank, one search, median 10.03 / 11.66 ms and p95 226.43 / 339.07 ms. These local timings vary by run. Reciprocal median static-step time exceeds 15 FPS, **but serial processing over the short replay still falls below 15 FPS and synchronous reader/detector latency can visibly stall the display**. A short static replay is not the final application's FPS evidence. Measure full processing, first-lock latency and p95 on physical video; coordinate bounded asynchronous or incremental recognition with T1/T3/T5 while rejecting stale results.

## Open acceptance items

- Team approval of interface, raster convention, T2 packaging, T3 candidate semantics, and division of search responsibility. T3 needs its PR and formatting cleanup; T2 needs tests/real evidence and peer review.
- Actual camera/video capture, physical lighting/blur/occluders, unseen printed puzzles, motion through arbitrary rotations, min readable projected cell size, largest measured tilt, and performance calibration.
- Full T1–T5 one-command pipeline, overlay projection/masking/HUD, final exact/uncertain/not-found display, and median FPS plus tail latency with actual capture and rendering.
- Keep #4 and PR #6 open until the physical and team acceptance checks pass. No merge to main was authorized by team review.
