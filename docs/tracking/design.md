# T4 — Tracking & Robustness

Scope: Issue #4, branch `feature/t4-tracking`. This document describes the current implementation only. Shared contracts.py, CLI, detector, recognizer, solver, AR renderer and main remain outside this scope.

## Architecture and data flow

1. `TrackingSession` in `pipeline/t4_session.py` receives unmirrored grayscale frames with increasing frame IDs. Inject a synchronous T2 detector and T3 reader; their implementations remain with their owners. The detector supplies G→F homography, ordered raw F corners, grid shape and cell size.
2. `OpticalFlowTracker` initializes distributed Shi-Tomasi points. Forward/backward pyramidal LK filters unreliable points; RANSAC fits G→F directly from canonical anchor correspondences. Geometry checks reject low coverage, poor inliers, high residual, winding changes, degenerate/off-frame quadrilaterals and area jumps.
3. LK is the fast path. ORB keyframe mutual-ratio correspondences recover large motion or re-anchor accumulated drift. High-pass normalized texture verification rejects repeated-grid orientation aliases. Cyclic corner-order correction requires strong, unambiguous texture evidence and does not fabricate inlier statistics. Failed recovery returns an invalid pose. Static scenes skip periodic ORB checks when anchor motion is low.
4. `TrackingPolicy` schedules detector retries, periodic refreshes and identity probes. State transitions (SEARCH, LOCK, READ, TRACK, LOST) are independent of OpenCV. Existing poses are tracked first; a failed periodic detector refresh does not destroy a valid tracker.
5. `StabilityGate` assesses raw-frame corner motion with hysteresis and adaptive sharpness. `ClearGridGate` checks native projected cell size, full-frame containment, per-cell interior contrast/ink occupancy and consecutive stable observations. Reading is gated automatically; `verified_clear=False` is an optional external veto, while True cannot bypass the visual checks.
6. The reader supplies aligned top-1 letters, normalized confidence and visible-cell evidence. All cells must be supported by valid A–Z readings and a current observation agreeing with temporal consensus before content is accepted. Unknown letters are never fabricated.
7. Shared photometry removes smooth additive illumination differences using box filtering and compares local normalized cell structure under positive affine illumination. The occlusion estimator also uses local residuals, edges and morphology. The conservative mask covers entire affected cells; broad ambiguous changes invalidate the mask.
8. `IdentityGate` and a separate challenge voter check the current puzzle without mixing old and new reading history. Conflicting detection, changed dimensions, lost tracking or ambiguous broad changes block cached content until identity is confirmed. Confirmed replacement resets the old reference and voting history.
9. `ContentLifecycle` issues a puzzle_id/revision token and requests search when stable content is accepted. It does not store word results or render overlays. T5 must bind its search results to that token, invalidate them on word-list changes, and use the pose, mask and overlay-eligibility output.

## Integration boundary

T4-local value objects are adapters, not replacements for the proposed shared contracts. The team must agree on the raster-center coordinate conversion, stable orientation, normalized reader confidence and synchronization with T1/T2/T3/T5. Overlay eligibility does not mean the solver has already produced a matching result. Never render an invalid pose, a stale content token or an invalid mask. A failed or ambiguous pose must lead to safe loss/re-detection rather than drawing the previous result.

## Thresholds and limitations

Default thresholds are provisional. The reference-free clarity gate is a visual heuristic, not proof that every cell is unobstructed. Text-like occluders, transparent objects, low-contrast fonts, strong shadows and alignment errors may defeat it. A similar replacement puzzle may remain uncertain until independent reader evidence is available. Physical-camera experiments and actual T3 measurements are still needed for blur/lighting calibration, smallest readable cell size and maximum tilt. Large-motion recovery has a higher tail latency than LK; measure full-system performance before acceptance.

## Testing and camera laboratory

See [experiments.md](experiments.md) for measured evidence and [lab.md](lab.md) for reproduction and physical-video annotation. The diagnostic camera lab freezes the initial selection frame for manual corner selection and acquires a reference automatically when stable, fully visible and clear. It displays tracked geometry and candidate occluded cells, not solved words. It has no automatic T2 detector, T3 reader, search or final AR. R manually reselects after loss. The video evaluator uses independent corner annotations and counts optional oracle reinitializations separately. No physical-camera recording has yet been validated; reference-derived encoded clips are controlled experiments, not camera footage.
