# T4 independent implementation

Scope: Issue #4, branch feature/t4-tracking. Shared contracts.py, CLI, detector, recognizer, solver, AR renderer and main are unchanged.

## Flow
1. The detector adapter supplies grayscale F, canonical G→F homography, ordered raw F corners. OpticalFlowTracker initializes distributed Shi-Tomasi points.
2. LK forward/backward filters unreliable points. RANSAC fits G→F from surviving anchor correspondences directly; geometry checks reject low coverage, poor inliers, high residual, winding change, degenerate/off-frame quads and area jumps.
3. StabilityGate uses a native grayscale grid ROI and raw corner motion with hysteresis and an adaptive sharpness floor derived from stable observations. Unstable observations do not vote.
4. TrackingPolicy schedules detection retries, periodic re-anchoring and identity probes. The caller must record actual calls and feed StateInput. State transitions are deterministic and separate from OpenCV.
5. The recognition adapter supplies aligned top-1 letters, normalized confidence and a visible-cell mask to TemporalVoter. Only consensus changes produce a new revision. Unknown cells are not guessed. Search is scheduled by the integration owner only when committed content/word input changes.
6. Occlusion compares canonical aligned reference/current images, removes smooth additive lighting change, combines residual and edge differences, then applies morphology and expands affected cells to a conservative full-cell mask. Broad changes are invalid/ambiguous. This is a conservative heuristic, not semantic hand segmentation.
7. IdentityGate compares visible canonical cells, withholds identity on ambiguity, and requires repeated stable independent content evidence or verified dimension change before declaring a swap.

## Integration contract pending team approval
T4-local value objects are adapters, not replacements for the documented shared contracts. The final controller must provide correctly oriented grids and normalized reader confidences, call identity probes even when an old solution exists, suppress overlays on invalid pose/identity suspicion/invalid occlusion, reset voter/cache/reference on confirmed swap and on source reset, and handle re-detection when tracking fails. When a pose is lost, do not draw from the previous pose. A periodic detector refresh must be validated against tracking and identity before reinitialization. Integration owner owns shared controller/cache/CLI. Do not equate an invalid mask with an unobstructed view.

## Calibration
All default thresholds are starting hypotheses, not official or measured values. Sparse flow is unsuitable for abrupt scene cuts; re-detection is necessary. A highly similar replacement puzzle cannot reliably be distinguished by visual heuristics alone; use independent stable letter evidence. Real blur/lighting/occlusion thresholds and min cell/max tilt require representative camera experiments.

## Content version guard
ContentLifecycle provides a local puzzle_id/revision token; it does not store search results or render overlays. The integration owner calls mark_lost on invalid pose, observes identity status, clears voter/reference on confirmed swap, and only accepts a stable matrix with the current puzzle_id. Initial content requires an explicitly verified clear bootstrap. A cached result may render only when its token matches the current version and pose/mask are valid. Word-list changes remain the integration owner's responsibility and must also invalidate search results. Quality-based detector refresh is rate-limited while pose is valid; failure recovery has a separate retry interval.
