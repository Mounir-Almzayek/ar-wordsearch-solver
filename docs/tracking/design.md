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

## Independent session boundary (v2)
The actual T4 composition is now `pipeline/t4_session.py`. Inject a synchronous T2 detector and T3 reader; their implementations remain with their owners. T1 provides unmirrored grayscale frames with strictly increasing frame IDs. The adapter supplies a G→F homography consistent with raster-center canonical corners, shape, and cell size. Orientation must remain consistent; the team must agree on converting the shared geometric convention to raster centers.

The session tracks first on existing poses; a failed periodic detector refresh does not destroy a valid tracker. A refresh with conflicting corners, a new size, or lost tracking blocks cached content until identity is confirmed. Sharpness/stability gate reading. The bounded challenge voter checks identity without mixing old and new puzzle history. Broad ambiguous visual change blocks the overlay; a new version requests search exactly when content is accepted. T5 must bind search and overlay to the version token, invalidate on word-list changes, and use the mask/eligibility result. Eligibility does not mean the solver has produced a valid matching result.

`verified_clear` is an explicit integration input, NOT an automated occlusion classifier. The lab operator or an independently validated quality adapter must assert a clear grid before bootstrapping or confirming replacement with the reader. Without the assertion the session safely refuses new content. The actual automatic clear-grid policy and orientation handling require team agreement and real tests. Identity of a near-identical replacement may remain uncertain until a stable recognition probe; do not claim zero leakage on arbitrary live video from controlled tests.

Shared photometry uses constant-cost box filtering for smooth additive illumination and local centered normalized correlation for structure under positive affine illumination. Masking protects whole affected cells; partial pen changes use local residual evidence plus correlation. The heuristic is not semantic segmentation and may miss subtle transparent objects or over-mask under alignment/lighting errors.

## Manual camera / recorded-video lab
See [lab instructions](lab.md). The lab draws a diagnostic quadrilateral and red candidate occlusion cells, not solved words. It has no automatic detector, OCR, search or final AR. It freezes the selection frame; manually reselect after loss. Real results depend on the operator's correct corner selection and clear-reference confirmation.
