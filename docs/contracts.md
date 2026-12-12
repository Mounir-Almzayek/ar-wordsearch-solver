# Shared data contracts — proposal for kickoff

This is documentation only, not implemented classes or algorithms. All five members review and agree before creating contracts.py. Use dataclasses or equivalent simple typed structures; array dimensions use NumPy convention. No hidden unit conversions.

| Contract | Proposed fields and invariants |
| --- | --- |
| FramePacket | frame_id: increasing int; timestamp: monotonic seconds; bgr: uint8[H,W,3], raw unmirrored frame |
| GridGeometry | rows, cols: int 8..16; cell_px: positive int; corners_f: float[4,2], consistent cyclic TL/TR/BR/BL in geometric orientation; H_f2g/H_g2f: finite float[3,3] inverses up to scale; score: heuristic |
| Cell | row,col: zero-based; center_g: (x,y); bounds_g: half-open integer rectangle; neighbors: valid (r,c) pairs; center_f derived from current pose |
| Candidate | char: A–Z; score: comparable heuristic within one reader/configuration |
| CellReading | candidates: sorted distinct top 3 where possible; confidence: documented heuristic, not probability; valid: bool; invalid has no fabricated character |
| WordHit | word; path: ordered (row,col) pairs; direction: (dr,dc) or None for free-path; substitutions: tuple of path indices; score; status EXACT/UNCERTAIN |
| WordResult | word; status EXACT/UNCERTAIN/NOT_FOUND; hits: tuple, empty if not found; palindrome reverse paths deduplicated |
| PoseUpdate | H_g2f; corners_f; valid; inlier_count; inlier_ratio; reprojection_error_px; invalid pose must not render |
| OcclusionMask | mask_g: bool[R*p,C*p], True means occluded; coverage: float 0..1; valid flag; invalid mask is not evidence that a cell is clear |
| SolutionCache | puzzle_id, revision, orientation, readings, word_results, canonical overlay; invalidated on confirmed identity change |
| FrameMetrics | frame_id, state, total_ms, per-stage ms or skipped, detection_ran, inliers, geometry quality |

## Interface boundaries (conceptual signatures)
- source.read() -> FramePacket or end-of-stream; source.close()
- preprocess(packet) -> gray_full, gray_small, scale_x, scale_y, quality
- detector.detect(small, raw, scale) -> GridGeometry or None
- rectifier.warp(raw, geometry) -> canonical image
- reader.read(grid, cells) -> readings of shape (rows, cols)
- solver.solve(readings, words) -> ordered WordResult collection
- tracker.initialize(raw, geometry); tracker.update(raw) -> PoseUpdate
- renderer.render(raw, pose, cache, occlusion) -> composite frame
- controller.step(packet) -> display result and metrics

## Failure semantics
No grid is None, not guessed dimensions. Unknown glyph is invalid, not A. NOT_FOUND has no hits; an unready puzzle is a controller state, not a confirmed missing word. No overlay when pose invalid or cache identity mismatches. Never confuse UNCERTAIN with EXACT. Image arrays passed across boundaries are read-only by convention unless documented otherwise. Cache updates require current puzzle_id/revision; stale work is discarded.

## Change control
A contract change must identify affected owners (issues #1–#5), migration/test impact and coordinate implications in a PR. Agree before implementation. This file is the proposal; actual contracts.py is intentionally absent.
