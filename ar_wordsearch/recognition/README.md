# T3 development baseline

Run from the checkout with Python 3.11 and the repository requirements.

    python -m pytest -q -s tests/integration/test_t3_examples.py
    python -m ar_wordsearch.recognition.evaluate
    python -m pytest -q

Create one reader with from ar_wordsearch.recognition.reader import Reader and reader = Reader().
T2 supplies a rectified grayscale or BGR uint8 grid and a flat list of zero-based cells with row, col and half-open bounds_g (left, top, right, bottom). Call reader.read(grid, cells, occluded) on each stable frame. The optional bool mask in G must be valid. Any masked pixel vetoes the cell. Without a mask, image checks alone cannot identify every occlusion. T4 should skip unsafe frames, vote only on valid readings aligned across frames and reset on paper changes.

The result is a NumPy object matrix indexed [row,col]. Local CellReading exposes char (None if invalid), valid, confidence and candidates with char and score. This is a proposal pending team review. Readings are independent of target words.

Otsu inverse thresholding and connected components reject border fragments and require one substantial component. Each tight glyph is scaled to fit 28 px in a 32 px square. Correlation via TM_CCOEFF_NORMED is reduced by absolute differences in holes, width/height and maximum vertical ink fraction in the left third. Take the best font per letter. Confidence is the best adjusted score times the top-two gap divided by 0.15 (gap factor capped at one), clipped to [0,1]. It is a heuristic, not a probability. Settings are provisional.

Use rank_orientations(reader, grid, cells, count_exact, occluded) from orientation.py. T1 supplies count_exact(readings) counting distinct exact target words. Compare four rotations by count then mean confidence. Defer a tie with no convincing evidence. T5 must use winner.transform @ H_f2g for pixel centers, update the inverse and rotate masks and geometry consistently. Never accumulate rotations on an already updated homography.

## Development evidence, 2026-12-19

The full search uses Settings(max_shift=2, refine_below=None) on normalized 32x32 masks. Zero padding gives 25 offsets per template, with no wraparound. Take the peak correlation before applying feature penalties. With identical corners, radii 0, 1 and 2 yielded 100/100 on example_1 and 143, 144 and 144 of 144 on example_2. The last K scored 0.676430, 0.737873 and 0.861075 respectively against X at 0.680047, 0.728276 and 0.728276.

### Earlier baseline with max_shift=0

Manual inner corners and transcriptions in tests/fixtures are for evaluation only. At 64 px per cell, example_1 scored 100/100 and example_2 scored 143/144 with the oblique replacement (K read as X at (11,11), K second). The previous upright set scored 144/144. Before the stem feature and revised hole weight, K was X at (4,7) and (11,11) in example_2. The left upright stroke distinguishes K from X. These are development results, not independent validation.

### Held-out font with max_shift=2 (same totals with full and two-stage search)

Hershey Simplex is absent from templates. One sample per letter at each size, smaller samples resized and blurred with a 3x3 Gaussian. Matrix rows are truth A-Z, columns predictions A-Z then rejects.

| Side | Correlation only top 1 | Adjusted top 1 | Adjusted top 3 |
| --- | --- | --- | --- |
| 64 | 26/26 | 26/26 | 26/26 |
| 20 | 25/26 | 24/26 | 26/26 |
| 16 | 22/26 | 19/26 | 22/26 |

Observed adjusted errors and possible explanations, not proven causes

- 20 px G to D. The opening can close and the bar disappears. G was third.
- 20 px O to D. The left curve looks straight. O was second.
- 16 px B to E. Small counters can vanish. B missed the top three.
- 16 px R to F. The diagonal leg may blur. R was second.
- 16 px P to F. A broken loop resembles a middle bar. P was second.
- 16 px M to H. Inner strokes merge. M missed the top three.

At 16 px the features hurt top-1 accuracy. Test independent camera captures before tuning further. Real search false positives, live occlusion, temporal voting and end-to-end orientation remain joint integration checks.


## Two-stage matching (default)

Run python -m ar_wordsearch.recognition.benchmark from the checkout. Settings(max_shift=0) uses fixed correlation. Settings(refine_below=None) searches all offsets immediately. Settings() ranks the centered comparison first and reuses the extracted glyph for full ±2 search only when confidence is below 0.30. This includes rejected scores, while invalid glyphs stop before matching. The threshold is provisional. Confident errors can escape refinement and a difficult frame can require both passes on most cells.

Development medians in ms for one grid orientation on Python 3.11.8 / OpenCV 5.0.0. Two warm-ups per mode, then 18 reads per mode cycling all six execution orders. Excludes template loading, warp, video capture, tracking and rendering.

| Grid | Fixed | Full shift | Two-stage | Refined | Time saved vs full |
| --- | --- | --- | --- | --- | --- |
| 10x10 | 257.30 | 400.08 | 283.29 | 3/100 | 29.2% |
| 12x12 | 371.09 | 557.63 | 376.50 | 4/144 | 32.5% |

Fixed got 243/244. Both shift modes got 244/244. Last cell in example 2 went from X (confidence 0.0164) to K (0.7623). These timings do not establish live FPS.

## Word report for T3 evaluation

Run `python -m ar_wordsearch.recognition.word_report` for current results, or append `--compare` for both current and original fixed matching. This standalone evaluation helper leaves T1's search package unchanged. Inputs are the two manually framed upright examples and data/examples/words.txt. Only evaluation tests check the transcription for correctness.

Console coordinates start at (1,1). Internal coordinates remain zero-based. All straight paths in eight directions are checked first. If none match exactly, allow up to two substitutions per path, only for valid cells with final reader confidence below 0.30 and only at candidate ranks 2 or 3. This provisional threshold is independent of the reader refinement gate. UNCERTAIN paths require review. The reading matrix never changes. NOT_FOUND means no eligible path.

Development results on the nine targets per grid: current reader 16 exact, 0 uncertain, 2 absent. Fixed reader 15 exact, 1 uncertain, 2 absent. The recovered path in example_2 used candidate 2 at (12,12). No false hits against the manual transcripts in either run. The same absent word in both examples provides limited negative coverage.

## Orientation evaluation

Run `python -m ar_wordsearch.recognition.orientation_report` to see scores for all corrections and the winning grids and paths. Append `--all-details --csv results/orientation.csv` to print every grid and save all scores. All angles are counterclockwise. The report uses the local word search and counts distinct EXACT targets, excluding UNCERTAIN hits. A tied lead is reported as unresolved even though the underlying ranker orders ties by confidence.

Each manually rectified image was rotated digitally through four quarter-turns. The search selected the unique correct inverse in 8/8 trials. All eight winners found eight exact words and no uncertain matches. The 24 other corrections found zero words. Selected grids matched all 100 and 144 annotated cells respectively. This evaluates post-warp orientation only, not live tracking or T2 detection.
