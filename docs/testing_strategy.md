# Testing strategy

The integrated application includes automated tests. Unit tests are grouped by subsystem, integration tests by scenario. Python 3.11 is the common development baseline. Use pytest as a dev-only runner (it also collects unittest tests); runtime remains Python/OpenCV/NumPy. If instructor disallows dev-only tools, use unittest and agree on a CI adjustment.

## Local setup
```bash
python -m venv .venv
# Windows CMD: .venv\Scripts\activate
# PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pre_commit install
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```
Pytest exit code 5 means no tests collected, expected only at the scaffold stage. It is not a test pass. Once test files exist, CI must fail on no collection or other nonzero status.

## Test layers
| Layer | Scope |
| --- | --- |
| Unit | Pure functions, geometric round-trip, neighbor bounds, glyph invalid cases, search directions and palindromes, controller transitions, alpha math |
| Integration | Contracts between modules, static examples, mocked tracking/renderer; no camera requirement in default CI |
| Regression | Original samples and new puzzles/negative frames; ensure solutions are not runtime inputs |
| Live/manual | Rotation, scale, tilt, lighting, blur, occlusion ~25%, paper replacement, mirror/reset, FPS, tracking detection ratio |

Use separate ground truth annotations, fixed synthetic seeds, and disjoint development/test puzzles. Store fixtures under tests/fixtures; keep private recordings and generated bulk files local. Small reviewed evidence may be attached to PRs or explicitly added to a separate docs evidence directory.

## Acceptance measurements
T1: filters PSNR/time/letter accuracy; Otsu vs Adaptive; ~10 live snapshots. T2: grid rejection, dimension accuracy and independently annotated corner errors. T3: top-3, confusion matrix, five real errors, exact vs uncertain false positives. T4: median FPS, detection ratio ≤20% static, voting, min projected cell pixels, max measured tilt, recovery. T5: independent reprojection error, occlusion leakage, jitter and live integration. Report all results honestly. The full scenario matrix is in Notion.
