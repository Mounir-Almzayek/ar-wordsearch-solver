# Automated verification

Run `python -m pytest -q` from the repository root.

- `unit/`: video, search, grid, recognition, tracking, pipeline, AR and evidence checks.
- `integration/`: end-to-end stage, orientation, tracking and Arabic scenarios.
- `fixtures/`: independent evaluation annotations.
- Regression cases are kept with the relevant unit or integration tests.

Live-camera trials are separate from CI; no camera opens during the standard test run.
