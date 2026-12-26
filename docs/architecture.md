# Repository structure

The five stages are integrated in the main application. The original course assignment and the team design history remain in their original locations.

| Area | Responsibility |
| --- | --- |
| ar_wordsearch/video/ | T1 video sources, preprocessing and quality |
| ar_wordsearch/grid/ | T2 detection, perspective, dimensions and cells |
| ar_wordsearch/recognition/ | T3 glyphs, templates and orientation; Arabic B1 under arabic/ |
| ar_wordsearch/search/ | Word loading, exact and tolerant search |
| ar_wordsearch/tracking/ | T4 optical flow, pose, occlusion, identity |
| ar_wordsearch/pipeline/ | Shared orchestration, state, reading and cache |
| ar_wordsearch/ar/ | T5 canvas, projection and HUD |
| ar_wordsearch/metrics/ | Timing and evaluation |
| assets/templates/ | English and Arabic templates with font attribution |
| data/ | Original examples, word lists and local captures |
| scripts/ | T1–T5 and B1 diagnostic tools, grouped by stage |
| tests/ | Unit tests grouped by subsystem, integration tests and fixtures |
| docs/ | Specifications, stage guides under stages/, verified evidence |
| results/ | Local generated measurements and submission copies (ignored by Git) |

The application entry point is `python -m ar_wordsearch`; CLI wiring lives in `cli.py` and `pipeline/stages.py`. See [the project index](README.md) for stage-specific commands and output locations. Do not move template/data folders or the original assignment files without checking their callers and manifest.
