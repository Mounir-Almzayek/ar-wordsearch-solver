# Repository structure

The detailed design is maintained in [Notion](https://app.notion.com/p/43471da3367981bf9c76d0cc2e5669d9). This document records directory ownership only. No algorithm, data contract, or runtime is implemented yet.

| Area | Intended responsibility |
| --- | --- |
| ar_wordsearch/video/ | T1 video sources, preprocessing, quality |
| ar_wordsearch/grid/ | T2 detection, geometry, dimensions, cells |
| ar_wordsearch/recognition/ | T3 glyphs, templates, matching, orientation |
| ar_wordsearch/search/ | Word loading, exact and tolerant search |
| ar_wordsearch/tracking/ | T4 optical flow, pose, occlusion, identity |
| ar_wordsearch/pipeline/ | Shared orchestration, state and cache |
| ar_wordsearch/ar/ | T5 canvas, projection, HUD |
| ar_wordsearch/metrics/ | Timing and evaluation |
| assets/templates/ | Generated glyphs and font manifest |
| data/ | Source examples, captures, ground truth |
| scripts/ | Future development and evaluation utilities |
| tests/ | Fixtures, unit, integration and regression tests |
| results/ | Generated measurements, not committed by default |
| optional_t6/ | Optional separate NumPy tasks |

Shared top-level files such as contracts.py, config.py, cli.py and __main__.py are reserved for later team implementation. Empty directories are tracked via markers; no fake implementations are included.
