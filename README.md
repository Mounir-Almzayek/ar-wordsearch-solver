# AR Word Search Solver

Real-time augmented reality word search solver using classical computer vision (Python, OpenCV, NumPy).

University of Damascus — Computer Vision course project. **Status: T1, word search and the T5 application code are implemented. T2, T3 and T4 are in review on their own branches.**

## Start here
- [Official assignment PDF](docs/assignment/CV_Final_Project_AR_WordSearch_Description.pdf)
- [Reference examples](data/examples/) and [verified manifest](docs/reference_manifest.md)
- [Engineering plan in Notion](https://app.notion.com/p/43471da3367981bf9c76d0cc2e5669d9) (requires separate access)
- [Team assignments](docs/team.md) and [GitHub issues](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/issues)
- [Contribution guide](CONTRIBUTING.md) and [agent instructions](AGENTS.md)

## Run
After the T2, T3 and T4 branches are merged:
```bash
python -m ar_wordsearch --source 0 --words data/words.txt
```
See [the application guide](docs/t5.md) for options, keys, measurements and known problems.

## Architecture
```text
Video → Preprocess → Grid Detection → Warp / Cells
        → Letter Recognition → Word Search → Solution Cache
        → AR Projection → Live Display
Tracking / state controller updates pose and manages re-detection.
```
See [repository structure](docs/architecture.md), [proposed contracts](docs/contracts.md), and [coordinate conventions](docs/coordinate_system.md). Shared interfaces must be agreed before implementation.

## Team workflow
Use Python 3.11 for team development. See [coding standards](docs/coding_standards.md), [Git workflow](docs/git_workflow.md), [testing and setup](docs/testing_strategy.md), [definition of done](docs/definition_of_done.md), and [project tracking](docs/project_management.md). Branch protection may not be enforced; follow PR review conventions.

## Constraints
Classical CV only; no trained ML/DL, OCR engines or ready-made grid recognition. Target 720p, median ≥15 FPS. Record AI assistance in AI_LOG.md. Do not use solution images as runtime inputs.

Measurements so far use generated scenes and the supplied images. Tests with a camera and a printed page are pending.
