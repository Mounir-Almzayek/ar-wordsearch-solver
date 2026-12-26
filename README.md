# AR Word Search Solver

Real-time augmented reality word search solver using classical computer vision (Python, OpenCV, NumPy).

University of Damascus — Computer Vision course project. **Status: integrated application on main; known-example phone-camera checks passed, full physical acceptance remains separate.**

## Start here
- [Project documentation and folder index](docs/README.md)
- [Development scripts by stage](scripts/README.md) and [test layout](tests/README.md)
- [Camera setup and phone-camera options](docs/camera_setup.md)
- [Official assignment PDF](docs/assignment/CV_Final_Project_AR_WordSearch_Description.pdf)
- [Reference examples](data/examples/) and [verified manifest](docs/reference_manifest.md)
- [Engineering plan in Notion](https://app.notion.com/p/43471da3367981bf9c76d0cc2e5669d9) (requires separate access)
- [Team assignments](docs/team.md) and [GitHub issues](https://github.com/Mounir-Almzayek/ar-wordsearch-solver/issues)
- [Contribution guide](CONTRIBUTING.md) and [agent instructions](AGENTS.md)

## Run
From the repository root:
```bash
python -m ar_wordsearch --source 0 --words data/words.txt
```
For a source that already supplies reversed text, add `--input-mirrored`; `--mirror` (`m`) independently flips only the display.

For Arabic isolated-letter puzzles, use `--words data/words_ar.txt`. See [B1 Arabic support](docs/stages/b1/b1.md) for a printable demo, measurements and limitations.

See [the application guide](docs/stages/t5/t5.md) for options, keys, measurements and known problems.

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

The integration candidate uses OpenCV with one worker thread by default (override with `--opencv-threads`). See [integration verification](docs/integration-verification.md) for controlled results and outstanding physical-camera acceptance.
