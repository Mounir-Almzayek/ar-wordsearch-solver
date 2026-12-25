# T2 · Run grid detection

Run these commands from the repository root on Linux. The demo uses V4L2 and needs a graphical desktop. Use the complete T2 branch with the refactored `scripts/t2/t2_main.py`, `t2_pipeline.py` and their companion modules.

## Set up once

Use an existing Python 3.11 environment or create one with Conda.

```bash
conda create -n computer_vision python=3.11
conda activate computer_vision
python -m pip install -r requirements.txt
```

If the environment already exists, skip the first command. Use the GUI build of OpenCV for live windows.

## Start a live session

Connect the phone over USB, start DroidCam on the phone and computer, and start the video feed. A regular Linux webcam also works.

```bash
conda activate computer_vision
v4l2-ctl --list-devices
```

On Fedora, install the device listing utility with `sudo dnf install v4l-utils` if needed. Find the capture device listed under DroidCam. For example, use index 3 for `/dev/video3`. Device numbers can change after restarting. Replace 3 below with your index.

```bash
python scripts/t2/t2_main.py --camera 3 --threshold 120
```

Show the full printed puzzle border to the camera. The detection window shows the accepted outline, geometric corner labels and dimensions. A red **No grid** means no candidate passed for the current frame.

For a second window showing cell indices and neighbors, run this instead.

```bash
python scripts/t2/t2_main.py --camera 3 --threshold 120 --inspect
```

Click an OpenCV image window before pressing keys. Press **P** to print candidate decisions in the terminal, **W/A/S/D** to move, **M** to print neighbors, and **Q** or **Esc** to exit. Navigation is visible with `--inspect`.

## Parameters

| Option | Default | Meaning |
| --- | ---: | --- |
| `--camera` | 3 | V4L2 capture device index |
| `--threshold` | 120 | Temporary inverse threshold, 0–255 |
| `--warp-size` | 320 | Initial square preview side in pixels, 64–1024 |
| `--max-grid-size` | 16 | Upper limit per axis. The minimum detected count is 8 |
| `--cell-size` | 32 | Square cell side in pixels, 8–128 |
| `--inspect` | off | Add the cell map window |

Keep the default maximum for assignment evaluation. For extended tests such as an 18×12 puzzle, append `--max-grid-size 24`. Dimensions are estimated independently.

## Troubleshooting

- **Cannot open camera** — Check the device index, start the DroidCam stream and close other camera consumers. For Android USB, check `adb devices` if the phone is missing.
- **No grid** — Press **P**. If there are zero quadrilaterals, check that the entire border is visible and move it away from glare or the DroidCam watermark. If a candidate was rejected, use the printed reason to investigate.
- **Missing module or unknown option** — Verify the branch and run `python scripts/t2/t2_main.py --help`. Older snapshots lack the final T2 modules.

## Team integration

For a local integration test from the project root, use `PYTHONPATH=scripts/t2 python`, then import `detect` from `t2_pipeline`. The current scripts use sibling imports. The package location and shared interface still need team agreement.

- **T1** supplies aligned uint8 grayscale and binary images at the same resolution, with white ink in the binary mask. Call `result = detect(gray, binary)` without starting the demo.
- **No detection** returns `None`. Skip downstream processing for that frame.
- **T3** reads `result.grid.image` and `result.cells[r][c].image`. Cell indices are zero-based. Neighbor pairs are in `cell.neighbors`.
- **T4/T5** use `result.corners_f`, `result.grid.H_f2g` and `result.grid.H_g2f`. The printed border may include padding outside the canonical cells. Update the pose for moving paper.

## Before opening a pull request

```bash
python -m pip install -r requirements-dev.txt
python -m compileall -q scripts/t2
python -m ruff check scripts/t2
python -m ruff format --check scripts/t2
python -m pytest -q
```

Record actual results, including any missing tests. Check both example puzzles, rotation, tilt, a blank surface and a page of text. Verify 3/5/8 neighbors at a corner, edge and interior cell. See [testing strategy](testing_strategy.md).
