"""Fedora camera demo for T2."""

import argparse

import cv2 as cv
import numpy as np

from ar_wordsearch.grid.t2_cell_map import draw_cell_map
from ar_wordsearch.grid.t2_neighbor_map import highlight_neighbors, print_neighbor_information
from ar_wordsearch.grid.t2_pipeline import detect


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=3)
    parser.add_argument("--threshold", type=int, default=120)
    parser.add_argument("--warp-size", type=int, default=320)
    parser.add_argument("--max-grid-size", type=int, default=16)
    parser.add_argument("--cell-size", type=int, default=32)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 255:
        parser.error("Threshold must be between 0 and 255")

    cap = cv.VideoCapture(args.camera, cv.CAP_V4L2)
    r = c = 0

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {args.camera}")

        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera read failed")

            # Temporary input adapter until T1 integration.
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            _, binary = cv.threshold(gray, args.threshold, 255, cv.THRESH_BINARY_INV)

            log = []
            hit = detect(gray, binary, args.warp_size, args.max_grid_size, args.cell_size, log)

            label, color = "No grid", (0, 0, 255)

            if hit is not None:
                g = hit.grid
                r, c = min(r, g.rows - 1), min(c, g.cols - 1)

                label = f"{g.rows}x{g.cols}  score={hit.score:.2f}"
                color = (0, 255, 0)

                pts = np.rint(hit.corners_f).astype(np.int32)
                cv.polylines(frame, [pts], True, color, 3)

                for name, point in zip(("TL", "TR", "BR", "BL"), pts):
                    cv.putText(frame, name, tuple(point), 0, 0.6, color, 2)

            cv.putText(frame, label, (15, 30), 0, 0.7, color, 2)
            cv.imshow("T2 - Detection", frame)

            # Optional cell and neighbor visualization.
            if args.inspect:
                if hit is None:
                    view = np.zeros((320, 320, 3), np.uint8)
                    cv.putText(view, label, (15, 30), 0, 0.7, color, 2)
                else:
                    view = draw_cell_map(hit.grid, hit.cells)
                    highlight_neighbors(view, hit.cells, r, c)

                cv.imshow("T2 - Cells", view)

            key = chr(cv.waitKey(1) & 255).lower()

            if key in ("q", "\x1b"):
                break

            if key == "p":
                print(label, *log, sep="\n", flush=True)

            if hit is not None:
                r = max(0, min(hit.grid.rows - 1, r + (key == "s") - (key == "w")))
                c = max(0, min(hit.grid.cols - 1, c + (key == "d") - (key == "a")))

                if key == "m":
                    print_neighbor_information(hit.cells, r, c)

    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
