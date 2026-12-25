"""T3 template matching with one matrix product per letter instead of 104 OpenCV calls."""

import cv2
import numpy as np

from ar_wordsearch.one_thread import ACTIVE as ONE_THREAD
from ar_wordsearch.recognition.reader import Reader


def _normalized(images: np.ndarray) -> np.ndarray:
    """Flatten [N,H,W] images to rows with zero mean and unit length."""
    rows = images.reshape(len(images), -1).astype(np.float32)
    rows = rows - rows.mean(axis=1, keepdims=True)
    length = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.maximum(length, 1e-6)


def _dot_products(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """first @ second.T on the calling thread.

    NumPy is faster, but only when it was limited to one thread. OpenCV always uses one here.
    """
    if ONE_THREAD:
        return first @ second.T
    return cv2.gemm(first, second, 1, None, 0, flags=cv2.GEMM_2_T)


class FastReader(Reader):
    """Same letters, scores and rules as the T3 reader.

    TM_CCOEFF_NORMED of two images of equal size is the dot product of the images after
    removing their mean and scaling them to unit length. The templates are prepared once,
    so all of them are compared with a letter in a single product.
    """

    def __init__(self, *args, **options) -> None:
        super().__init__(*args, **options)
        self._rows = _normalized(np.stack(self.templates))

    def _fixed_scores(self, mask: np.ndarray) -> np.ndarray:
        return _dot_products(_normalized(mask[None]), self._rows)[0].astype(float)

    def _match_scores(self, mask: np.ndarray) -> np.ndarray:
        """Best score of every template over small shifts in both axes."""
        r = self.config.max_shift
        search = cv2.copyMakeBorder(mask, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
        windows = np.lib.stride_tricks.sliding_window_view(search, mask.shape)
        scores = _dot_products(_normalized(windows.reshape(-1, *mask.shape)), self._rows)
        return scores.max(axis=0).astype(float)
