import cv2
import numpy as np
import pytest

from ar_wordsearch.pipeline.t4_adapters import adapt_cell_readings
from ar_wordsearch.pipeline.voting import TemporalVoter
from ar_wordsearch.recognition.reader import Candidate, CellReading
from ar_wordsearch.search.solver import load_words, solve


def test_arabic_utf8_and_right_to_left(tmp_path):
    p = tmp_path / "words.txt"
    p.write_text(
        "\u0634\u0645\u0633\n\u0642\u0645\u0631\n\u0646\u062c\u0645\n\u0628\u062d\u0631\n\u0644\u064a\u0644\n",
        encoding="utf-8",
    )
    words = load_words(p)
    result = solve([list("\u0633\u0645\u0634")], words)
    assert result[0].status == "EXACT"
    assert result[0].hits[0].path == ((0, 2), (0, 1), (0, 0))


def test_arabic_temporal_voting():
    cell = CellReading((Candidate("\u0628", 1.0),), 1.0)
    obs = adapt_cell_readings(np.full((8, 8), cell, dtype=object))
    assert obs.visible.all()
    voter = TemporalVoter((8, 8))
    for _ in range(3):
        result = voter.update(obs.letters, obs.confidence, obs.visible, stable=True)
    assert result.supported and result.matrix[0][0] == "\u0628"


def test_arabic_reader_clean_templates():
    from ar_wordsearch.recognition.arabic.reader import ArabicReader
    from scripts.b1.preview import FAMILIES, ROOT

    reader = ArabicReader()
    for family in FAMILIES:
        for path in (ROOT / family / "full").glob("*.png"):
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 0)
            reading = reader.read_cell(image)
            assert reading.char == path.stem, (family, path.stem, reading)
            assert len(reading.candidates) == 3


def test_arabic_hud_draws_distinct_letters():
    from ar_wordsearch.ar.hud import arabic_word_mask

    a = arabic_word_mask("\u0634\u0645\u0633", 24)
    b = arabic_word_mask("\u0642\u0645\u0631", 24)
    assert a.shape == b.shape
    assert a.any() and b.any() and not np.array_equal(a, b)


def test_mixed_and_unsupported_word_lists(tmp_path):
    p = tmp_path / "words.txt"
    p.write_text("SUN\nMOON\nSKY\nSTAR\n\u0634\u0645\u0633", encoding="utf-8")
    assert load_words(p)[-1] == "\u0634\u0645\u0633"  # one page can mix alphabets
    p.write_text(
        "\u0634\u0645\u0633\n\u0642\u0645\u0631\n\u0646\u062c\u0645\n\u0628\u062d\u0631\n\u0623\u0631\u0636",
        encoding="utf-8",
    )
    assert load_words(p)[-1] == "\u0627\u0631\u0636"  # alef with hamza is read as alef
    p.write_text("SUN\nMOON\nSKY\nSTAR\nA-B", encoding="utf-8")
    with pytest.raises(ValueError, match="letters or digits"):
        load_words(p)


def test_detached_dot_count_and_position():
    from ar_wordsearch.recognition.arabic.reader import _describe

    # Synthetic clean components: same U-shaped body, one below, two above.
    image = np.full((96, 96), 255, np.uint8)
    cv2.ellipse(image, (48, 47), (28, 15), 0, 0, 180, 0, 5)
    below = image.copy()
    cv2.circle(below, (48, 74), 3, 0, -1)
    above = image.copy()
    cv2.circle(above, (40, 35), 3, 0, -1)
    cv2.circle(above, (55, 35), 3, 0, -1)
    b, a = _describe(below), _describe(above)
    assert b is not None and a is not None
    assert b.groups == 1 and b.position == (0, 0, 1)
    assert a.groups == 2 and a.position == (2, 0, 0)
    assert np.array_equal(a.body, b.body)


def test_arabic_hud_rejects_empty_or_invalid():
    from ar_wordsearch.ar.hud import _arabic_label, arabic_word_mask

    assert not _arabic_label("?")
    with pytest.raises(ValueError):
        arabic_word_mask("../", 24)
    with pytest.raises(ValueError):
        arabic_word_mask("\u0634", 0)
