# B1 — Isolated Arabic template candidates

Four families × 28 base letters, including dots. Each full/ directory uses one Unicode base letter as the PNG filename. Amiri, Noto Naskh Arabic, Noto Kufi Arabic and Aref Ruqaa. The full templates retain every dot.

Each original Google Fonts TTF was rasterized offline with Pillow 12.0.0 and FreeType at 80 pixels per em, normal upright weight 400, using the default axes. Each glyph was drawn alone, with its full nonwhite bounding box centered in a 128 by 128 white grayscale cell. No per-letter scaling. Read metadata.json for code points, source directories, versions and original font checksums. OFL.txt in each family directory accompanies the source attribution. No runtime dependencies or font binaries added.


## Detached component review

Run `python -m ar_wordsearch.recognition.arabic.preview` from the checkout. Generated masks and audit.csv go under results/arabic. The bodies and dots masks have white foreground on black in the input coordinates. Overlay colors are blue for the body and orange for detached marks.

Otsu and eight-connected components isolate the largest interior shape. Ignore tiny specks. Keep concave inner marks such as the small kaf shape with the body, using a solidity threshold of 0.78. This is a heuristic tuned on clean glyphs. The number of detached components is not a count of linguistic dots.

The audit checks only presence versus absence of detached marks. 109/112 agreed, including 57/60 dotted and 52/52 undotted letters. Aref Ruqaa sheen, qaf and noon form single components. Do not infer an undotted letter from an empty mask in that style. No camera or recognition accuracy is claimed.
