# T3 letter templates

104 grayscale PNG cells, dark on white. Source files from the local Matplotlib mpl-data/fonts/ttf distribution, named after each directory plus .ttf. DejaVuSans-Bold, DejaVuSansMono-BoldOblique and DejaVuSerif use the notices in LICENSE_DEJAVU. STIXGeneral uses SIL OFL 1.1 in LICENSE_STIX. No font binaries included.

Offline asset preparation used Pillow FreeType at 80 px on 128 by 128 white L canvases. For each uppercase ASCII letter measure textbbox at origin (l,t,r,b), then draw black text at ((128-l-r)//2,(128-t-b)//2). No Pillow or Matplotlib imports are needed by the project. OpenCV reads these PNGs just like cell crops.

## Digits and more Arabic fonts

digits/ holds 0-9 in the four fonts above, digits_arabic/ holds the Arabic-Indic digits in DejaVuSans, Amiri and NotoNaskhArabic, and arabic/ also has the 28 letters in DejaVuSans and NotoSansArabic. Same recipe as above, from the Ubuntu font packages. DejaVu uses LICENSE_DEJAVU; Amiri and Noto use SIL OFL 1.1. ar_wordsearch/pipeline/mixed.py reads them.
