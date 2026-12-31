# Fonts

`cv2.putText` cannot draw Chinese characters, so plate strings are rendered with Pillow and
Noto Sans SC (SIL Open Font License 1.1). The font file is not committed; fetch it with

    make font        # or: python scripts/download_font.py

Without it the GUI still works, but province characters on images render as boxes.

## German plate typeface

Synthetic German plates are drawn with GL-Nummernschild by Gutenberg Labo, a copy of the official FE
typeface in the normal and the narrow cut. Its readme allows use, copying and distribution, "either
commercially and noncommercially". It is not committed; fetch it with

    python scripts/fetch_open_data.py font

Without it the generator falls back to DejaVu Sans Bold, which looks unlike a real German plate.
