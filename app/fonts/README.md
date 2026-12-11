# Fonts

`cv2.putText` cannot draw Chinese characters, so plate strings are rendered with Pillow and
Noto Sans SC (SIL Open Font License 1.1). The font file is not committed; fetch it with

    make font        # or: python scripts/download_font.py

Without it the GUI still works, but province characters on images render as boxes.
