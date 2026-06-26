"""Utility: extract evenly-spaced frames from the GIFs into static contact sheets.

Useful for previewing the animations in a README or terminal that cannot play GIFs.
"""
import os

from PIL import Image, ImageSequence

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")


def contact_sheet(gif_path, out_path, n=6, cols=6):
    gif = Image.open(gif_path)
    frames = [f.copy().convert("RGB") for f in ImageSequence.Iterator(gif)]
    total = len(frames)
    idxs = [int(i * (total - 1) / (n - 1)) for i in range(n)]
    picks = [frames[i] for i in idxs]
    w, h = picks[0].size
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for j, fr in enumerate(picks):
        r, c = divmod(j, cols)
        sheet.paste(fr, (c * w, r * h))
    sheet.save(out_path)
    print(f"{out_path}  ({total} frames -> {n} shown)")


if __name__ == "__main__":
    contact_sheet(os.path.join(OUTPUT_DIR, "ig_image_path.gif"),
                  os.path.join(OUTPUT_DIR, "sheet_image_path.png"), n=6, cols=6)
    contact_sheet(os.path.join(OUTPUT_DIR, "ig_nsteps.gif"),
                  os.path.join(OUTPUT_DIR, "sheet_nsteps.png"), n=6, cols=6)
