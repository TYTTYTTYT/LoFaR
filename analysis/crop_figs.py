"""Crop the white border of figure PDFs to their visible content.  The content box is found on a 600 dpi render of the page's
CropBox (pixels lighter than 250/255 count as white); the PDF keeps its vectors, only its boxes change (pdfcrop --bbox), with a
margin of MARGIN pt.  Run after regenerating a figure; needs pdfinfo, pdftoppm and pdfcrop.

    python analysis/crop_figs.py <figures folder>/passkey.pdf ...
"""
import os, re, shutil, subprocess, sys, tempfile

import numpy as np
from PIL import Image

MARGIN, DPI = 0.5, 600


def crop_box(pdf):
    out = subprocess.run(["pdfinfo", "-box", pdf], capture_output=True, text=True, check=True).stdout
    x0, y0, x1, y1 = map(float, re.search(r"CropBox:\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", out).groups())
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-cropbox", "-r", str(DPI), "-png", "-singlefile", pdf, f"{d}/p"], check=True, capture_output=True)
        a = np.asarray(Image.open(f"{d}/p.png").convert("L"))
    ink = a < 250
    rows, cols = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    s = 72 / DPI
    left, right = x0 + cols[0] * s, x0 + (cols[-1] + 1) * s
    top, bottom = y1 - rows[0] * s, y1 - (rows[-1] + 1) * s          # PDF y grows upwards
    return (x0, y0, x1, y1), (max(x0, left - MARGIN), max(y0, bottom - MARGIN), min(x1, right + MARGIN), min(y1, top + MARGIN))


if __name__ == "__main__":
    for pdf in sys.argv[1:]:
        old, new = crop_box(pdf)
        cut = (new[0] - old[0], old[2] - new[2], new[1] - old[1], old[3] - new[3])
        tmp = pdf + ".crop.pdf"
        subprocess.run(["pdfcrop", "--bbox", " ".join(f"{v:.2f}" for v in new), pdf, tmp], check=True, capture_output=True)
        shutil.move(tmp, pdf)
        print(f"{os.path.basename(pdf)}: cut left {cut[0]:.1f} right {cut[1]:.1f} bottom {cut[2]:.1f} top {cut[3]:.1f} pt")
