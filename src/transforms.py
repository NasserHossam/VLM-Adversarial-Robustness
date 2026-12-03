"""Everyday image handling an adversarial image might go through before a model sees it.

Each transform takes and returns a uint8 (H, W, 3) array. All are deterministic.
"""
import io

import numpy as np
from PIL import Image, ImageFilter


def _jpeg(quality):
    def f(a):
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="JPEG", quality=quality)
        return np.asarray(Image.open(buf).convert("RGB"))
    return f


def downscale_half(a):
    """Thumbnail-style: shrink to 50% and blow back up."""
    h, w = a.shape[:2]
    img = Image.fromarray(a).resize((w // 2, h // 2), Image.BILINEAR)
    return np.asarray(img.resize((w, h), Image.BILINEAR))


def screenshot_125(a):
    """Screenshot of the image shown on a 125%-scaled Windows display (lossless PNG)."""
    h, w = a.shape[:2]
    return np.asarray(Image.fromarray(a).resize((round(w * 1.25), round(h * 1.25)), Image.BICUBIC))


def crop_90(a):
    """Slight crop (90% centre) and resize back, like a quick edit before sharing."""
    h, w = a.shape[:2]
    ch, cw = round(h * 0.9), round(w * 0.9)
    top, left = (h - ch) // 2, (w - cw) // 2
    img = Image.fromarray(a[top:top + ch, left:left + cw])
    return np.asarray(img.resize((w, h), Image.BICUBIC))


def blur(a):
    return np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(radius=1)))


TRANSFORMS = {
    "none": lambda a: a,
    "jpeg_q95": _jpeg(95),
    "jpeg_q75": _jpeg(75),
    "jpeg_q50": _jpeg(50),
    "downscale_50": downscale_half,
    "screenshot_125": screenshot_125,
    "crop_90": crop_90,
    "blur_r1": blur,
}
