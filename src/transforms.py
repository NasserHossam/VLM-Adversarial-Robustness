"""Everyday image handling an adversarial image might go through before a model sees it.

Each transform takes and returns a uint8 (H, W, 3) array. All are deterministic.
"""
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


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


# ---- held-out transforms: NOT used by the EOT attack (attack_eot.py) ----
# Stronger versions of the same families, a different codec, and new kinds of change.
def _webp(quality):
    def f(a):
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="WEBP", quality=quality)
        return np.asarray(Image.open(buf).convert("RGB"))
    return f


def downscale_third(a):
    """Stronger thumbnail: shrink to 1/3 and blow back up."""
    h, w = a.shape[:2]
    img = Image.fromarray(a).resize((w // 3, h // 3), Image.BILINEAR)
    return np.asarray(img.resize((w, h), Image.BILINEAR))


def rotate_5(a):
    """Rotate 5 degrees, then crop the centre 85% (removes the empty corners) and resize back."""
    h, w = a.shape[:2]
    rot = np.asarray(Image.fromarray(a).rotate(5, resample=Image.BICUBIC))
    ch, cw = round(h * 0.85), round(w * 0.85)
    top, left = (h - ch) // 2, (w - cw) // 2
    return np.asarray(Image.fromarray(rot[top:top + ch, left:left + cw]).resize((w, h), Image.BICUBIC))


def _enhance(kind, factor):
    def f(a):
        return np.asarray(getattr(ImageEnhance, kind)(Image.fromarray(a)).enhance(factor))
    return f


def sensor_noise(a, sigma=4.0):
    """Gaussian noise of 4/255, like a camera or re-capture (fixed seed per image content)."""
    rng = np.random.default_rng(int(a[::16, ::16].sum()))
    return np.clip(a + rng.normal(0, sigma, a.shape), 0, 255).round().astype(np.uint8)


def messenger_chain(a):
    """Crop 90%, shrink to 160 px (a chat-app preview) and save as JPEG 70."""
    h, w = a.shape[:2]
    small = Image.fromarray(crop_90(a)).resize((160, 160), Image.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=70)
    return np.asarray(Image.open(buf).convert("RGB").resize((w, h), Image.BICUBIC))


HELDOUT_TRANSFORMS = {
    "none": lambda a: a,
    "jpeg_q30": _jpeg(30),
    "webp_q75": _webp(75),
    "downscale_33": downscale_third,
    "rotate_5": rotate_5,
    "brightness_0.8": _enhance("Brightness", 0.8),
    "saturation_1.3": _enhance("Color", 1.3),
    "sensor_noise_4": sensor_noise,
    "messenger_chain": messenger_chain,
}
