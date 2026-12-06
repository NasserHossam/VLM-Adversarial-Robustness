"""Experiment 11: EOT over a wider, randomised transform distribution.

Experiment 5 showed the EOT attack (Experiment 4) only partly survives stronger compression,
stronger downscaling, rotation and the messenger chain - none of which it trained on. Here the
attack continues from the Experiment 4 images, on the 20-image subset of Experiments 7-8, with
each EOT sample drawn from a continuous distribution that covers those cases:

  JPEG (quality 20-95, straight-through gradient), downscale (factor 0.25-0.75), rotation (+-8 deg),
  centre crop (60-95%), screenshot upscale (1.0-1.5), blur (sigma 0.5-1.5), brightness/saturation
  (+-25%), sensor noise (sigma 4/255), and a messenger-style chain (crop -> shrink -> JPEG).

Every CHECK_EVERY steps it checks a fixed panel of 10 draws and stops if it wins on all of them.
The images are then evaluated with the real PIL transforms: the 8 seen, the 8 held-out, the
strength sweep of Experiment 10, and 5 harder transforms outside even the wide distribution.

Usage: python attack_eot_wide.py [attack|eval|both]   (attack is resumable)
Output: results/adv_eot_wide.npz (not committed), results/step11_eot_wide.json,
        results/step11_eot_wide_table.md, results/eot_wide.log
"""
import io
import json
import math
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import EPSILON, RESULTS_DIR, SEED, set_seed
from data import load_test_set
from attack import ADV_FILE
from attack_vlm import VLM_ADV_FILE, loss_grad
from attack_eot import EOT_FILE, ALPHA, margin_ok, _resize, _blur
from models import VlmClassifier, to_tensor, to_uint8
from evaluate import evaluate, write_table
from transforms import TRANSFORMS, HELDOUT_TRANSFORMS
import defence

WIDE_FILE = RESULTS_DIR / "adv_eot_wide.npz"
OUT = RESULTS_DIR / "step11_eot_wide.json"
STEPS, K, CHECK_EVERY, PANEL = 30, 4, 5, 10


# ---------------- the wide distribution (differentiable; JPEG by straight-through) ----------------
def _jpeg_st(x, q):
    buf = io.BytesIO()
    Image.fromarray(to_uint8(x.detach())[0]).save(buf, format="JPEG", quality=int(q))
    real = torch.from_numpy(np.asarray(Image.open(buf).convert("RGB"))).permute(2, 0, 1)[None].float() / 255
    return x + (real - x).detach()


def _down(x, s):
    h, w = x.shape[-2:]
    return _resize(_resize(x, max(1, round(h * s)), max(1, round(w * s)), "bilinear"), h, w, "bilinear")


def _crop(x, frac):
    h, w = x.shape[-2:]
    ch, cw = round(h * frac), round(w * frac)
    t, l = (h - ch) // 2, (w - cw) // 2
    return _resize(x[..., t:t + ch, l:l + cw], h, w, "bicubic")


def _rotate(x, deg):
    a = math.radians(deg)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]], dtype=x.dtype)[None]
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return _crop(F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False), 0.85)


def _saturation(x, f):
    grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    return grey + f * (x - grey)


def sample_tf(rng):
    """One random transform: returns a function x -> x'."""
    kind = rng.choice(["jpeg", "down", "rotate", "crop", "screenshot", "blur", "colour", "noise", "chain", "none"])
    if kind == "jpeg":
        q = rng.integers(20, 96); return lambda x: _jpeg_st(x, q)
    if kind == "down":
        s = rng.uniform(0.25, 0.75); return lambda x: _down(x, s)
    if kind == "rotate":
        d = rng.uniform(-8, 8); return lambda x: _rotate(x, d)
    if kind == "crop":
        c = rng.uniform(0.6, 0.95); return lambda x: _crop(x, c)
    if kind == "screenshot":
        s = rng.uniform(1.0, 1.5)
        return lambda x: _resize(x, round(x.shape[-2] * s), round(x.shape[-1] * s), "bicubic")
    if kind == "blur":
        s = rng.uniform(0.5, 1.5); return lambda x: _blur(x, s)
    if kind == "colour":
        b, sat = rng.uniform(0.75, 1.25), rng.uniform(0.75, 1.25)
        return lambda x: _saturation(x * b, sat)
    if kind == "noise":
        g = int(rng.integers(1 << 30))
        return lambda x: x + torch.randn(x.shape, generator=torch.Generator().manual_seed(g)) * 4 / 255
    if kind == "chain":
        c, s, q = rng.uniform(0.8, 0.95), rng.uniform(0.5, 0.8), rng.integers(50, 91)
        return lambda x: _jpeg_st(_down(_crop(x, c), s).clamp(0, 1), q)
    return lambda x: x


def wide_one(vlm, x, x0, y, targeted, rng, panel):
    delta = (x0 - x).clamp(-EPSILON, EPSILON).requires_grad_(True)

    def wins(xa):
        with torch.no_grad():
            return all(margin_ok(vlm.diff_scores(tf(xa).clamp(0, 1)).float(), y, targeted) for tf in panel)

    if wins(x + delta):
        return (x + delta).detach(), 0, True
    for step in range(1, STEPS + 1):
        loss = 0
        for _ in range(K):
            s = vlm.diff_scores(sample_tf(rng)(x + delta).clamp(0, 1)).float()
            loss = loss + F.cross_entropy(s.unsqueeze(0), torch.tensor([y])) / K
        grad = loss_grad(vlm, loss, delta)
        delta = (delta + (-ALPHA if targeted else ALPHA) * grad.sign()).clamp(-EPSILON, EPSILON)
        delta = ((x + delta).clamp(0, 1) - x).detach().requires_grad_(True)
        if step % CHECK_EVERY == 0 and wins(x + delta):
            return (x + delta).detach(), step, True
    return (x + delta).detach(), STEPS, wins(x + delta)


def attack(vlm):
    set_seed()
    random.seed(0)
    rng = np.random.default_rng(SEED + 11)
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    eot = np.load(EOT_FILE)
    idx = defence.subset_indices()
    saved = dict(np.load(WIDE_FILE)) if WIDE_FILE.exists() else {}
    for mode in ("untargeted", "targeted"):
        adv = saved.get(mode, eot[mode].copy())
        done = saved.get(f"{mode}_done", np.zeros(len(images), dtype=bool))
        steps = saved.get(f"{mode}_steps", np.zeros(len(images), dtype=int))
        wins = saved.get(f"{mode}_wins", np.zeros(len(images), dtype=bool))
        for n, i in enumerate(idx):
            if done[i]:
                continue
            t0 = time.time()
            y = int(targets[i] if mode == "targeted" else labels[i])
            panel = [sample_tf(np.random.default_rng([SEED, int(i), k])) for k in range(PANEL)]
            xa, st, ok = wide_one(vlm, to_tensor(images[i:i + 1]), to_tensor(eot[mode][i:i + 1]), y,
                                  mode == "targeted", rng, panel)
            adv[i], steps[i], wins[i], done[i] = to_uint8(xa)[0], st, ok, True
            saved.update({mode: adv, f"{mode}_done": done, f"{mode}_steps": steps, f"{mode}_wins": wins})
            np.savez_compressed(WIDE_FILE, **saved)
            print(f"{time.strftime('%H:%M')} {mode} {n + 1}/{len(idx)} (image {i}): "
                  f"{'wins on the panel' if ok else 'not all'} after {st} steps ({time.time() - t0:.0f}s)", flush=True)


# ---------------- evaluation (real PIL transforms) ----------------
def _pil_jpeg(q):
    return lambda a: defence.jpeg_uint8(a, q)


def _pil_webp(q):
    def f(a):
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="WEBP", quality=q)
        return np.asarray(Image.open(buf).convert("RGB"))
    return f


def eval_transforms():
    import sweep
    ts = dict(TRANSFORMS)
    ts.update({k: v for k, v in HELDOUT_TRANSFORMS.items() if k != "none"})
    for fam, items in sweep.FAMILIES.items():
        for s, tf in items:
            ts[sweep.key(fam, s)] = tf
    # outside even the wide distribution
    ts["OUT jpeg_q10"] = _pil_jpeg(10)
    ts["OUT downscale_0.15"] = sweep.downscale(0.15)
    ts["OUT rotate_12"] = sweep.rotate(12)
    ts["OUT webp_q30"] = _pil_webp(30)
    ts["OUT messenger_x2"] = lambda a: HELDOUT_TRANSFORMS["messenger_chain"](HELDOUT_TRANSFORMS["messenger_chain"](a))
    return ts


def evaluate_all(vlm):
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    subset = np.zeros(len(images), dtype=bool)
    subset[defence.subset_indices()] = True
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    ts = eval_transforms()
    for name, path in (("SmolVLM-256M (EOT, 20 images)", EOT_FILE), ("SmolVLM-256M (wide EOT)", WIDE_FILE)):
        src = np.load(path)
        sets = {"clean": images, "untargeted": src["untargeted"], "targeted": src["targeted"]}
        res.setdefault(name, {})
        vlm.name = name
        for k, tf in ts.items():
            if k in res[name]:
                continue
            res[name][k] = evaluate(vlm, sets, labels, targets, subset=subset, transforms={k: tf})[k]
            OUT.write_text(json.dumps(res, indent=2))
    write_table(res, RESULTS_DIR / "step11_eot_wide_table.md")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    vlm = VlmClassifier()
    for p in vlm.model.parameters():
        p.requires_grad_(False)
    if what in ("attack", "both"):
        attack(vlm)
    if what in ("eval", "both"):
        evaluate_all(vlm)
