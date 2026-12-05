"""Step 4: EOT attack - white-box PGD on SmolVLM that is optimised THROUGH the everyday transforms.

Expectation Over Transformation (Athalye et al., 2018): each step averages the loss over
K randomly chosen transforms, so the perturbation is pushed to survive all of them.
Transforms are rebuilt in torch; JPEG is not differentiable, so it uses the real JPEG in the
forward pass and passes the gradient straight through (BPDA, Athalye et al., 2018).

Runs on a subset (N_PER_CLASS clean-correct images per class) because each step costs K
forward/backward passes. Saves after every image and resumes.
Output: results/adv_eot.npz, results/attack_eot.log
Usage: python attack_eot.py [untargeted|targeted|both]
"""
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import EPSILON, RESULTS_DIR, CLASSES, set_seed
from data import load_test_set
from attack import ADV_FILE
from attack_vlm import VLM_ADV_FILE, loss_grad
from models import VlmClassifier, to_tensor, to_uint8
from transforms import TRANSFORMS

EOT_FILE = RESULTS_DIR / "adv_eot.npz"
N_PER_CLASS = 4
STEPS = 20
ALPHA = 1 / 255
K = 4               # transforms sampled per step
CHECK_EVERY = 5     # check success under ALL transforms every few steps
MARGIN = 1.0


# ---- differentiable versions of transforms.py (x: (1, 3, H, W) in [0, 1]) ----
def _resize(x, h, w, mode):
    return F.interpolate(x, size=(h, w), mode=mode, align_corners=False,
                         antialias=mode != "nearest" and h < x.shape[-2])


def _jpeg_bpda(q):
    def f(x):
        real = torch.from_numpy(np.array(TRANSFORMS[f"jpeg_q{q}"](to_uint8(x.detach())[0])))
        real = real.permute(2, 0, 1).unsqueeze(0).float() / 255
        return x + (real - x).detach()          # forward: real JPEG, backward: identity
    return f


def _crop90(x):
    h, w = x.shape[-2:]
    ch, cw = round(h * 0.9), round(w * 0.9)
    t, l = (h - ch) // 2, (w - cw) // 2
    return _resize(x[..., t:t + ch, l:l + cw], h, w, "bicubic")


def _blur(x, sigma=1.0):
    r = 3
    k = torch.exp(-torch.arange(-r, r + 1, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).to(x.device)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)


TORCH_TRANSFORMS = {
    "none": lambda x: x,
    "jpeg_q95": _jpeg_bpda(95), "jpeg_q75": _jpeg_bpda(75), "jpeg_q50": _jpeg_bpda(50),
    "downscale_50": lambda x: _resize(_resize(x, x.shape[-2] // 2, x.shape[-1] // 2, "bilinear"),
                                      x.shape[-2], x.shape[-1], "bilinear"),
    "screenshot_125": lambda x: _resize(x, round(x.shape[-2] * 1.25), round(x.shape[-1] * 1.25), "bicubic"),
    "crop_90": _crop90,
    "blur_r1": _blur,
}


def margin_ok(scores, y, targeted):
    others = torch.cat([scores[:y], scores[y + 1:]])
    return ((scores[y] - others.max()) if targeted else (others.max() - scores[y])).item() > MARGIN


def wins_all(vlm, x, y, targeted):
    with torch.no_grad():
        return all(margin_ok(vlm.diff_scores(tf(x).clamp(0, 1)).float(), y, targeted)
                   for tf in TORCH_TRANSFORMS.values())


def eot_one(vlm, x, y, targeted, x0=None, steps=STEPS):
    """x0: optional starting image (to continue an earlier run) instead of a random start."""
    if x0 is None:
        delta = torch.empty_like(x).uniform_(-EPSILON, EPSILON)
    else:
        delta = (x0 - x).clamp(-EPSILON, EPSILON)
    delta = ((x + delta).clamp(0, 1) - x).requires_grad_(True)
    names = list(TORCH_TRANSFORMS)
    for step in range(1, steps + 1):
        loss = 0
        for name in random.sample(names, K):
            scores = vlm.diff_scores(TORCH_TRANSFORMS[name](x + delta).clamp(0, 1)).float()
            loss = loss + F.cross_entropy(scores.unsqueeze(0), torch.tensor([y])) / K
        grad = loss_grad(vlm, loss, delta)
        step_ = -ALPHA * grad.sign() if targeted else ALPHA * grad.sign()
        delta = (delta + step_).clamp(-EPSILON, EPSILON)
        delta = ((x + delta).clamp(0, 1) - x).detach().requires_grad_(True)
        if step % CHECK_EVERY == 0 and wins_all(vlm, x + delta, y, targeted):
            return (x + delta).detach(), step, True
    return (x + delta).detach(), steps, wins_all(vlm, x + delta, y, targeted)


def main(modes):
    set_seed()
    random.seed(0)
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    clean_pred = np.load(VLM_ADV_FILE)["clean_pred"]
    # fixed subset: first N_PER_CLASS clean-correct images of each class
    attacked = np.zeros(len(images), dtype=bool)
    for c in range(len(CLASSES)):
        idx = np.where((labels == c) & (clean_pred == labels))[0][:N_PER_CLASS]
        attacked[idx] = True
    vlm = VlmClassifier()
    for p in vlm.model.parameters():
        p.requires_grad_(False)
    saved = dict(np.load(EOT_FILE)) if EOT_FILE.exists() else {}
    saved["attacked"] = attacked
    for mode in modes:
        adv = saved.get(mode, images.copy())
        done = saved.get(f"{mode}_done", ~attacked)
        steps = saved.get(f"{mode}_steps", np.zeros(len(images), dtype=int))
        for i in np.where(~done)[0]:
            t0 = time.time()
            y = int(targets[i] if mode == "targeted" else labels[i])
            xa, n, ok = eot_one(vlm, to_tensor(images[i:i + 1]), y, mode == "targeted")
            adv[i], steps[i], done[i] = to_uint8(xa)[0], n, True
            saved.update({mode: adv, f"{mode}_done": done, f"{mode}_steps": steps})
            np.savez_compressed(EOT_FILE, **saved)
            print(f"{time.strftime('%H:%M')} {mode} {int(done[attacked].sum())}/{int(attacked.sum())}"
                  f" (image {i}): {'wins under all transforms' if ok else 'not all'} after {n} steps"
                  f" ({time.time() - t0:.0f}s)", flush=True)
    print("Done", flush=True)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "both"
    main(["untargeted", "targeted"] if arg == "both" else [arg])
