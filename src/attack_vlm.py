"""Step 3: white-box L-inf PGD directly on SmolVLM (gradients through the whole VLM).

Same 100 images, same epsilon and same targets as the CLIP attack. Only images SmolVLM
answers correctly when clean are attacked; the rest are stored unchanged (they are
excluded from attack success anyway). Early stop once the attack wins by a margin, so it
also survives uint8 rounding and the real (Lanczos) resize in the processor.

Saves after EVERY image and resumes from where it stopped.
Output: results/adv_vlm.npz, results/attack_vlm.log (progress)
Usage: python attack_vlm.py [untargeted|targeted|both] [full]
full: no early stop, FULL_STEPS steps on every image - a full-strength plain attack, to check how much
of the minimal attack's fragility comes from stopping early. Output: results/adv_vlm_full.npz
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import EPSILON, RESULTS_DIR, set_seed
from data import load_test_set
from attack import ADV_FILE
from models import VlmClassifier, to_tensor, to_uint8

VLM_ADV_FILE = RESULTS_DIR / "adv_vlm.npz"
STEPS = 40
VLM_FULL_FILE = RESULTS_DIR / "adv_vlm_full.npz"
FULL_STEPS = 100            # as many as the CLIP attack (config.PGD_STEPS)
ALPHA = 1 / 255
MARGIN = 1.0   # stop once the wrong / target answer leads by this much log-probability


def won(scores, y, targeted):
    if targeted:
        others = torch.cat([scores[:y], scores[y + 1:]])
        return (scores[y] - others.max()).item() > MARGIN
    others = torch.cat([scores[:y], scores[y + 1:]])
    return (others.max() - scores[y]).item() > MARGIN


def loss_grad(vlm, loss, delta):
    """Gradient of loss w.r.t. delta. A model can set `loss_scale` (fp16 models): the loss is
    multiplied before the backward pass so tiny gradients do not underflow to zero. Only the sign
    of the gradient is used, so the scale changes nothing else."""
    grad, = torch.autograd.grad(loss * getattr(vlm, "loss_scale", 1.0), delta)
    return torch.nan_to_num(grad)


def pgd_one(vlm, x, y, targeted, steps=STEPS, early_stop=True):
    """Returns (adversarial x, steps used, success under the differentiable model)."""
    delta = torch.empty_like(x).uniform_(-EPSILON, EPSILON)
    delta = ((x + delta).clamp(0, 1) - x).requires_grad_(True)
    for step in range(1, steps + 1):
        scores = vlm.diff_scores(x + delta).float()
        if early_stop and won(scores.detach(), y, targeted):
            return (x + delta).detach(), step - 1, True
        loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([y], device=scores.device))
        grad = loss_grad(vlm, loss, delta)
        step_ = -ALPHA * grad.sign() if targeted else ALPHA * grad.sign()
        delta = (delta + step_).clamp(-EPSILON, EPSILON)
        delta = ((x + delta).clamp(0, 1) - x).detach().requires_grad_(True)
    with torch.no_grad():
        ok = won(vlm.diff_scores(x + delta).float(), y, targeted)
    return (x + delta).detach(), steps, ok


def main(modes, full=False):
    out = VLM_FULL_FILE if full else VLM_ADV_FILE
    set_seed()
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    vlm = VlmClassifier()
    for p in vlm.model.parameters():
        p.requires_grad_(False)
    saved = dict(np.load(out)) if out.exists() else {}
    if "clean_pred" not in saved:
        print("Predicting clean images ...", flush=True)
        saved["clean_pred"] = vlm.predict(images)
    for mode in modes:
        adv = saved.get(mode, images.copy())
        done = saved.get(f"{mode}_done", np.zeros(len(images), dtype=bool))
        steps = saved.get(f"{mode}_steps", np.zeros(len(images), dtype=int))
        for i in range(len(images)):
            if done[i]:
                continue
            t0 = time.time()
            msg = "skipped (wrong when clean)"
            if saved["clean_pred"][i] == labels[i]:
                y = int(targets[i] if mode == "targeted" else labels[i])
                xa, n, ok = pgd_one(vlm, to_tensor(images[i:i + 1]), y, mode == "targeted",
                                   **(dict(steps=FULL_STEPS, early_stop=False) if full else {}))
                adv[i], steps[i] = to_uint8(xa)[0], n
                msg = f"{'success' if ok else 'fail'} after {n} steps"
            done[i] = True
            saved.update({mode: adv, f"{mode}_done": done, f"{mode}_steps": steps})
            np.savez_compressed(out, **saved)
            print(f"{time.strftime('%H:%M')} {mode} {i + 1}/{len(images)}: {msg} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print("Done", flush=True)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "both"
    main(["untargeted", "targeted"] if arg == "both" else [arg], full="full" in sys.argv[2:])
