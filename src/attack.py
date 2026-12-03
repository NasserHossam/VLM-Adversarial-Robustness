"""Step 1: craft L-inf PGD adversarial images on CLIP (white-box surrogate).

Two attacks on the same 100 images:
  untargeted - push CLIP away from the true class
  targeted   - pull CLIP towards a fixed random wrong class
Adversarial images are rounded to uint8, exactly as if saved to a PNG file.
Output: results/adv_images.npz, results/step1_attack.json
"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import (EPSILON, PGD_STEPS, PGD_STEP_SIZE, RESULTS_DIR, CLASSES, SEED,
                    set_seed)
from data import load_test_set
from models import ClipClassifier, to_tensor, to_uint8

ADV_FILE = RESULTS_DIR / "adv_images.npz"


def pgd(clf, x, y, targeted, eps=EPSILON, steps=PGD_STEPS, alpha=PGD_STEP_SIZE):
    """Standard L-inf PGD with a random start (Madry et al., 2018)."""
    delta = torch.empty_like(x).uniform_(-eps, eps)
    delta = ((x + delta).clamp(0, 1) - x).requires_grad_(True)
    for _ in range(steps):
        loss = F.cross_entropy(clf.logits(x + delta), y)
        grad, = torch.autograd.grad(loss, delta)
        step = -alpha * grad.sign() if targeted else alpha * grad.sign()
        delta = (delta + step).clamp(-eps, eps)
        delta = ((x + delta).clamp(0, 1) - x).detach().requires_grad_(True)
    return (x + delta).detach()


def main(batch=25):
    set_seed()
    images, labels = load_test_set()
    rng = np.random.default_rng(SEED)
    targets = (labels + rng.integers(1, len(CLASSES), len(labels))) % len(CLASSES)
    clf = ClipClassifier()
    out = {}
    for mode in ("untargeted", "targeted"):
        t0, advs = time.time(), []
        for i in range(0, len(images), batch):
            x = to_tensor(images[i:i + batch])
            y = torch.from_numpy(targets[i:i + batch] if mode == "targeted"
                                 else labels[i:i + batch]).long()
            advs.append(to_uint8(pgd(clf, x, y, targeted=(mode == "targeted"))))
            print(f"  {mode}: {i + batch}/{len(images)}")
        out[mode] = np.concatenate(advs)
        print(f"{mode} done in {time.time() - t0:.0f}s")

    np.savez_compressed(ADV_FILE, targets=targets, **out)
    linf = {m: int(np.abs(out[m].astype(int) - images.astype(int)).max()) for m in out}
    pred_u, pred_t = clf.predict(out["untargeted"]), clf.predict(out["targeted"])
    summary = {"epsilon_255": EPSILON * 255, "steps": PGD_STEPS, "linf_255": linf,
               "clip_untargeted_success": float((pred_u != labels).mean()),
               "clip_targeted_success": float((pred_t == targets).mean())}
    (RESULTS_DIR / "step1_attack.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
