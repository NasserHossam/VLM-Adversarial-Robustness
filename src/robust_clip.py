"""Experiment 12: a defence that changes the model - adversarially fine-tuned CLIP encoders.

Every defence so far changed the *input*. Here the vision encoder itself is made robust:
  - CLIP ViT-B/32 (LAION-2B)   the standard model, as the baseline (same base weights as the two below)
  - FARE4 ViT-B/32             unsupervised adversarial fine-tuning, L-inf 4/255 (Schlarmann et al., 2024)
  - TeCoA4 ViT-B/32            supervised adversarial fine-tuning, L-inf 4/255 (Mao et al., 2023)
Each is attacked white-box with the same PGD as Experiment 1 (100 steps, random start) at
eps = 4/255 (the radius they were trained for) and 8/255 (the budget used everywhere else), then
evaluated under the 8 everyday transforms.

Usage: python robust_clip.py [attack|eval|all]   (resumable per model and eps)
Output: results/robust_clip/adv_<model>_<eps>.npz (not committed), results/step12_robust_clip.json,
        results/step12_robust_clip_table.md
"""
import json
import sys
import time

import numpy as np
import open_clip
import torch
import torch.nn.functional as F

from config import RESULTS_DIR, CLASSES, DEVICE, set_seed
from data import load_test_set
from attack import ADV_FILE, pgd
from evaluate import evaluate, write_table, to_clip_size
from models import ClipClassifier, TEMPLATES, to_tensor, to_uint8

OUT_DIR = RESULTS_DIR / "robust_clip"
OUT_DIR.mkdir(exist_ok=True)
OUT = RESULTS_DIR / "step12_robust_clip.json"
MODELS = {
    "CLIP ViT-B/32 (LAION-2B)": ("ViT-B-32", "laion2b_s34b_b79k"),
    "FARE4 ViT-B/32": ("hf-hub:chs20/FARE4-ViT-B-32-laion2B-s34B-b79K", None),
    "TeCoA4 ViT-B/32": ("hf-hub:chs20/TeCoA4-ViT-B-32-laion2B-s34B-b79K", None),
}
EPS = {4: (4 / 255, 0.5 / 255), 8: (8 / 255, 1 / 255)}   # eps -> (budget, step size), 100 steps


class NamedClip(ClipClassifier):
    """ClipClassifier with any open_clip model (same zero-shot templates and preprocessing)."""

    def __init__(self, name, spec):
        self.name = name
        arch, pretrained = spec
        self.model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.model.eval().to(DEVICE)
        for p in self.model.parameters():
            p.requires_grad_(False)
        tok = open_clip.get_tokenizer(arch)
        with torch.no_grad():
            emb = torch.stack([
                F.normalize(self.model.encode_text(tok([t.format(c) for t in TEMPLATES]).to(DEVICE)), dim=-1).mean(0)
                for c in CLASSES])
        self.text_emb = F.normalize(emb, dim=-1)
        self.scale = self.model.logit_scale.exp().item()


def slug(name):
    return name.split()[0].lower()


def attack_model(clf, images, labels, targets, eps_key, batch=25):
    path = OUT_DIR / f"adv_{slug(clf.name)}_{eps_key}.npz"
    if path.exists():
        return dict(np.load(path))
    eps, alpha = EPS[eps_key]
    set_seed()
    out = {}
    for mode in ("untargeted", "targeted"):
        t0, advs = time.time(), []
        for i in range(0, len(images), batch):
            x = to_tensor(images[i:i + batch])
            y = torch.from_numpy(targets[i:i + batch] if mode == "targeted" else labels[i:i + batch]).long()
            advs.append(to_uint8(pgd(clf, x, y, mode == "targeted", eps=eps, alpha=alpha)))
        out[mode] = np.concatenate(advs)
        print(f"{clf.name} eps {eps_key}/255 {mode} done in {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(path, **out)
    return out


def main(what="all"):
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, spec in MODELS.items():
        todo = [e for e in EPS if f"{name}, eps {e}/255" not in res]
        if not todo:
            continue
        clf = NamedClip(name, spec)
        for e in todo:
            adv = attack_model(clf, images, labels, targets, e)
            if what in ("eval", "all"):
                sets = {"clean": images, "untargeted": adv["untargeted"], "targeted": adv["targeted"]}
                key = f"{name}, eps {e}/255"
                clf.name = key
                res[key] = evaluate(clf, sets, labels, targets, fit=to_clip_size)
                clf.name = name
                OUT.write_text(json.dumps(res, indent=2))
    write_table(res, RESULTS_DIR / "step12_robust_clip_table.md")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
