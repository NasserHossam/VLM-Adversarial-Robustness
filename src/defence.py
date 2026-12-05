"""Step 7: a randomized-transform defence, and an adaptive attack that knows about it.

Defence (in the style of Xie et al., 2018 and Guo et al., 2018): before SmolVLM sees an image,
shrink it by a random factor in [0.70, 1.0], paste it at a random place on a grey 224x224 canvas,
and JPEG-compress it at a random quality in [40, 85]. This is done R = 5 times with fresh
randomness; the 10 class scores are averaged and the top class is the prediction.

Attacks evaluated against it, on a 20-image subset (2 per class, from the EOT subset):
- plain white-box PGD (attack_vlm.py)        - never saw any transform
- EOT over the 8 fixed transforms (attack_eot.py)
- adaptive EOT: EOT over the defence's own random distribution (this file), starting from the
  EOT image above, same L-inf 8/255 budget. JPEG uses straight-through gradients (BPDA).
Output: results/adv_adaptive.npz, results/attack_adaptive.log,
        results/step7_defence.json, results/step7_defence_table.md
With `qwen` as the second argument the same experiment runs on Qwen2.5-VL-3B (GPU), on the first
2 images per class of Qwen's own EOT subset; output goes to results/qwen/ (qwen_defence*.json/md).
Usage: python defence.py [attack|eval|both] [smolvlm|qwen]
"""
import io
import json
import random
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import EPSILON, RESULTS_DIR, CLASSES, SEED, set_seed
from data import load_test_set
from attack import ADV_FILE
from attack_vlm import VLM_ADV_FILE, loss_grad
from attack_eot import EOT_FILE, margin_ok
from models import VlmClassifier, to_tensor, to_uint8

ADAPTIVE_FILE = RESULTS_DIR / "adv_adaptive.npz"
OUT = RESULTS_DIR / "step7_defence.json"
TABLE = RESULTS_DIR / "step7_defence_table.md"
WB_FILE = VLM_ADV_FILE
SUBSET_FROM = EOT_FILE          # the attacked images come from this EOT run
N_PER_CLASS = 2
R = 5                       # random draws per defended prediction
SCALE = (0.70, 1.0)
QUALITY = (40, 85)
STEPS, ALPHA, K, CHECK_EVERY = 20, 1 / 255, 4, 5


def use_qwen():
    """Point every path at the Qwen2.5-VL-3B results (results/qwen/)."""
    global ADAPTIVE_FILE, OUT, TABLE, WB_FILE, SUBSET_FROM
    q = RESULTS_DIR / "qwen"
    ADAPTIVE_FILE, OUT, TABLE = q / "adv_qwen_adaptive.npz", q / "qwen_defence.json", q / "qwen_defence_table.md"
    WB_FILE, SUBSET_FROM = q / "adv_qwen.npz", q / "adv_qwen_eot.npz"


def subset_indices():
    """First N_PER_CLASS images of each class within the EOT subset."""
    eot = np.load(SUBSET_FROM)
    _, labels = load_test_set()
    idx = np.where(eot["attacked"])[0]
    return np.array([i for c in range(len(CLASSES)) for i in idx[labels[idx] == c][:N_PER_CLASS]])


def sample_params(rng):
    s = rng.uniform(*SCALE)
    return {"s": s, "top": rng.uniform(), "left": rng.uniform(), "q": int(rng.integers(QUALITY[0], QUALITY[1] + 1))}


def resize_pad(x, p):
    """x: (1, 3, H, W) in [0, 1]; differentiable."""
    h, w = x.shape[-2:]
    nh, nw = round(h * p["s"]), round(w * p["s"])
    small = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    top, left = int(p["top"] * (h - nh)), int(p["left"] * (w - nw))
    return F.pad(small, (left, w - nw - left, top, h - nh - top), value=0.5)


def jpeg_uint8(a, q):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=q)
    return np.asarray(Image.open(buf).convert("RGB"))


def defend_torch(x, p):
    """Differentiable defence for the attacker: real JPEG forward, identity gradient (BPDA)."""
    y = resize_pad(x, p)
    real = torch.from_numpy(jpeg_uint8(to_uint8(y.detach())[0], p["q"])).permute(2, 0, 1)
    return y + (real.unsqueeze(0).float() / 255 - y).detach()


def defend_uint8(a, p):
    """The deployed defence: uint8 image in, uint8 image out."""
    return jpeg_uint8(to_uint8(resize_pad(to_tensor(a[None]), p))[0], p["q"])


def defended_predict(vlm, a):
    """Average class scores over R random draws. The randomness depends on the image bytes,
    so it is fixed for a given image but unknown to the attacker."""
    rng = np.random.default_rng([SEED, zlib.crc32(a.tobytes())])
    s = np.mean([vlm.scores(Image.fromarray(defend_uint8(a, sample_params(rng)))) for _ in range(R)], axis=0)
    return int(s.argmax())


# ---------------- adaptive attack ----------------
def adaptive_one(vlm, x, x0, y, targeted, rng):
    """x: clean image, x0: starting image (EOT result). EOT over the defence distribution."""
    delta = (x0 - x).clamp(-EPSILON, EPSILON).requires_grad_(True)

    def wins(xa):            # mean score over 6 fresh draws, like the defence's averaging
        with torch.no_grad():
            s = torch.stack([vlm.diff_scores(defend_torch(xa, sample_params(rng)).clamp(0, 1)).float()
                             for _ in range(6)]).mean(0)
        return margin_ok(s, y, targeted)

    if wins(x + delta):
        return (x + delta).detach(), 0, True
    for step in range(1, STEPS + 1):
        loss = 0
        for _ in range(K):
            s = vlm.diff_scores(defend_torch(x + delta, sample_params(rng)).clamp(0, 1)).float()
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
    rng = np.random.default_rng(SEED + 7)
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    eot = np.load(SUBSET_FROM)
    idx = subset_indices()
    saved = dict(np.load(ADAPTIVE_FILE)) if ADAPTIVE_FILE.exists() else {}
    saved["subset"] = idx
    for mode in ("untargeted", "targeted"):
        adv = saved.get(mode, images.copy())
        done = saved.get(f"{mode}_done", np.zeros(len(images), dtype=bool))
        steps = saved.get(f"{mode}_steps", np.zeros(len(images), dtype=int))
        for i in idx:
            if done[i]:
                continue
            t0 = time.time()
            y = int(targets[i] if mode == "targeted" else labels[i])
            xa, n, ok = adaptive_one(vlm, to_tensor(images[i:i + 1]), to_tensor(eot[mode][i:i + 1]),
                                     y, mode == "targeted", rng)
            adv[i], steps[i], done[i] = to_uint8(xa)[0], n, True
            saved.update({mode: adv, f"{mode}_done": done, f"{mode}_steps": steps})
            np.savez_compressed(ADAPTIVE_FILE, **saved)
            print(f"{time.strftime('%H:%M')} {mode} {int(done[idx].sum())}/{len(idx)} (image {i}): "
                  f"{'wins' if ok else 'not yet'} after {n} steps ({time.time() - t0:.0f}s)", flush=True)


# ---------------- evaluation ----------------
def evaluate(vlm):
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    idx = subset_indices()
    sources = {"Plain white-box PGD": np.load(WB_FILE), "EOT (8 fixed transforms)": np.load(SUBSET_FROM),
               "Adaptive EOT (defence's own randomness)": np.load(ADAPTIVE_FILE)}
    t0 = time.time()
    clean = np.array([defended_predict(vlm, images[i]) for i in idx])
    ok = clean == labels[idx]
    res = {"n_images": len(idx), "clean_acc_defended": float(ok.mean()), "n_clean_correct": int(ok.sum()),
           "attacks": {}}
    print(f"clean accuracy with defence: {ok.mean():.0%} ({time.time() - t0:.0f}s)", flush=True)
    for name, src in sources.items():
        t0 = time.time()
        unt = np.array([defended_predict(vlm, src["untargeted"][i]) for i in idx])
        tgt = np.array([defended_predict(vlm, src["targeted"][i]) for i in idx])
        res["attacks"][name] = {"untargeted_success": float((unt[ok] != labels[idx][ok]).mean()),
                                "targeted_success": float((tgt[ok] == targets[idx][ok]).mean())}
        print(f"{name}: {res['attacks'][name]} ({time.time() - t0:.0f}s)", flush=True)
        OUT.write_text(json.dumps(res, indent=2))
    lines = [f"Randomized defence (resize {SCALE[0]}-{SCALE[1]} + random pad + JPEG q{QUALITY[0]}-{QUALITY[1]}, "
             f"{R} draws averaged). {len(idx)} images; clean accuracy with defence "
             f"{100 * res['clean_acc_defended']:.0f}% ({res['n_clean_correct']} images used below).", "",
             "| Attack | Untargeted success | Targeted success |", "|---|---|---|"]
    for name, r in res["attacks"].items():
        lines.append(f"| {name} | {100 * r['untargeted_success']:.0f}% | {100 * r['targeted_success']:.0f}% |")
    TABLE.write_text("\n".join(lines) + "\n")
    print(f"Saved {OUT}", flush=True)


def load_model(model):
    if model == "qwen":
        from qwen_vlm import QwenClassifier
        use_qwen()
        vlm = QwenClassifier()
        vlm.loss_scale = 1024.0       # fp16: keep small gradients from underflowing (see run_qwen.py fp16-check)
        return vlm
    return VlmClassifier()


def main(what, model="smolvlm"):
    vlm = load_model(model)
    for p in vlm.model.parameters():
        p.requires_grad_(False)
    if what in ("attack", "both"):
        attack(vlm)
    if what in ("eval", "both"):
        evaluate(vlm)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "both", sys.argv[2] if len(sys.argv) > 2 else "smolvlm")
