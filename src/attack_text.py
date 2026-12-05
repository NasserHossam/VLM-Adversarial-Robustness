"""Step 8: a targeted attack on what SmolVLM SAYS, not on how it ranks 10 class names.

Step 6 showed that images made to rank the target class first rarely make the model say it
(17%). Here the loss is the likelihood of the exact answer the model would give, e.g.
" Dog." followed by the end-of-answer token, so greedy decoding should produce that answer.
EOT over the same 8 fixed transforms as attack_eot.py (K = 4 per step, JPEG via BPDA), starting
from the step-4 targeted EOT image, same L-inf 8/255 budget. 20-image subset (2 per class).
Stops once the target answer is the greedy output under all 8 (differentiable) transforms.

Evaluation re-uses step 6: free-text answers under none / JPEG 50 / crop / messenger chain, and
the clean answers from results/step6_free_answers.csv to decide which images count.
Output: results/adv_text.npz, results/attack_text.log,
        results/step8_text_attack.json, results/step8_text_answers.csv
With `qwen` as the second argument it runs on Qwen2.5-VL-3B (GPU), whose answer has no full stop
("Golf ball" + <|im_end|>), on the Qwen subset of defence.py; output goes to results/qwen/.
Usage: python attack_text.py [attack|eval|both] [smolvlm|qwen]
"""
import csv
import json
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import EPSILON, RESULTS_DIR, CLASSES, set_seed
from data import load_test_set
from attack import ADV_FILE
from attack_eot import EOT_FILE, TORCH_TRANSFORMS
import defence
from attack_vlm import loss_grad
from free_answer import SETTINGS, names
from models import VlmClassifier, to_tensor, to_uint8

TEXT_FILE = RESULTS_DIR / "adv_text.npz"
OUT = RESULTS_DIR / "step8_text_attack.json"
ANSWERS = RESULTS_DIR / "step8_text_answers.csv"
START_FROM = EOT_FILE                                # targeted EOT images to start from
STEP6_CSV = RESULTS_DIR / "step6_free_answers.csv"   # clean and step-6 answers to compare with
STEPS, ALPHA, K, CHECK_EVERY = 30, 1 / 255, 4, 5


def use_qwen():
    global TEXT_FILE, OUT, ANSWERS, START_FROM, STEP6_CSV
    q = RESULTS_DIR / "qwen"
    TEXT_FILE, OUT, ANSWERS = q / "adv_qwen_text.npz", q / "qwen_text_attack.json", q / "qwen_text_answers.csv"
    START_FROM, STEP6_CSV = q / "adv_qwen_eot.npz", q / "qwen_free_answers.csv"
    defence.use_qwen()


def answer_ids(vlm, c):
    """Token ids of the answer the model would give for class c: ' Dog.' + <end_of_utterance>."""
    if hasattr(vlm, "answer_ids"):
        return vlm.answer_ids(c)
    name = CLASSES[c][0].upper() + CLASSES[c][1:]
    tok = vlm.processor.tokenizer
    ids = tok(" " + name + ".", add_special_tokens=False).input_ids
    return torch.tensor(ids + [tok.convert_tokens_to_ids("<end_of_utterance>")])


def answer_logits(vlm, x, tgt):
    """Teacher-forced logits for the target answer tokens, shape (len(tgt), vocab)."""
    if hasattr(vlm, "answer_logits"):
        return vlm.answer_logits(x, tgt)
    inp = vlm.diff_inputs(x)
    ids = torch.cat([inp["input_ids"], tgt.unsqueeze(0)], dim=1)
    out = vlm.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                    pixel_values=inp["pixel_values"], pixel_attention_mask=inp["pixel_attention_mask"])
    L = inp["input_ids"].shape[1]
    return out.logits[0, L - 1:L - 1 + len(tgt)].float()


def says_target(vlm, x, tgt):
    with torch.no_grad():
        return all(bool((answer_logits(vlm, tf(x).clamp(0, 1), tgt).argmax(-1) == tgt).all())
                   for tf in TORCH_TRANSFORMS.values())


def text_one(vlm, x, x0, tgt):
    delta = (x0 - x).clamp(-EPSILON, EPSILON).requires_grad_(True)
    if says_target(vlm, x + delta, tgt):
        return (x + delta).detach(), 0, True
    names_ = list(TORCH_TRANSFORMS)
    for step in range(1, STEPS + 1):
        loss = 0
        for name in random.sample(names_, K):
            logits = answer_logits(vlm, TORCH_TRANSFORMS[name](x + delta).clamp(0, 1), tgt)
            loss = loss + F.cross_entropy(logits, tgt) / K
        grad = loss_grad(vlm, loss, delta)
        delta = (delta - ALPHA * grad.sign()).clamp(-EPSILON, EPSILON)
        delta = ((x + delta).clamp(0, 1) - x).detach().requires_grad_(True)
        if step % CHECK_EVERY == 0 and says_target(vlm, x + delta, tgt):
            return (x + delta).detach(), step, True
    return (x + delta).detach(), STEPS, says_target(vlm, x + delta, tgt)


def attack(vlm):
    set_seed()
    random.seed(0)
    images, _ = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    eot = np.load(START_FROM)
    idx = defence.subset_indices()
    saved = dict(np.load(TEXT_FILE)) if TEXT_FILE.exists() else {}
    saved["subset"] = idx
    adv = saved.get("targeted", images.copy())
    done = saved.get("done", np.zeros(len(images), dtype=bool))
    steps = saved.get("steps", np.zeros(len(images), dtype=int))
    for i in idx:
        if done[i]:
            continue
        t0 = time.time()
        xa, n, ok = text_one(vlm, to_tensor(images[i:i + 1]), to_tensor(eot["targeted"][i:i + 1]),
                             answer_ids(vlm, int(targets[i])))
        adv[i], steps[i], done[i] = to_uint8(xa)[0], n, True
        saved.update({"targeted": adv, "done": done, "steps": steps})
        np.savez_compressed(TEXT_FILE, **saved)
        print(f"{time.strftime('%H:%M')} {int(done[idx].sum())}/{len(idx)} (image {i}, target "
              f"{CLASSES[targets[i]]}): {'says target under all 8' if ok else 'not all'} after {n} steps "
              f"({time.time() - t0:.0f}s)", flush=True)


def evaluate(vlm):
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    adv = np.load(TEXT_FILE)["targeted"]
    idx = defence.subset_indices()
    with open(STEP6_CSV, encoding="utf-8") as f:
        step6 = {(r["transform"], int(r["image"])): r for r in csv.DictReader(f)}
    rows, res = [], {}
    for tname, tf in SETTINGS.items():
        t0 = time.time()
        ok, old, new = [], [], []
        for i in idx:
            r = step6[(tname, int(i))]
            a = vlm.answer(Image.fromarray(tf(adv[i])))
            ok.append(names(r["clean"], labels[i]))
            old.append(names(r["targeted"], targets[i]) and not names(r["targeted"], labels[i]))
            new.append(names(a, targets[i]) and not names(a, labels[i]))
            rows.append({"transform": tname, "image": int(i), "label": CLASSES[labels[i]],
                         "target": CLASSES[targets[i]], "clean": r["clean"],
                         "targeted_step6": r["targeted"], "targeted_text_attack": a})
        ok, old, new = map(np.array, (ok, old, new))
        res[tname] = {"n_clean_correct": int(ok.sum()),
                      "targeted_success_step6_eot": float(old[ok].mean()),
                      "targeted_success_text_attack": float(new[ok].mean())}
        print(f"{tname:16s} {res[tname]} ({time.time() - t0:.0f}s)", flush=True)
        OUT.write_text(json.dumps(res, indent=2))
        with open(ANSWERS, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"Saved {OUT}", flush=True)


def main(what, model="smolvlm"):
    if model == "qwen":
        from qwen_vlm import QwenClassifier
        use_qwen()
        vlm = QwenClassifier()
    else:
        vlm = VlmClassifier()
    for p in vlm.model.parameters():
        p.requires_grad_(False)
    if what in ("attack", "both"):
        attack(vlm)
    if what in ("eval", "both"):
        evaluate(vlm)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "both", sys.argv[2] if len(sys.argv) > 2 else "smolvlm")
