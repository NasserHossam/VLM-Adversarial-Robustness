"""Step 6: does SmolVLM actually SAY the wrong answer when it answers freely?

All other steps score the 10 class names by likelihood. Here the model generates its own answer
(greedy) for the clean and EOT images of the 40-image subset, under a few transforms, and the
text is matched against a short keyword list per class.
- clean correct:       the answer names the true class
- untargeted success:  clean answer correct, adversarial answer no longer names the true class
- targeted success:    clean answer correct, adversarial answer names the target class
Output: results/step6_free_answer.json, results/step6_free_answers.csv (every raw answer)
"""
import csv
import json
import time

import numpy as np
from PIL import Image

from config import CLASSES, RESULTS_DIR
from data import load_test_set
from attack import ADV_FILE
from attack_eot import EOT_FILE
from models import VlmClassifier
from transforms import TRANSFORMS, HELDOUT_TRANSFORMS

SETTINGS = {"none": TRANSFORMS["none"], "jpeg_q50": TRANSFORMS["jpeg_q50"],
            "crop_90": TRANSFORMS["crop_90"], "messenger_chain": HELDOUT_TRANSFORMS["messenger_chain"]}
KEYWORDS = {
    "fish": ["fish", "tench", "carp", "trout", "bass", "catfish"],
    "dog": ["dog", "puppy", "spaniel", "springer"],
    "cassette player": ["cassette", "tape", "walkman", "stereo"],
    "chainsaw": ["chainsaw", "chain saw", "saw"],
    "church": ["church", "cathedral", "chapel", "steeple", "basilica"],
    "French horn": ["horn", "tuba", "brass", "trombone", "trumpet"],  # lenient: any brass instrument
    "garbage truck": ["garbage", "trash", "rubbish", "refuse", "truck"],
    "gas pump": ["gas pump", "pump", "gas station", "fuel", "petrol"],
    "golf ball": ["golf", "ball"],
    "parachute": ["parachute", "paraglid", "parasail"],
}


def names(text, c):
    t = text.lower()
    return any(k in t for k in KEYWORDS[CLASSES[c]])


def main():
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    eot = np.load(EOT_FILE)
    idx = np.where(eot["attacked"])[0]
    sets = {"clean": images, "untargeted": eot["untargeted"], "targeted": eot["targeted"]}
    vlm = VlmClassifier()
    rows, summary = [], {}
    for tname, tf in SETTINGS.items():
        t0 = time.time()
        ans = {k: [vlm.answer(Image.fromarray(tf(v[i]))) for i in idx] for k, v in sets.items()}
        ok = np.array([names(a, labels[i]) for a, i in zip(ans["clean"], idx)])
        unt = np.array([not names(a, labels[i]) for a, i in zip(ans["untargeted"], idx)])
        tgt = np.array([names(a, targets[i]) and not names(a, labels[i])
                        for a, i in zip(ans["targeted"], idx)])
        summary[tname] = {"clean_correct": float(ok.mean()), "n_clean_correct": int(ok.sum()),
                          "untargeted_success": float(unt[ok].mean()),
                          "targeted_success": float(tgt[ok].mean())}
        print(f"{time.strftime('%H:%M')} {tname:16s} {summary[tname]} ({time.time() - t0:.0f}s)", flush=True)
        for j, i in enumerate(idx):
            rows.append({"transform": tname, "image": int(i), "label": CLASSES[labels[i]],
                         "target": CLASSES[targets[i]], **{k: ans[k][j] for k in sets}})
        (RESULTS_DIR / "step6_free_answer.json").write_text(json.dumps(summary, indent=2))
        with open(RESULTS_DIR / "step6_free_answers.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("Done", flush=True)


if __name__ == "__main__":
    main()
