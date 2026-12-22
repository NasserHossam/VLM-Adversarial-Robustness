"""Step 2: do the CLIP-made adversarial images survive everyday image handling?

For each model x transform: predict on clean, untargeted-adversarial and
targeted-adversarial images after the transform. Attack success is measured only
on images the model classifies correctly when clean (after the same transform).
Output: results/step2_survival.json, results/step2_table.md
Usage: python evaluate.py [clip|vlm|all|vlm-whitebox|vlm-full|vlm-eot|heldout]
heldout: SmolVLM white-box and EOT images under transforms the EOT attack never saw
         (EOT subset only) -> results/step5_heldout.json, results/step5_heldout_table.md
"""
import json
import sys
import time

import numpy as np
from PIL import Image

from config import RESULTS_DIR, IMAGE_SIZE
from data import load_test_set
from attack import ADV_FILE
from transforms import TRANSFORMS, HELDOUT_TRANSFORMS

OUT = RESULTS_DIR / "step2_survival.json"
HELDOUT_OUT = RESULTS_DIR / "step5_heldout.json"


def to_clip_size(a):
    """CLIP needs 224x224; resize like its own preprocessing would."""
    if a.shape[:2] == (IMAGE_SIZE, IMAGE_SIZE):
        return a
    return np.asarray(Image.fromarray(a).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC))


def evaluate(clf, sets, labels, targets, fit=lambda a: a, subset=None, transforms=TRANSFORMS):
    """subset: optional bool mask - only these images are evaluated (e.g. the EOT subset)."""
    if subset is not None:
        sets = {k: v[subset] for k, v in sets.items()}
        labels, targets = labels[subset], targets[subset]
    rows = {}
    for tname, tf in transforms.items():
        t0 = time.time()
        preds = {k: clf.predict(np.stack([fit(tf(a)) for a in imgs])) for k, imgs in sets.items()}
        ok = preds["clean"] == labels
        n = int(ok.sum())
        rows[tname] = {
            "clean_acc": float(ok.mean()),
            "n_clean_correct": n,
            "untargeted_success": float((preds["untargeted"][ok] != labels[ok]).mean()) if n else None,
            "targeted_success": float((preds["targeted"][ok] == targets[ok]).mean()) if n else None,
        }
        print(f"  {clf.name:14s} {tname:15s} {rows[tname]}  ({time.time() - t0:.0f}s)", flush=True)
    return rows


def write_table(results, out=RESULTS_DIR / "step2_table.md"):
    lines = []
    for model, rows in results.items():
        lines += [f"### {model}", "",
                  "| Transform | Clean acc | Untargeted success | Targeted success |",
                  "|---|---|---|---|"]
        for t, r in rows.items():
            fmt = lambda v: "-" if v is None else f"{100 * v:.0f}%"
            lines.append(f"| {t} | {fmt(r['clean_acc'])} | {fmt(r['untargeted_success'])} "
                         f"| {fmt(r['targeted_success'])} |")
        lines.append("")
    out.write_text("\n".join(lines))


def main(which="all"):
    images, labels = load_test_set()
    adv = np.load(ADV_FILE)
    sets = {"clean": images, "untargeted": adv["untargeted"], "targeted": adv["targeted"]}
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    if which in ("clip", "all"):
        from models import ClipClassifier
        clf = ClipClassifier()
        results[clf.name] = evaluate(clf, sets, labels, adv["targets"], fit=to_clip_size)
        OUT.write_text(json.dumps(results, indent=2))
    if which in ("vlm", "all"):
        from models import VlmClassifier
        clf = VlmClassifier()
        results[clf.name] = evaluate(clf, sets, labels, adv["targets"])
        OUT.write_text(json.dumps(results, indent=2))
    if which == "vlm-whitebox":   # images attacked through SmolVLM itself (attack_vlm.py)
        from models import VlmClassifier
        from attack_vlm import VLM_ADV_FILE
        wb = np.load(VLM_ADV_FILE)
        wb_sets = {"clean": images, "untargeted": wb["untargeted"], "targeted": wb["targeted"]}
        clf = VlmClassifier()
        clf.name = "SmolVLM-256M (white-box)"
        results[clf.name] = evaluate(clf, wb_sets, labels, adv["targets"])
        OUT.write_text(json.dumps(results, indent=2))
    if which == "vlm-full":       # full-length plain attack (attack_vlm.py both full)
        from models import VlmClassifier
        from attack_vlm import VLM_FULL_FILE
        fl = np.load(VLM_FULL_FILE)
        fl_sets = {"clean": images, "untargeted": fl["untargeted"], "targeted": fl["targeted"]}
        clf = VlmClassifier()
        clf.name = "SmolVLM-256M (white-box, full length)"
        results[clf.name] = evaluate(clf, fl_sets, labels, adv["targets"])
        OUT.write_text(json.dumps(results, indent=2))
    if which == "vlm-eot":        # EOT images (attack_eot.py), on its subset only
        from models import VlmClassifier
        from attack_eot import EOT_FILE
        eot = np.load(EOT_FILE)
        eot_sets = {"clean": images, "untargeted": eot["untargeted"], "targeted": eot["targeted"]}
        clf = VlmClassifier()
        clf.name = "SmolVLM-256M (EOT)"
        results[clf.name] = evaluate(clf, eot_sets, labels, adv["targets"], subset=eot["attacked"])
        OUT.write_text(json.dumps(results, indent=2))
    if which == "heldout":        # transforms the EOT attack never optimised for
        from models import VlmClassifier
        from attack_vlm import VLM_ADV_FILE
        from attack_eot import EOT_FILE
        eot, wb = np.load(EOT_FILE), np.load(VLM_ADV_FILE)
        held = json.loads(HELDOUT_OUT.read_text()) if HELDOUT_OUT.exists() else {}
        clf = VlmClassifier()
        for name, src in (("SmolVLM-256M (white-box, EOT subset)", wb), ("SmolVLM-256M (EOT)", eot)):
            clf.name = name
            s = {"clean": images, "untargeted": src["untargeted"], "targeted": src["targeted"]}
            held[name] = evaluate(clf, s, labels, adv["targets"], subset=eot["attacked"],
                                  transforms=HELDOUT_TRANSFORMS)
            HELDOUT_OUT.write_text(json.dumps(held, indent=2))
        write_table(held, RESULTS_DIR / "step5_heldout_table.md")
        print(f"Saved {HELDOUT_OUT}")
        return
    write_table(results)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
