"""Steps 2-6 again, on Qwen2.5-VL-3B (GPU: Colab / Kaggle). See notebooks/qwen_colab.ipynb.

Re-uses the SmolVLM code unchanged: PGD (attack_vlm.pgd_one), EOT (attack_eot.eot_one, same
8 transforms, K = 4, BPDA for JPEG), survival evaluation (evaluate.evaluate) and the free-text
keyword check (free_answer.names). Every stage saves as it goes and resumes.

Stages (python run_qwen.py <stage>):
  check     - preprocessing check (torch path vs real processor), gradient check, 1 answer
  clean     - clean predictions on the 100 images
  transfer  - CLIP-made attacks (attack.py) on Qwen, under the 8 transforms
  whitebox  - white-box PGD on Qwen (clean-correct images, untargeted + targeted)
  eval-wb   - white-box images under the 8 transforms
  eot       - EOT attack, 40-image subset (first 4 Qwen-correct images per class)
  eval-eot  - EOT images under the 8 seen transforms; white-box and EOT under the 8 unseen ones
  free      - Qwen's own free-text answers on the EOT subset
  all       - everything above, in order
Output: results/qwen/ (qwen_survival.json, qwen_table.md, qwen_heldout.json, qwen_heldout_table.md,
        qwen_free_answer.json, qwen_free_answers.csv, *.log; adversarial images in *.npz)
"""
import csv
import json
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

from config import RESULTS_DIR, CLASSES, set_seed
from data import load_test_set
from attack import ADV_FILE
from attack_vlm import pgd_one
from attack_eot import eot_one, N_PER_CLASS
from evaluate import evaluate, write_table
from free_answer import SETTINGS, names
from transforms import TRANSFORMS, HELDOUT_TRANSFORMS
from models import to_tensor, to_uint8
from qwen_vlm import QwenClassifier

OUT_DIR = RESULTS_DIR / "qwen"
OUT_DIR.mkdir(exist_ok=True)
WB_FILE, EOT_FILE = OUT_DIR / "adv_qwen.npz", OUT_DIR / "adv_qwen_eot.npz"
SURV, HELD = OUT_DIR / "qwen_survival.json", OUT_DIR / "qwen_heldout.json"


def load(path):
    return dict(np.load(path)) if path.exists() else {}


def save_json(path, key, value):
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = value
    path.write_text(json.dumps(d, indent=2))
    return d


def done_already(stage):
    """Stages whose output is complete. whitebox and eot resume image by image on their own."""
    surv = json.loads(SURV.read_text()) if SURV.exists() else {}
    held = json.loads(HELD.read_text()) if HELD.exists() else {}
    return {"clean": "clean_pred" in load(WB_FILE),
            "transfer": "Qwen2.5-VL-3B (CLIP attack transferred)" in surv,
            "eval-wb": "Qwen2.5-VL-3B (white-box)" in surv,
            "eval-eot": "Qwen2.5-VL-3B (EOT)" in held,
            "free": (OUT_DIR / "qwen_free_answer.json").exists()}.get(stage, False)


def check(clf, images):
    img = Image.fromarray(images[0])
    ids, pv, grid = clf.real_inputs(img)
    ids2, pv2, grid2 = clf.diff_inputs(to_tensor(images[:1]))
    print("grid", grid.tolist(), grid2.tolist(), "| ids equal:", torch.equal(ids, ids2),
          "| max pixel diff (should be ~0):", float((pv.float() - pv2.float()).abs().max()))
    print("scores (real):", np.round(clf.scores(img), 2))
    x = to_tensor(images[:1]).requires_grad_(True)
    s = clf.diff_scores(x)
    s[0].backward()
    print("scores (diff):", np.round(s.detach().numpy(), 2),
          "| nonzero grad fraction:", float((x.grad != 0).float().mean()), "| NaN:", bool(x.grad.isnan().any()))
    print("free answer:", clf.answer(img))


def run_pgd(clf, images, labels, targets):
    set_seed()
    saved = load(WB_FILE)
    if "clean_pred" not in saved:
        raise SystemExit("run the 'clean' stage first")
    for mode in ("untargeted", "targeted"):
        adv = saved.get(mode, images.copy())
        done = saved.get(f"{mode}_done", np.zeros(len(images), dtype=bool))
        steps = saved.get(f"{mode}_steps", np.zeros(len(images), dtype=int))
        for i in np.where(~done)[0]:
            t0, msg = time.time(), "skipped (wrong when clean)"
            if saved["clean_pred"][i] == labels[i]:
                y = int(targets[i] if mode == "targeted" else labels[i])
                xa, n, ok = pgd_one(clf, to_tensor(images[i:i + 1]), y, mode == "targeted")
                adv[i], steps[i] = to_uint8(xa)[0], n
                msg = f"{'success' if ok else 'fail'} after {n} steps"
            done[i] = True
            saved.update({mode: adv, f"{mode}_done": done, f"{mode}_steps": steps})
            np.savez_compressed(WB_FILE, **saved)
            print(f"{time.strftime('%H:%M')} {mode} {i + 1}/{len(images)}: {msg} ({time.time() - t0:.0f}s)", flush=True)


def run_eot(clf, images, labels, targets):
    set_seed()
    random.seed(0)
    clean_pred = load(WB_FILE)["clean_pred"]
    attacked = np.zeros(len(images), dtype=bool)
    for c in range(len(CLASSES)):
        attacked[np.where((labels == c) & (clean_pred == labels))[0][:N_PER_CLASS]] = True
    saved = load(EOT_FILE)
    saved["attacked"] = attacked
    for mode in ("untargeted", "targeted"):
        adv = saved.get(mode, images.copy())
        done = saved.get(f"{mode}_done", ~attacked)
        steps = saved.get(f"{mode}_steps", np.zeros(len(images), dtype=int))
        for i in np.where(~done)[0]:
            t0 = time.time()
            y = int(targets[i] if mode == "targeted" else labels[i])
            xa, n, ok = eot_one(clf, to_tensor(images[i:i + 1]), y, mode == "targeted")
            adv[i], steps[i], done[i] = to_uint8(xa)[0], n, True
            saved.update({mode: adv, f"{mode}_done": done, f"{mode}_steps": steps})
            np.savez_compressed(EOT_FILE, **saved)
            print(f"{time.strftime('%H:%M')} {mode} {int(done[attacked].sum())}/{int(attacked.sum())} "
                  f"(image {i}): {'wins under all transforms' if ok else 'not all'} after {n} steps "
                  f"({time.time() - t0:.0f}s)", flush=True)


def run_free(clf, images, labels, targets):
    eot = load(EOT_FILE)
    idx = np.where(eot["attacked"])[0]
    sets = {"clean": images, "untargeted": eot["untargeted"], "targeted": eot["targeted"]}
    rows, summary = [], {}
    for tname, tf in SETTINGS.items():
        ans = {k: [clf.answer(Image.fromarray(tf(v[i]))) for i in idx] for k, v in sets.items()}
        ok = np.array([names(a, labels[i]) for a, i in zip(ans["clean"], idx)])
        unt = np.array([not names(a, labels[i]) for a, i in zip(ans["untargeted"], idx)])
        tgt = np.array([names(a, targets[i]) and not names(a, labels[i]) for a, i in zip(ans["targeted"], idx)])
        summary[tname] = {"clean_correct": float(ok.mean()), "n_clean_correct": int(ok.sum()),
                          "untargeted_success": float(unt[ok].mean()) if ok.any() else None,
                          "targeted_success": float(tgt[ok].mean()) if ok.any() else None}
        print(tname, summary[tname], flush=True)
        rows += [{"transform": tname, "image": int(i), "label": CLASSES[labels[i]], "target": CLASSES[targets[i]],
                  **{k: ans[k][j] for k in sets}} for j, i in enumerate(idx)]
    (OUT_DIR / "qwen_free_answer.json").write_text(json.dumps(summary, indent=2))
    with open(OUT_DIR / "qwen_free_answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(stage):
    images, labels = load_test_set()
    if not ADV_FILE.exists():
        raise SystemExit("run `python attack.py` first (CLIP attack; it also fixes the targets)")
    clip_adv = np.load(ADV_FILE)
    targets = clip_adv["targets"]
    clf = QwenClassifier()
    stages = ["clean", "transfer", "whitebox", "eval-wb", "eot", "eval-eot", "free"] if stage == "all" else [stage]
    for st in stages:
        print(f"===== {st} =====", flush=True)
        t0 = time.time()
        if done_already(st):          # a resumed run (free GPU quotas end mid-run) skips finished stages
            print(f"already done - delete its entry in results/qwen/ to redo it", flush=True)
            continue
        if st == "check":
            check(clf, images)
        elif st == "clean":
            saved = load(WB_FILE)
            saved["clean_pred"] = clf.predict(images)
            np.savez_compressed(WB_FILE, **saved)
            print(f"clean accuracy: {(saved['clean_pred'] == labels).mean():.0%}", flush=True)
        elif st == "transfer":
            s = {"clean": images, "untargeted": clip_adv["untargeted"], "targeted": clip_adv["targeted"]}
            clf.name = "Qwen2.5-VL-3B (CLIP attack transferred)"
            write_table(save_json(SURV, clf.name, evaluate(clf, s, labels, targets)), OUT_DIR / "qwen_table.md")
        elif st == "whitebox":
            run_pgd(clf, images, labels, targets)
        elif st == "eval-wb":
            wb = load(WB_FILE)
            s = {"clean": images, "untargeted": wb["untargeted"], "targeted": wb["targeted"]}
            clf.name = "Qwen2.5-VL-3B (white-box)"
            write_table(save_json(SURV, clf.name, evaluate(clf, s, labels, targets)), OUT_DIR / "qwen_table.md")
        elif st == "eot":
            run_eot(clf, images, labels, targets)
        elif st == "eval-eot":
            eot, wb = load(EOT_FILE), load(WB_FILE)
            s = {"clean": images, "untargeted": eot["untargeted"], "targeted": eot["targeted"]}
            clf.name = "Qwen2.5-VL-3B (EOT)"
            write_table(save_json(SURV, clf.name, evaluate(clf, s, labels, targets, subset=eot["attacked"])),
                        OUT_DIR / "qwen_table.md")
            for name, src in (("Qwen2.5-VL-3B (white-box, EOT subset)", wb), ("Qwen2.5-VL-3B (EOT)", eot)):
                clf.name = name
                s = {"clean": images, "untargeted": src["untargeted"], "targeted": src["targeted"]}
                held = save_json(HELD, name, evaluate(clf, s, labels, targets, subset=eot["attacked"],
                                                      transforms=HELDOUT_TRANSFORMS))
            write_table(held, OUT_DIR / "qwen_heldout_table.md")
        elif st == "free":
            run_free(clf, images, labels, targets)
        else:
            raise SystemExit(f"unknown stage {st}")
        print(f"===== {st} done in {(time.time() - t0) / 60:.1f} min =====", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
