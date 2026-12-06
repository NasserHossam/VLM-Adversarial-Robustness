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
Follow-ups (second run):
  fp16-check    - why did the plain untargeted attack fail on some images? Re-attack those with the
                  loss scaled by 1024 (fp16 gradients can underflow to zero), then re-evaluate
  eot-long      - continue the EOT attack for up to 40 more steps (loss-scaled) on every image that
                  did not yet win under all 8 transforms
  eval-eot-long - those images under the seen and unseen transforms, and Qwen's free-text answers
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
import torch.nn.functional as F

from attack_vlm import pgd_one, loss_grad
from attack_eot import eot_one, wins_all, N_PER_CLASS
from evaluate import evaluate, write_table
from free_answer import SETTINGS, names
from transforms import TRANSFORMS, HELDOUT_TRANSFORMS
from models import to_tensor, to_uint8
from qwen_vlm import QwenClassifier

from qwen_vlm import QWEN
import os
TAG = QWEN.split("/")[-1].replace("-Instruct", "")                    # "Qwen2.5-VL-3B" / "Qwen2.5-VL-7B"
OUT_DIR = RESULTS_DIR / ("qwen" if TAG == "Qwen2.5-VL-3B" else TAG.lower().replace(".", "").replace("-", "_"))
# Larger models: attack fewer images (per class), and scale the loss from the start (fp16 underflow)
WB_PER_CLASS = int(os.environ.get("QWEN_WB_PER_CLASS", 0)) or None   # None = all 100 images
EOT_PER_CLASS = int(os.environ.get("QWEN_EOT_PER_CLASS", N_PER_CLASS))
START_SCALE = float(os.environ.get("QWEN_LOSS_SCALE", 1.0))
OUT_DIR.mkdir(exist_ok=True)
WB_FILE, EOT_FILE = OUT_DIR / "adv_qwen.npz", OUT_DIR / "adv_qwen_eot.npz"
SCALED_FILE, LONG_FILE = OUT_DIR / "adv_qwen_scaled.npz", OUT_DIR / "adv_qwen_eot_long.npz"
LOSS_SCALE, EXTRA_STEPS = 1024.0, 40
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
            "transfer": f"{TAG} (CLIP attack transferred)" in surv,
            "eval-wb": f"{TAG} (white-box)" in surv,
            "eval-eot": f"{TAG} (EOT)" in held,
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
    clf.loss_scale = START_SCALE
    sub = np.ones(len(images), dtype=bool)
    if WB_PER_CLASS:
        sub[:] = False
        for c in range(len(CLASSES)):
            sub[np.where((labels == c) & (saved["clean_pred"] == labels))[0][:WB_PER_CLASS]] = True
    saved["wb_subset"] = sub
    for mode in ("untargeted", "targeted"):
        adv = saved.get(mode, images.copy())
        done = saved.get(f"{mode}_done", ~sub)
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
    clf.loss_scale = START_SCALE
    clean_pred = load(WB_FILE)["clean_pred"]
    attacked = np.zeros(len(images), dtype=bool)
    for c in range(len(CLASSES)):
        attacked[np.where((labels == c) & (clean_pred == labels))[0][:EOT_PER_CLASS]] = True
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


def run_free(clf, images, labels, targets, src=EOT_FILE, tag=""):
    eot = load(src)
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
    (OUT_DIR / f"qwen_free_answer{tag}.json").write_text(json.dumps(summary, indent=2))
    with open(OUT_DIR / f"qwen_free_answers{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def grad_nonzero(clf, x, y):
    """Fraction of pixels with a nonzero gradient of the untargeted loss (at the clean image)."""
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(clf.diff_scores(x).float().unsqueeze(0), torch.tensor([y]))
    return float((loss_grad(clf, loss, x) != 0).float().mean()), float(loss)


def fp16_check(clf, images, labels, targets):
    """Plain untargeted PGD failed on images where it should be easy. Hypothesis: Qwen is so sure
    of the true class that the loss gradient underflows to zero in fp16. Test: measure the gradient,
    then re-attack the failed images with the loss multiplied by LOSS_SCALE (the sign is unchanged)."""
    set_seed()
    wb = load(WB_FILE)
    ok = wb["clean_pred"] == labels
    adv_pred = clf.predict(wb["untargeted"][ok])
    failed = np.where(ok)[0][adv_pred == labels[ok]]
    saved = load(SCALED_FILE) or {"untargeted": wb["untargeted"].copy(), "targeted": wb["targeted"],
                                  "failed": failed, "done": np.zeros(len(images), dtype=bool),
                                  "nz1": np.zeros(len(images)), "nzs": np.zeros(len(images)),
                                  "loss": np.zeros(len(images)), "won": np.zeros(len(images), dtype=bool),
                                  "steps": np.zeros(len(images), dtype=int)}
    print(f"{len(failed)} clean-correct images where the plain untargeted attack failed", flush=True)
    for i in failed:
        if saved["done"][i]:
            continue
        x, y = to_tensor(images[i:i + 1]), int(labels[i])
        clf.loss_scale = 1.0
        saved["nz1"][i], saved["loss"][i] = grad_nonzero(clf, x, y)
        clf.loss_scale = LOSS_SCALE
        saved["nzs"][i], _ = grad_nonzero(clf, x, y)
        xa, n, won = pgd_one(clf, x, y, False)
        saved["untargeted"][i], saved["steps"][i], saved["won"][i], saved["done"][i] = to_uint8(xa)[0], n, won, True
        np.savez_compressed(SCALED_FILE, **saved)
        print(f"{time.strftime('%H:%M')} image {i}: loss {saved['loss'][i]:.2e}, nonzero grad "
              f"{saved['nz1'][i]:.3f} -> {saved['nzs'][i]:.3f} with scaling; re-attack "
              f"{'success' if won else 'fail'} after {n} steps", flush=True)
    f = saved["failed"]
    summary = {"n_failed": int(len(f)), "loss_scale": LOSS_SCALE,
               "mean_true_class_loss": float(saved["loss"][f].mean()),
               "nonzero_grad_fraction_unscaled": float(saved["nz1"][f].mean()),
               "nonzero_grad_fraction_scaled": float(saved["nzs"][f].mean()),
               "images_all_zero_grad_unscaled": int((saved["nz1"][f] == 0).sum()),
               "reattack_success": int(saved["won"][f].sum()),
               "reattack_median_steps": float(np.median(saved["steps"][f][saved["won"][f]])) if saved["won"][f].any() else None}
    (OUT_DIR / "qwen_fp16_check.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


def run_eot_long(clf, images, labels, targets):
    """Continue the EOT attack (loss-scaled) on every image that did not win under all 8 transforms."""
    set_seed()
    random.seed(1)
    clf.loss_scale = LOSS_SCALE
    eot = load(EOT_FILE)
    saved = load(LONG_FILE) or {**eot, "untargeted_extra": np.zeros(len(images), dtype=int),
                                "targeted_extra": np.zeros(len(images), dtype=int),
                                "untargeted_long_done": ~eot["attacked"], "targeted_long_done": ~eot["attacked"],
                                "untargeted_wins": np.zeros(len(images), dtype=bool),
                                "targeted_wins": np.zeros(len(images), dtype=bool)}
    for mode in ("untargeted", "targeted"):
        done = saved[f"{mode}_long_done"]
        for i in np.where(~done)[0]:
            t0 = time.time()
            y = int(targets[i] if mode == "targeted" else labels[i])
            x, x0 = to_tensor(images[i:i + 1]), to_tensor(saved[mode][i:i + 1])
            if wins_all(clf, x0, y, mode == "targeted"):
                n, ok = 0, True
            else:
                xa, n, ok = eot_one(clf, x, y, mode == "targeted", x0=x0, steps=EXTRA_STEPS)
                saved[mode][i] = to_uint8(xa)[0]
            saved[f"{mode}_extra"][i], saved[f"{mode}_wins"][i], done[i] = n, ok, True
            np.savez_compressed(LONG_FILE, **saved)
            print(f"{time.strftime('%H:%M')} {mode} {int(done[saved['attacked']].sum())}/{int(saved['attacked'].sum())} "
                  f"(image {i}): {'wins under all transforms' if ok else 'not all'} after {n} extra steps "
                  f"({time.time() - t0:.0f}s)", flush=True)
    a = saved["attacked"]
    print({m: int(saved[f"{m}_wins"][a].sum()) for m in ("untargeted", "targeted")}, "of", int(a.sum()), flush=True)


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
            clf.name = f"{TAG} (CLIP attack transferred)"
            write_table(save_json(SURV, clf.name, evaluate(clf, s, labels, targets)), OUT_DIR / "qwen_table.md")
        elif st == "whitebox":
            run_pgd(clf, images, labels, targets)
        elif st == "eval-wb":
            wb = load(WB_FILE)
            s = {"clean": images, "untargeted": wb["untargeted"], "targeted": wb["targeted"]}
            clf.name = f"{TAG} (white-box)"
            write_table(save_json(SURV, clf.name, evaluate(clf, s, labels, targets, subset=wb.get("wb_subset"))),
                        OUT_DIR / "qwen_table.md")
        elif st == "eot":
            run_eot(clf, images, labels, targets)
        elif st == "eval-eot":
            eot, wb = load(EOT_FILE), load(WB_FILE)
            s = {"clean": images, "untargeted": eot["untargeted"], "targeted": eot["targeted"]}
            clf.name = f"{TAG} (EOT)"
            write_table(save_json(SURV, clf.name, evaluate(clf, s, labels, targets, subset=eot["attacked"])),
                        OUT_DIR / "qwen_table.md")
            for name, src in ((f"{TAG} (white-box, EOT subset)", wb), (f"{TAG} (EOT)", eot)):
                clf.name = name
                s = {"clean": images, "untargeted": src["untargeted"], "targeted": src["targeted"]}
                held = save_json(HELD, name, evaluate(clf, s, labels, targets, subset=eot["attacked"],
                                                      transforms=HELDOUT_TRANSFORMS))
            write_table(held, OUT_DIR / "qwen_heldout_table.md")
        elif st == "free":
            run_free(clf, images, labels, targets)
        elif st == "fp16-check":
            fp16_check(clf, images, labels, targets)
            sc = load(SCALED_FILE)
            s = {"clean": images, "untargeted": sc["untargeted"], "targeted": sc["targeted"]}
            clf.name = f"{TAG} (white-box, loss-scaled re-attack)"
            write_table(save_json(SURV, clf.name, evaluate(clf, s, labels, targets)), OUT_DIR / "qwen_table.md")
        elif st == "eot-long":
            run_eot_long(clf, images, labels, targets)
        elif st == "eval-eot-long":
            lg = load(LONG_FILE)
            s = {"clean": images, "untargeted": lg["untargeted"], "targeted": lg["targeted"]}
            clf.name = f"{TAG} (EOT, +40 steps)"
            write_table(save_json(SURV, clf.name, evaluate(clf, s, labels, targets, subset=lg["attacked"])),
                        OUT_DIR / "qwen_table.md")
            write_table(save_json(HELD, clf.name, evaluate(clf, s, labels, targets, subset=lg["attacked"],
                                                           transforms=HELDOUT_TRANSFORMS)), OUT_DIR / "qwen_heldout_table.md")
            run_free(clf, images, labels, targets, src=LONG_FILE, tag="_long")
        else:
            raise SystemExit(f"unknown stage {st}")
        print(f"===== {st} done in {(time.time() - t0) / 60:.1f} min =====", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
