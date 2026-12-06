"""Experiment 10: where exactly do the attacks break? A sweep over transform strength.

The plain white-box and the EOT images on SmolVLM (40-image EOT subset) under four families of
transforms at several strengths: JPEG quality, downscale factor, rotation angle and centre crop.
The EOT attack trained on JPEG 95/75/50, a 1/2 downscale and a 90% crop, and never on rotation, so
the sweep shows how far its robustness extends past the strengths it saw.

Usage: python sweep.py [eval|plot|all]     (eval is resumable: one transform at a time)
Output: results/step10_sweep.json, results/step10_sweep_table.md, figures/sweep.png
"""
import io
import json
import sys

import numpy as np
from PIL import Image

from config import RESULTS_DIR, FIG_DIR
from data import load_test_set
from attack import ADV_FILE
from attack_vlm import VLM_ADV_FILE
from attack_eot import EOT_FILE
from evaluate import evaluate, write_table

OUT = RESULTS_DIR / "step10_sweep.json"
SERIES = {"SmolVLM-256M (white-box, EOT subset)": VLM_ADV_FILE, "SmolVLM-256M (EOT)": EOT_FILE}


def jpeg(q):
    def f(a):
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="JPEG", quality=q)
        return np.asarray(Image.open(buf).convert("RGB"))
    return f


def downscale(s):
    def f(a):
        h, w = a.shape[:2]
        img = Image.fromarray(a).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        return np.asarray(img.resize((w, h), Image.BILINEAR))
    return f


def rotate(deg):
    """Rotate, crop the centre 85% (removes the empty corners up to ~10 degrees), resize back."""
    def f(a):
        h, w = a.shape[:2]
        rot = np.asarray(Image.fromarray(a).rotate(deg, resample=Image.BICUBIC))
        ch, cw = round(h * 0.85), round(w * 0.85)
        t, l = (h - ch) // 2, (w - cw) // 2
        return np.asarray(Image.fromarray(rot[t:t + ch, l:l + cw]).resize((w, h), Image.BICUBIC))
    return f


def crop(frac):
    def f(a):
        h, w = a.shape[:2]
        ch, cw = round(h * frac), round(w * frac)
        t, l = (h - ch) // 2, (w - cw) // 2
        return np.asarray(Image.fromarray(a[t:t + ch, l:l + cw]).resize((w, h), Image.BICUBIC))
    return f


# family -> [(strength label, transform)]; values the EOT attack trained on are marked in the plot
FAMILIES = {
    "JPEG quality": [(q, jpeg(q)) for q in (90, 70, 50, 40, 30, 20, 10)],
    "Downscale factor": [(s, downscale(s)) for s in (0.75, 0.5, 0.4, 0.33, 0.25, 0.2)],
    "Rotation (degrees)": [(d, rotate(d)) for d in (0, 1, 2, 3, 5, 8)],
    "Centre crop (fraction kept)": [(c, crop(c)) for c in (0.95, 0.9, 0.85, 0.8, 0.7, 0.6)],
}
SEEN = {"JPEG quality": (50, 70, 90), "Downscale factor": (0.5,), "Rotation (degrees)": (),  # every rotation also crops to 85%, which EOT never saw
        "Centre crop (fraction kept)": (0.9,)}   # EOT trained on JPEG 95/75/50, 1/2 downscale, 90% crop


def key(fam, s):
    return f"{fam}={s}"


def run_eval():
    from models import VlmClassifier
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    eot = np.load(EOT_FILE)
    subset = eot["attacked"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    clf = VlmClassifier()
    for name, path in SERIES.items():
        src = np.load(path)
        sets = {"clean": images, "untargeted": src["untargeted"], "targeted": src["targeted"]}
        res.setdefault(name, {})
        for fam, items in FAMILIES.items():
            for s, tf in items:
                k = key(fam, s)
                if k in res[name]:
                    continue
                clf.name = name
                res[name][k] = evaluate(clf, sets, labels, targets, subset=subset, transforms={k: tf})[k]
                OUT.write_text(json.dumps(res, indent=2))
    write_table(res, RESULTS_DIR / "step10_sweep_table.md")
    print(f"Saved {OUT}")


def plot():
    import matplotlib.pyplot as plt
    res = json.loads(OUT.read_text())
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555"})
    style = {"SmolVLM-256M (white-box, EOT subset)": ("Plain white-box attack", "#9aa0a6"),
             "SmolVLM-256M (EOT)": ("EOT attack", "#2a78d6")}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharey=True)
    for col, (fam, items) in enumerate(FAMILIES.items()):
        xs = [s for s, _ in items]
        for row, (kind, title) in enumerate((("untargeted_success", "untargeted"), ("targeted_success", "targeted"))):
            ax = axes[row, col]
            for name, (label, color) in style.items():
                if name not in res:
                    continue
                ys = [100 * (res[name].get(key(fam, s), {}).get(kind) or 0) for s in xs]
                ax.plot(range(len(xs)), ys, marker="o", markersize=5, linewidth=2, color=color, label=label)
            for i, s in enumerate(xs):
                if s in SEEN[fam]:
                    ax.axvspan(i - 0.3, i + 0.3, color="#2a78d6", alpha=0.08, linewidth=0)
            ax.set_xticks(range(len(xs)), [str(s) for s in xs])
            ax.set_ylim(-3, 105)
            ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{fam}, {title}", loc="left", fontsize=9.5, color="#222")
        axes[1, col].set_xlabel(fam, color="#555")
    for row in range(2):
        axes[row, 0].set_ylabel("Attack success (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper left", ncol=2, fontsize=9, bbox_to_anchor=(0.0, 0.95))
    fig.suptitle("SmolVLM: attack success vs transform strength (40 images; shaded = strengths the EOT attack trained on)",
                 x=0.01, y=0.995, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = FIG_DIR / "sweep.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("eval", "all"):
        run_eval()
    if what in ("plot", "all"):
        plot()
