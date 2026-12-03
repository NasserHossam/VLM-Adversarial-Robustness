"""Figure: attack success after each everyday transform, one panel per model.
Output: figures/survival.png (numbers are in results/step2_table.md)
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from config import RESULTS_DIR, FIG_DIR

SERIES = {"untargeted_success": ("Untargeted (any wrong answer)", "#2a78d6"),
          "targeted_success": ("Targeted (chosen wrong class)", "#eb6834")}
ROLES = {"CLIP ViT-B/32": "CLIP attack, white-box",
         "SmolVLM-256M": "CLIP attack, transferred",
         "SmolVLM-256M (white-box)": "own attack, white-box",
         "SmolVLM-256M (EOT)": "own attack, EOT (40 images)"}
LABELS = {"none": "None", "jpeg_q95": "JPEG 95", "jpeg_q75": "JPEG 75", "jpeg_q50": "JPEG 50",
          "downscale_50": "Downscale 50%", "screenshot_125": "Screenshot 125%",
          "crop_90": "Crop 90%", "blur_r1": "Blur r=1"}


def main():
    results = json.loads((RESULTS_DIR / "step2_survival.json").read_text())
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888", "axes.labelcolor": "#333",
                         "xtick.color": "#555", "ytick.color": "#555"})
    ncols = min(2, len(results))
    nrows = -(-len(results) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.6 * nrows + 1.0),
                             sharey=True, squeeze=False)
    for ax in axes.flat[len(results):]:
        ax.set_visible(False)
    for ax, (model, rows) in zip(axes.flat, results.items()):
        ts = list(rows)
        x, w = np.arange(len(ts)), 0.38
        for k, (key, (label, color)) in enumerate(SERIES.items()):
            vals = [100 * (rows[t][key] or 0) for t in ts]
            ax.bar(x + (k - 0.5) * w, vals, w - 0.03, color=color, label=label)
        ax.set_title(f"{model.split(' (')[0]} · {ROLES.get(model, '')}", loc="left",
                     fontsize=11, color="#222")
        ax.set_xticks(x, [LABELS.get(t, t) for t in ts], rotation=35, ha="right")
        ax.set_ylim(0, 105)
        ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
    for row in axes:
        row[0].set_ylabel("Attack success (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper left", ncol=2, fontsize=9,
               bbox_to_anchor=(0.0, 1 - 0.75 / fig.get_figheight()))
    fig.suptitle("Do adversarial images survive everyday handling?\n"
                 "L-inf 8/255 · success on images the model gets right when clean",
                 x=0.01, y=0.995, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.85 / fig.get_figheight()), h_pad=2.5)
    out = FIG_DIR / "survival.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
