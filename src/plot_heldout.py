"""Figure: plain vs EOT attack on SmolVLM under transforms the EOT attack never saw.
Output: figures/heldout.png (numbers in results/step5_heldout_table.md)
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from config import RESULTS_DIR, FIG_DIR

SERIES = {"SmolVLM-256M (white-box, EOT subset)": ("Plain white-box attack", "#9aa0a6"),
          "SmolVLM-256M (EOT)": ("EOT attack (trained on the 8 seen transforms)", "#2a78d6")}
LABELS = {"none": "None", "jpeg_q30": "JPEG 30", "webp_q75": "WebP 75", "downscale_33": "Downscale 1/3",
          "rotate_5": "Rotate 5°", "brightness_0.8": "Brightness -20%", "saturation_1.3": "Saturation +30%",
          "sensor_noise_4": "Sensor noise", "messenger_chain": "Messenger chain"}


def main():
    res = json.loads((RESULTS_DIR / "step5_heldout.json").read_text())
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555"})
    ts = list(next(iter(res.values())))
    x, w = np.arange(len(ts)), 0.38
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, key, title in zip(axes, ("untargeted_success", "targeted_success"),
                              ("Untargeted (any wrong answer)", "Targeted (chosen wrong class)")):
        for k, (model, (label, color)) in enumerate(SERIES.items()):
            ax.bar(x + (k - 0.5) * w, [100 * (res[model][t][key] or 0) for t in ts], w - 0.03,
                   color=color, label=label)
        ax.set_title(title, loc="left", fontsize=11, color="#222")
        ax.set_xticks(x, [LABELS.get(t, t) for t in ts], rotation=35, ha="right")
        ax.set_ylim(0, 105)
        ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Attack success (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper left", ncol=2, fontsize=9, bbox_to_anchor=(0.0, 0.92))
    fig.suptitle("SmolVLM under UNSEEN transforms (40 images, L-inf 8/255)",
                 x=0.01, y=0.99, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out = FIG_DIR / "heldout.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
