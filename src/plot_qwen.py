"""Figures for Qwen2.5-VL-3B (experiment 9), in the style of plot.py / plot_heldout.py.
Output: figures/qwen_survival.png (seen transforms) and figures/qwen_heldout.png (unseen transforms).
Numbers in results/qwen/qwen_table.md and qwen_heldout_table.md. Series that are not in the JSON
(e.g. the longer EOT run before it has finished) are left out.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from config import RESULTS_DIR, FIG_DIR

Q = "Qwen2.5-VL-3B"
SURV_SERIES = {f"{Q} (CLIP attack transferred)": ("CLIP attack, transferred", "#d0d3d6"),
               f"{Q} (white-box)": ("Plain white-box attack (96 images)", "#9aa0a6"),
               f"{Q} (EOT)": ("EOT attack, 20 steps (40 images)", "#2a78d6"),
               f"{Q} (EOT, +40 steps)": ("EOT attack, +40 steps (40 images)", "#0b3d7a")}
HELD_SERIES = {f"{Q} (white-box, EOT subset)": ("Plain white-box attack", "#9aa0a6"),
               f"{Q} (EOT)": ("EOT attack, 20 steps", "#2a78d6"),
               f"{Q} (EOT, +40 steps)": ("EOT attack, +40 steps", "#0b3d7a")}
LABELS = {"none": "None", "jpeg_q95": "JPEG 95", "jpeg_q75": "JPEG 75", "jpeg_q50": "JPEG 50",
          "downscale_50": "Downscale 1/2", "screenshot_125": "Screenshot", "crop_90": "Crop 90%",
          "blur_r1": "Blur", "jpeg_q30": "JPEG 30", "webp_q75": "WebP 75", "downscale_33": "Downscale 1/3",
          "rotate_5": "Rotate 5°", "brightness_0.8": "Brightness -20%", "saturation_1.3": "Saturation +30%",
          "sensor_noise_4": "Sensor noise", "messenger_chain": "Messenger chain"}


def figure(res, series, title, out):
    series = {k: v for k, v in series.items() if k in res}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555"})
    ts = list(res[next(iter(series))])
    n = len(series)
    x, w = np.arange(len(ts)), 0.8 / n
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, key, sub in zip(axes, ("untargeted_success", "targeted_success"),
                            ("Untargeted (any wrong answer)", "Targeted (chosen wrong class)")):
        for k, (model, (label, color)) in enumerate(series.items()):
            ax.bar(x + (k - (n - 1) / 2) * w, [100 * (res[model][t][key] or 0) for t in ts], w - 0.02,
                   color=color, label=label)
        ax.set_title(sub, loc="left", fontsize=11, color="#222")
        ax.set_xticks(x, [LABELS.get(t, t) for t in ts], rotation=35, ha="right")
        ax.set_ylim(0, 105)
        ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Attack success (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper left", ncol=min(n, 4), fontsize=9, bbox_to_anchor=(0.0, 0.92))
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    d = RESULTS_DIR / "qwen"
    figure(json.loads((d / "qwen_survival.json").read_text()), SURV_SERIES,
           "Qwen2.5-VL-3B: does the attack survive everyday transforms? (L-inf 8/255)",
           FIG_DIR / "qwen_survival.png")
    figure(json.loads((d / "qwen_heldout.json").read_text()), HELD_SERIES,
           "Qwen2.5-VL-3B under UNSEEN transforms (40 images, L-inf 8/255)",
           FIG_DIR / "qwen_heldout.png")


if __name__ == "__main__":
    main()
