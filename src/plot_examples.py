"""Figure: what the attacks look like - clean image, adversarial images and their perturbations.
Output: figures/examples.png
"""
import matplotlib.pyplot as plt
import numpy as np

from config import CLASSES, FIG_DIR
from data import load_test_set
from attack import ADV_FILE
from attack_eot import EOT_FILE

N_EXAMPLES = 3


def main():
    images, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    eot = np.load(EOT_FILE)
    idx = np.where(eot["attacked"])[0]
    idx = idx[np.linspace(0, len(idx) - 1, N_EXAMPLES).astype(int)]
    cols = [("Clean", lambda i: images[i]),
            ("EOT untargeted", lambda i: eot["untargeted"][i]),
            ("EOT targeted", lambda i: eot["targeted"][i])]
    fig, axes = plt.subplots(len(idx), 5, figsize=(12, 2.6 * len(idx) + 0.6))
    for r, i in enumerate(idx):
        for c, (name, get) in enumerate(cols):
            axes[r, c].imshow(get(i))
            title = name if c != 2 else f"{name}\n(target: {CLASSES[targets[i]]})"
            axes[r, c].set_title(title if r == 0 or c == 2 else "", fontsize=9)
        for c, key in ((3, "untargeted"), (4, "targeted")):
            d = eot[key][i].astype(int) - images[i].astype(int)          # in [-8, 8]
            axes[r, c].imshow(np.clip(d * 8 + 128, 0, 255).astype(np.uint8))
            if r == 0:
                axes[r, c].set_title(f"Perturbation ({key}),\namplified 8x", fontsize=9)
        axes[r, 0].set_ylabel(CLASSES[labels[i]], fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("EOT adversarial images for SmolVLM (L-inf 8/255) - they fool it under all 8 transforms",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    out = FIG_DIR / "examples.png"
    fig.savefig(out, dpi=110, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
