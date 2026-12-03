"""Control: how often do answers flip under RANDOM noise of the same size as the attack?

Random +/-8/255 sign noise (same L-inf size as PGD), rounded to uint8.
If a model flips as often under random noise as under the attack, the attack is doing nothing.
Output: results/control_noise.json
"""
import json

import numpy as np

from config import EPSILON, RESULTS_DIR, SEED
from data import load_test_set
from evaluate import to_clip_size
from transforms import TRANSFORMS


def noisy(images, seed=SEED):
    rng = np.random.default_rng(seed)
    noise = rng.choice([-1, 1], size=images.shape) * round(EPSILON * 255)
    return np.clip(images.astype(int) + noise, 0, 255).astype(np.uint8)


def main():
    from models import ClipClassifier, VlmClassifier
    images, labels = load_test_set()
    noise = noisy(images)
    out = {}
    clip = ClipClassifier()
    out[clip.name] = {}
    for t, tf in TRANSFORMS.items():   # CLIP is fast: all transforms
        pc = clip.predict(np.stack([to_clip_size(tf(a)) for a in images]))
        pn = clip.predict(np.stack([to_clip_size(tf(a)) for a in noise]))
        ok = pc == labels
        out[clip.name][t] = float((pn[ok] != labels[ok]).mean())
    vlm = VlmClassifier()                # SmolVLM is slow: no transform only
    pc, pn = vlm.predict(images), vlm.predict(noise)
    ok = pc == labels
    out[vlm.name] = {"none": float((pn[ok] != labels[ok]).mean())}
    (RESULTS_DIR / "control_noise.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
