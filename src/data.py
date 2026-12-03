"""Fixed test set: 100 Imagenette validation images (10 per class), 224x224, uint8.

The set is saved once to results/test_set.npz so every attack and every model
sees exactly the same images.
"""
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from config import (DATA_DIR, RESULTS_DIR, IMAGENETTE_URL, CLASSES,
                    N_ATTACK_SAMPLES, IMAGE_SIZE, SEED)

TEST_SET = RESULTS_DIR / "test_set.npz"


def download_imagenette() -> Path:
    root = DATA_DIR / "imagenette2-160"
    if root.exists():
        return root
    archive = DATA_DIR / "imagenette2-160.tgz"
    if not archive.exists():
        print(f"Downloading {IMAGENETTE_URL} ...")
        urllib.request.urlretrieve(IMAGENETTE_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(DATA_DIR, filter="data")
    return root


def center_crop_resize(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC), dtype=np.uint8)


def build_test_set():
    root = download_imagenette()
    class_dirs = sorted((root / "val").iterdir())
    assert len(class_dirs) == len(CLASSES)
    rng = np.random.default_rng(SEED)
    per_class = N_ATTACK_SAMPLES // len(CLASSES)
    images, labels, files = [], [], []
    for label, d in enumerate(class_dirs):
        paths = sorted(d.glob("*.JPEG"))
        for i in rng.choice(len(paths), per_class, replace=False):
            images.append(center_crop_resize(paths[i]))
            labels.append(label)
            files.append(f"{d.name}/{paths[i].name}")
    np.savez_compressed(TEST_SET, images=np.stack(images), labels=np.array(labels),
                        files=np.array(files))
    print(f"Saved {len(images)} images to {TEST_SET}")


def load_test_set():
    """Returns images (N, H, W, 3) uint8 and labels (N,)."""
    if not TEST_SET.exists():
        build_test_set()
    d = np.load(TEST_SET)
    return d["images"], d["labels"]


if __name__ == "__main__":
    build_test_set()
