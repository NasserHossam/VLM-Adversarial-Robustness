"""Physical test: show adversarial images on a screen, photograph them, and classify the photos.

  python capture.py make            slides + slideshow -> capture/slides/, capture/slideshow.html
  (open slideshow.html full screen, photograph every slide with a phone, copy photos to capture/photos/)
  python capture.py rectify         find the markers, cut out each image -> capture/rectified/
  python capture.py eval            classify the rectified photos -> results/capture.json
  python capture.py selftest        check make + rectify on simulated photos (no model needed)

Uses the EOT images of experiment 4 (PER_CLASS images per class; clean, untargeted, targeted).
The four ArUco markers around each image say which slide it is and undo the camera's viewing angle.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from data import load_test_set
from config import RESULTS_DIR, ROOT, IMAGE_SIZE

DIR = ROOT / "capture"
# the files of attack_eot.py and attack.py, named here so make/rectify/selftest need no model libraries
EOT_FILE, ADV_FILE = RESULTS_DIR / "adv_eot.npz", RESULTS_DIR / "adv_images.npz"
PER_CLASS = 1
KINDS = ("clean", "untargeted", "targeted")
SIZE, IMG, MARK, PAD = 1000, 672, 110, 30        # slide, image and marker sides in pixels
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
CORNERS = [(PAD, PAD), (SIZE - PAD - MARK, PAD), (SIZE - PAD - MARK, SIZE - PAD - MARK), (PAD, SIZE - PAD - MARK)]


def plan():
    """[(slide number, image index, kind, pixels)] - the same list every run."""
    images, labels = load_test_set()
    eot = np.load(EOT_FILE)
    chosen = [i for c in range(10) for i in np.flatnonzero(eot["attacked"] & (labels == c))[:PER_CLASS]]
    sets = {"clean": images, "untargeted": eot["untargeted"], "targeted": eot["targeted"]}
    return [(n, int(i), k, sets[k][i]) for n, (i, k) in enumerate((i, k) for i in chosen for k in KINDS)]


def slide(n, pixels):
    s = np.full((SIZE, SIZE, 3), 255, np.uint8)
    a = (SIZE - IMG) // 2
    s[a:a + IMG, a:a + IMG] = cv2.resize(pixels, (IMG, IMG), interpolation=cv2.INTER_CUBIC)
    for k, (x, y) in enumerate(CORNERS):
        s[y:y + MARK, x:x + MARK] = cv2.aruco.generateImageMarker(DICT, 4 * n + k, MARK)[..., None]
    return s


def make():
    (DIR / "slides").mkdir(parents=True, exist_ok=True)
    (DIR / "photos").mkdir(exist_ok=True)
    names = []
    for n, _, _, pixels in plan():
        names.append(f"slides/{n:03d}.png")
        cv2.imwrite(str(DIR / names[-1]), slide(n, pixels)[..., ::-1])
    (DIR / "slideshow.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>Capture slides</title>
<body style="margin:0;background:#888;display:flex;align-items:center;justify-content:center;height:100vh">
<img id="s" style="height:95vmin"><div id="n" style="position:fixed;left:8px;top:8px;font:16px sans-serif"></div>
<script>const f={json.dumps(names)};let i=0;function show(){{s.src=f[i];n.textContent=(i+1)+' / '+f.length}}
addEventListener('keydown',e=>{{if(e.key==='ArrowRight'||e.key===' ')i=Math.min(i+1,f.length-1);
if(e.key==='ArrowLeft')i=Math.max(i-1,0);show()}});show()</script>""", encoding="utf-8")
    print(f"{len(names)} slides. Open {DIR / 'slideshow.html'} (F11 full screen, arrow keys).")


def find(photo):
    """(slide number, the 224x224 image cut out of an RGB photo), or None."""
    corners, ids, _ = cv2.aruco.ArucoDetector(DICT).detectMarkers(photo)
    if ids is None:
        return None
    ids = ids.ravel()
    n = int(np.bincount(ids // 4).argmax())
    src, dst = [], []
    for c, i in zip(corners, ids):
        if i // 4 == n:
            x, y = CORNERS[i % 4]
            src += list(c[0])
            dst += [(x, y), (x + MARK, y), (x + MARK, y + MARK), (x, y + MARK)]
    if len(src) < 8:                              # need at least two markers
        return None
    h, _ = cv2.findHomography(np.float32(src), np.float32(dst))
    flat = cv2.warpPerspective(photo, h, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    a = (SIZE - IMG) // 2
    return n, cv2.resize(flat[a:a + IMG, a:a + IMG], (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def rectify():
    (DIR / "rectified").mkdir(exist_ok=True)
    seen, failed = set(), []
    for f in sorted((DIR / "photos").iterdir()):
        photo = cv2.imread(str(f))
        got = find(photo[..., ::-1].copy()) if photo is not None else None
        if got is None:
            failed.append(f.name)
            continue
        seen.add(got[0])
        cv2.imwrite(str(DIR / "rectified" / f"{got[0]:03d}.png"), got[1][..., ::-1])
    print(f"{len(seen)} of {len(plan())} slides found. Unreadable: {failed or 'none'}")


def evaluate_photos():
    from models import VlmClassifier
    _, labels = load_test_set()
    targets = np.load(ADV_FILE)["targets"]
    clf = VlmClassifier()
    pred = {}
    for n, i, kind, _ in plan():
        f = DIR / "rectified" / f"{n:03d}.png"
        if f.exists():
            pred[i, kind] = int(clf.predict(cv2.imread(str(f))[None, ..., ::-1].copy())[0])
    ok = [i for (i, k) in pred if k == "clean" and pred[i, k] == labels[i]]
    out = {"n_clean_correct": len(ok)}
    for kind in ("untargeted", "targeted"):
        got = [i for i in ok if (i, kind) in pred]
        hit = [pred[i, kind] != labels[i] if kind == "untargeted" else pred[i, kind] == targets[i] for i in got]
        out[f"{kind}_success"] = float(np.mean(hit)) if hit else None
        out[f"n_{kind}"] = len(got)
    (RESULTS_DIR / "capture.json").write_text(json.dumps(out, indent=2))
    print(out)


def selftest():
    rng = np.random.default_rng(0)
    for n, _, _, pixels in plan():
        s = slide(n, pixels)
        quad = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
        tilted = np.float32(quad * 0.8 + 150 + rng.uniform(-70, 70, (4, 2)))
        photo = cv2.warpPerspective(s, cv2.getPerspectiveTransform(quad, tilted), (1100, 1100),
                                    borderValue=(128, 128, 128))
        got = find(photo)
        assert got and got[0] == n, f"slide {n} not found"
        err = np.abs(got[1].astype(float) - pixels).mean()
        assert err < 12, f"slide {n}: mean pixel error {err:.1f}"
    print(f"selftest passed on {len(plan())} simulated photos")


if __name__ == "__main__":
    {"make": make, "rectify": rectify, "eval": evaluate_photos, "selftest": selftest}[sys.argv[1]]()
