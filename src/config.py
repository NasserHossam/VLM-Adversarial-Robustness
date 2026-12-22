"""Shared settings for every experiment (fixed for reproducibility)."""
import os
from pathlib import Path
import random
import numpy as np
import torch

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
# Datasets live in a short path to avoid the Windows 260-char path limit
DATA_DIR = Path(os.environ.get("VLM_DATA_DIR", Path.home() / "datasets"))
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"

# Runs on CPU locally; picks up a CUDA GPU automatically on Colab/Kaggle
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# VLM_FP32=1 keeps full precision on a GPU (small models), to stay comparable with the CPU results
DTYPE = torch.float16 if DEVICE == "cuda" and not os.environ.get("VLM_FP32") else torch.float32

# Models (Hugging Face / open_clip ids)
CLIP_MODEL = ("ViT-B-32-quickgelu", "openai")                   # surrogate for transfer attacks
SMALL_VLM = "HuggingFaceTB/SmolVLM-256M-Instruct"         # runs on the laptop CPU
GPU_VLMS = ["Qwen/Qwen2.5-VL-3B-Instruct",                # Colab/Kaggle only
            "llava-hf/llava-1.5-7b-hf"]

# Attack budget (pixels are in [0, 1])
EPSILON = 8 / 255       # L-infinity perturbation limit
PGD_STEPS = 100
PGD_STEP_SIZE = 1 / 255
N_ATTACK_SAMPLES = 100  # fixed images used for ALL attacks (10 per class)
IMAGE_SIZE = 224        # every test image is a 224x224 RGB file

# Imagenette: 10 easy ImageNet classes (folder order). Plain names so a small VLM knows them.
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
CLASSES = ["fish", "dog", "cassette player", "chainsaw", "church",
           "French horn", "garbage truck", "gas pump", "golf ball", "parachute"]


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


for d in (DATA_DIR, RESULTS_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True)
