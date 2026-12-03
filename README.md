# Adversarial Robustness of Vision-Language Models

Do adversarial images that fool a vision-language model (VLM) survive everyday image handling
such as JPEG compression, screenshots, resizing and cropping? This project attacks CLIP and the
SmolVLM-256M VLM with L-inf PGD and measures how much of each attack is left after each transform.

> [!IMPORTANT]
> **Key result:** JPEG, resizing and cropping wipe out a naive attack on SmolVLM (as low as 9% success),
> but an attacker who optimises *through* them (EOT) fools it on **100%** of images under every
> transform, at the same invisible 8/255 budget and only minutes per image on a laptop CPU.
> Transforms that happen to remove an attack are not a defence.
> Two limits: the EOT attack carries over to new colour, noise and codec changes but only partly to
> stronger compression, resizing and rotation; and in the model's own free-text answers it reliably
> breaks the true answer (96%) but rarely makes the model say the attacker's chosen class (17%).
>
> ![Attack survival](figures/survival.png)

Full write-up: [REPORT.md](REPORT.md) · Status: six experiments done on CLIP and SmolVLM-256M;
a larger VLM (Qwen2.5-VL-3B, GPU) is next.

## Results

100 Imagenette images (10 classes), L-inf budget 8/255. Attack success is counted only on images
the model gets right when clean, after the same transform. Full numbers:
[results/step2_table.md](results/step2_table.md).

| Transform | CLIP, own attack (untargeted / targeted) | SmolVLM, CLIP attack transferred | SmolVLM, own attack | SmolVLM, own EOT attack* |
|---|---|---|---|---|
| None | 100 / 100% | 11 / 0% | 100 / 100% | 100 / 100% |
| Screenshot 125% | 100 / 100% | 10 / 1% | 100 / 100% | 100 / 100% |
| JPEG 95 | 100 / 100% | 14 / 1% | 68 / 36% | 100 / 100% |
| JPEG 75 | 100 / 93% | 12 / 0% | 39 / 11% | 100 / 100% |
| JPEG 50 | 94 / 58% | 11 / 0% | 20 / 4% | 100 / 100% |
| Blur r=1 | 94 / 57% | 12 / 1% | 30 / 5% | 100 / 100% |
| Crop 90% | 38 / 6% | 18 / 1% | 17 / 1% | 100 / 100% |
| Downscale 50% | 63 / 16% | 10 / 1% | 9 / 3% | 100 / 100% |

\*EOT column: 40-image subset (4 clean-correct images per class), because each EOT step costs 4
forward/backward passes on CPU.

Findings:
1. **Screenshots never remove an attack** (100% on both models). Crops and downscaling remove most
   of it, and targeted attacks are always more fragile than untargeted ones.
2. **Attacks on SmolVLM are much more fragile than attacks on CLIP.** White-box PGD fools SmolVLM on
   every image in 1-3 steps (median), but near-invisible JPEG (quality 95) already removes a third
   of untargeted and two thirds of targeted successes; JPEG 50, crop and downscale bring it to the
   random-noise level.
3. **Attacks made on CLIP do not transfer to SmolVLM** (vision encoder: SigLIP): they flip 11% of
   its answers, the same as random noise of the same size (12%).
4. **A transform-aware (EOT) attacker gets through everything.** Averaging the gradient over 4
   random transforms per step (with straight-through gradients for JPEG) produces images that fool
   SmolVLM under all 8 transforms on 40/40 images, untargeted and targeted, with the same 8/255
   budget. It is more expensive - median 10 steps x 4 transforms vs. 1-3 plain steps - but still
   only minutes per image on a laptop CPU.
5. **EOT only partly generalises to unseen transforms** ([results/step5_heldout_table.md](results/step5_heldout_table.md),
   40 images). It keeps 83-100% (untargeted and targeted) under WebP, brightness, saturation and sensor
   noise, but falls to 53-78% untargeted / 11-22% targeted under JPEG 30, downscale 1/3 and a 5°
   rotation, and 38% / 3% under a crop + shrink + JPEG "messenger" chain. The plain attack gets
   0-31% on those. Colour and noise changes barely hurt either attack; geometry and strong
   compression are what remove them.
6. **In free-text answers the attack breaks the true answer but rarely says the target**
   ([results/step6_free_answers.csv](results/step6_free_answers.csv)). With no transform, 96% of EOT
   untargeted images make SmolVLM stop naming the true object ("Fish." becomes "Dog."), but only 17%
   of targeted images make it name the chosen class; it says something else ("Parrot.",
   "Guitar Case."). Under JPEG 50 / crop / messenger chain: 85 / 90 / 48% untargeted, 11 / 10 / 0%
   targeted. The 100% targeted rate above is a ranking among 10 class names, not what the model says.

   ![Unseen transforms](figures/heldout.png)
7. SmolVLM's clean accuracy is 81% with the open question "What is the main object?";
   listing the 10 options in the prompt made it worse (30%), so the open question is used.

**Control: random noise.** Random +/-8/255 sign noise ([src/control_noise.py](src/control_noise.py))
flips 1% of CLIP's answers (0-1% under every transform) and 12% of SmolVLM's.

**Caveats.** The plain SmolVLM attack stops as soon as it wins by a margin of 1 log-probability,
so it is a minimal attack - its fragility (finding 2) is partly a consequence of that. The EOT attack
was checked during optimisation on differentiable copies of the transforms; 2 of 80 runs did not pass
that check after 20 steps, but all 80 images succeed under the real PIL transforms and SmolVLM's real
preprocessing ([results/eval_vlm_eot.log](results/eval_vlm_eot.log)). Free-text answers are matched
to classes by keywords, which misses some reasonable answers ("clock tower" for church), so free-text
clean accuracy is only 60% and the free-text rates rest on 20-27 images. Results are for one small VLM
and 10 classes.

## Setup
Python 3.12. Local runs are CPU only; larger VLMs run on a Colab or Kaggle GPU.
```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python src/check_env.py
```
On Colab/Kaggle, install the default (CUDA) torch build instead of the CPU one.
Datasets download to `~/datasets` (override with `VLM_DATA_DIR`); model weights go to the Hugging Face cache.

## Models
| Role | Model | Where it runs |
|---|---|---|
| Attack surrogate | CLIP ViT-B/32 (OpenAI) | Laptop CPU |
| Small target VLM | SmolVLM-256M-Instruct | Laptop CPU |
| Larger target VLMs | Qwen2.5-VL-3B, LLaVA-1.5-7B | Colab/Kaggle GPU |

## Run (from the `src` folder, in order)
| Command | Step | Approx. CPU time |
|---|---|---|
| `python data.py` | Download Imagenette, fix the 100 test images | 2 min |
| `python attack.py` | PGD on CLIP, untargeted and targeted | 40 min (idle CPU) |
| `python evaluate.py clip` | CLIP under each transform | 3 min |
| `python evaluate.py vlm` | SmolVLM under each transform (CLIP attack transferred) | 2 h |
| `python control_noise.py` | Random-noise control | 15 min |
| `python attack_vlm.py` | White-box PGD on SmolVLM (resumable) | 40 min |
| `python evaluate.py vlm-whitebox` | SmolVLM own attack under each transform | 1.5 h |
| `python attack_eot.py` | EOT attack on SmolVLM, 40-image subset (resumable) | 2-7 min per image |
| `python evaluate.py vlm-eot` | EOT attack under each transform | 1 h |
| `python plot.py` | Survival figure | seconds |
| `python plot_examples.py` | Example-images figure | seconds |
| `python evaluate.py heldout` | Plain and EOT attacks under 8 unseen transforms | 1.5 h |
| `python plot_heldout.py` | Unseen-transforms figure | seconds |
| `python free_answer.py` | SmolVLM's own free-text answers on the EOT images | 1 h |

## Layout
- `src/config.py` - shared settings (seed, epsilon, PGD steps, model ids, classes, paths)
- `src/data.py` - fixed 100-image test set (10 per class)
- `src/models.py` - CLIP zero-shot classifier and SmolVLM answer-likelihood classifier
- `src/attack.py` - L-inf PGD on CLIP
- `src/attack_vlm.py` - L-inf PGD through SmolVLM (differentiable preprocessing in `models.py`)
- `src/attack_eot.py` - EOT attack through differentiable versions of the transforms
- `src/control_noise.py` - random-noise control
- `src/transforms.py` - the 8 seen transforms and 8 held-out (unseen) ones
- `src/evaluate.py`, `src/plot.py`, `src/plot_examples.py`, `src/plot_heldout.py` - survival evaluation and figures
- `src/free_answer.py` - checks what SmolVLM actually says (free text, not ranked class names)
- `src/check_env.py` - loads CLIP and the small VLM and runs one image through each
- `results/` - JSON metrics and tables
- `figures/` - all plots
- `models/` - fine-tuned weights (not committed)
