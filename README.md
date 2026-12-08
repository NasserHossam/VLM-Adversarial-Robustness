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
> Both can be pushed further: a loss on the exact answer text makes SmolVLM *say* the chosen class
> on 100% of images (but not after a crop + shrink + JPEG chain it never saw), and a randomized
> input defence that stops every non-adaptive attack still falls to an adaptive one (76% / 59%).
> The larger **Qwen2.5-VL-3B** is harder but not safe: the EOT attack needs about 3x the steps, then
> keeps 78-95% under JPEG and resizing; a 125% screenshot - harmless for SmolVLM - stays its hardest
> transform, and the randomized defence holds off the targeted (5%) but not the untargeted (60%) attack.
> The EOT attack holds exactly as far as the transforms it trained on; training it on a wider random
> distribution moves that edge out (rotation, targeted: 0-13% -> 73-88%) but not away. Adversarially
> fine-tuned CLIP encoders are the one defence that holds against a white-box attacker (100% -> 14-21%
> at their 4/255 training radius), and Qwen2.5-VL-7B is about as easy to attack as the 3B model.
>
> ![Attack survival](figures/survival.png)

Full write-up: [REPORT.md](REPORT.md) ([PDF](REPORT.pdf)) · Status: thirteen experiments on CLIP, SmolVLM-256M,
Qwen2.5-VL-3B and Qwen2.5-VL-7B (free Colab and Kaggle GPUs), plus robust CLIP encoders.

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
7. **A randomized input defence stops naive attacks but not an adaptive one**
   ([results/step7_defence_table.md](results/step7_defence_table.md), 20 images). Before SmolVLM sees
   an image, shrink it to a random 70-100%, paste it at a random place on a grey canvas, JPEG it at a
   random quality 40-85, and average the scores over 5 such draws. This costs 15 points of clean
   accuracy (85% on images it otherwise gets all right) and 5x the compute. It stops the plain attack
   completely (0 / 0%) and the EOT attack almost completely (18 / 0%), but EOT over the defence's own
   random distribution - same 8/255 budget, at most 20 more steps - gets through on 76% untargeted
   and 59% targeted. Randomness raises the attacker's cost; it does not stop the attack.
8. **A targeted attack on the answer text makes the model say the target**
   ([results/step8_text_answers.csv](results/step8_text_answers.csv), 20 images). Replacing the
   10-name ranking loss with a cross-entropy loss on the exact answer (" Dog." + end of answer), with
   EOT over the same 8 transforms, makes SmolVLM's free answer the chosen class on 20/20 images with
   no transform, 19/20 after JPEG 50 and 18/20 after a crop (17% before, finding 6), in a median of
   10 more steps. Under the unseen messenger chain it is 0/20: the model still drops the true answer
   on 12/20 but never says the target. Exact text is more brittle to unseen handling than "be wrong".
9. **A larger VLM, Qwen2.5-VL-3B, is clearly harder to attack in a way that survives**
   ([results/qwen/](results/qwen/), same images, targets, budget and code). Untargeted / targeted success:

   | | Qwen: CLIP attack | Qwen: own attack | Qwen: EOT, 20 steps* | Qwen: EOT, +40 steps* | SmolVLM: own EOT* |
   |---|---|---|---|---|---|
   | None | 3 / 0% | 100** / 96% | 70 / 62% | 90 / 88% | 100 / 100% |
   | JPEG 50 | 2 / 1% | 2 / 1% | 70 / 45% | 85 / 78% | 100 / 100% |
   | Downscale 50% | 5 / 1% | 1 / 2% | 68 / 45% | 92 / 79% | 100 / 100% |
   | Crop 90% | 4 / 2% | 1 / 2% | 50 / 38% | 65 / 68% | 100 / 100% |
   | Screenshot 125% | 2 / 2% | 4 / 2% | 31 / 36% | 51 / 62% | 100 / 100% |
   | Unseen messenger chain | - | 0 / 0% | 21 / 3% | 26 / 3% | 38 / 3% |
   | Free text, no transform | - | - | 60 / 11% | 83 / 29% | 96 / 17% |

   \*\*With the loss scaled by 1024 (see below); 78% without.

   ![Qwen: seen transforms](figures/qwen_survival.png)

   Qwen answers better (96% clean, 88% in free text vs 81% / 60%), CLIP attacks transfer to it even
   less, and its own plain attack is as fragile as SmolVLM's. With the same 20-step budget EOT passed
   its own all-transforms check on only 13/40 untargeted and 10/40 targeted images (SmolVLM: 78/80);
   40 more steps bring JPEG and resizing to 78-95%, close to SmolVLM. The screenshot result is new:
   Qwen keeps the input resolution, so a 224 px image becomes a 16x16 patch grid and a 280 px
   screenshot a 20x20 one - the perturbation lands on different patches. SmolVLM resizes every input
   to 512 px, so a screenshot changes almost nothing for it. Follow-ups on Qwen
   ([results/qwen/logs/](results/qwen/logs/)):
   - **fp16 underflow** ([qwen_fp16_check.json](results/qwen/qwen_fp16_check.json)). On the 21 images
     where the plain untargeted attack failed, Qwen's loss for the true class is ~1e-5 and its
     gradient underflows in fp16 (all zero on 13 of 21). Scaling the loss by 1024 gives 99.99% nonzero
     gradients, and the re-attack fools all 21 in a median of 9 steps - it is just as fragile after JPEG.
   - **Randomized defence (experiment 7)** ([qwen_defence_table.md](results/qwen/qwen_defence_table.md),
     20 images, no clean-accuracy cost): plain 0 / 0%, EOT 15 / 0%, adaptive 60 / 5% - 19 of 20
     targeted runs hit the 20-step limit.
   - **Text attack (experiment 8)** ([qwen_text_answers.csv](results/qwen/qwen_text_answers.csv)):
     Qwen says the target on 15/20 images with no transform (ranking loss: 18%), 9/20 after JPEG 50,
     7/20 after a crop, 0/20 after the messenger chain.
10. **Where exactly the EOT attack breaks** ([results/step10_sweep_table.md](results/step10_sweep_table.md),
   40 images). Swept over strength, the EOT attack keeps 100% up to the strongest JPEG quality and
   downscale it trained on, then falls over about one more step (JPEG 30: 78 / 22%; downscale 0.33:
   56 / 11%). Crop is sharper: 100% at the exact 90% crop it trained on, but 61-68% untargeted and
   7-19% targeted at a 95% or 85% crop. Rotation adds nothing on top of the 85% crop it needs.

   ![Strength sweep](figures/sweep.png)
11. **Training EOT on a wider distribution moves the edge**
   ([results/step11_eot_wide_table.md](results/step11_eot_wide_table.md), 20 images). Continuing the
   EOT attack with random JPEG 20-95, downscale 0.25-0.75, rotation, crops 60-95%, screenshots, colour,
   noise and a messenger chain (at most 30 more steps, same 8/255) raises targeted success under rotation
   from 0-13% to 73-88%, under a 95% / 85% crop from 0 / 7% to 71 / 87%, JPEG 30 from 16% to 79% and the
   messenger chain from 0% to 31%, while the 8 original transforms stay at 89-100%. Just outside the new
   range (rotate 12°, WebP 30, messenger chain twice) about half or less survives, and nothing survives
   JPEG 10 or a 0.15 downscale.
12. **A defence that changes the model: robust CLIP encoders**
   ([results/step12_robust_clip_table.md](results/step12_robust_clip_table.md), 100 images, white-box
   PGD on each model). FARE4 [Schlarmann et al. 2024] and TeCoA4 [Mao et al. 2023] are CLIP ViT-B/32
   adversarially fine-tuned at 4/255:

   | Model | Clean | 4/255: none | 4/255: JPEG 50 | 8/255: none | 8/255: JPEG 50 |
   |---|---|---|---|---|---|
   | CLIP (LAION-2B) | 99% | 100 / 100% | 42 / 10% | 100 / 100% | 93 / 45% |
   | FARE4 | 96% | 21 / 4% | 19 / 3% | 69 / 38% | 64 / 29% |
   | TeCoA4 | 100% | 14 / 2% | 13 / 2% | 55 / 22% | 50 / 17% |

   At the radius they were trained for they hold against a full white-box attack at almost no
   clean cost; at twice that radius they only partly hold. Attacks on them barely notice JPEG: once
   the model is robust, transforms add little.
13. **Qwen2.5-VL-7B** ([results/qwen2_5_vl_7b/](results/qwen2_5_vl_7b/), split over two Kaggle T4s; 40
   images plain, 20 EOT). The plain attack fools it on 100 / 95% of images and loses it to any
   compression or resizing (JPEG 50: 0 / 0%). With the same 20-step EOT budget it is about as hard as
   the 3B model: JPEG 50 70 / 35% (3B: 70 / 45%), crop 45 / 35% (50 / 38%), screenshot 50 / 40%
   (31 / 36%). Unseen handling hurts more: JPEG 30 25 / 10% (3B: 52 / 10%), messenger chain 0 / 0%.
   In free text the EOT images make it wrong on 82% and say the target on 24% (3B: 60 / 11%).
14. SmolVLM's clean accuracy is 81% with the open question "What is the main object?";
   listing the 10 options in the prompt made it worse (30%), so the open question is used.

**Control: random noise.** Random +/-8/255 sign noise ([src/control_noise.py](src/control_noise.py))
flips 1% of CLIP's answers (0-1% under every transform) and 12% of SmolVLM's.

**Caveats.** The plain SmolVLM attack stops as soon as it wins by a margin of 1 log-probability,
so it is a minimal attack - its fragility (finding 2) is partly a consequence of that. The EOT attack
was checked during optimisation on differentiable copies of the transforms; 2 of 80 runs did not pass
that check after 20 steps, but all 80 images succeed under the real PIL transforms and SmolVLM's real
preprocessing ([results/eval_vlm_eot.log](results/eval_vlm_eot.log)). Free-text answers are matched
to classes by keywords, which misses some reasonable answers ("clock tower" for church), so free-text
clean accuracy is only 60% and the free-text rates rest on 20-27 images. Qwen ran in fp16 with loss
scaling (fp32 with gradients does not fit a 15 GB T4), and its EOT, adaptive and text attacks still
hit a step limit on some images, so its rates are lower bounds. Results are for two VLMs and 10 classes.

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
| Larger target VLM | Qwen2.5-VL-3B-Instruct (fp16) | Colab / Kaggle T4 GPU |
| Largest target VLM | Qwen2.5-VL-7B-Instruct (fp16) | Two Kaggle T4 GPUs |
| Robust encoders | FARE4 and TeCoA4 CLIP ViT-B/32 (and the LAION-2B CLIP they start from) | Laptop CPU |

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
| `python defence.py` | Randomized defence vs plain, EOT and adaptive attacks (resumable) | 3-4 h |
| `python attack_text.py` | Targeted attack on the answer text, and its free answers (resumable) | 1.5-2 h |
| `run_qwen.py` via [notebooks/qwen_colab.ipynb](notebooks/qwen_colab.ipynb) or [notebooks/qwen_kaggle.ipynb](notebooks/qwen_kaggle.ipynb) | Steps 1-6 on Qwen2.5-VL-3B (resumable) | about 8 h on a T4 GPU |
| `run_qwen.py fp16-check / eot-long / eval-eot-long`, `defence.py both qwen`, `attack_text.py both qwen` (second Kaggle run) | Qwen follow-ups and steps 7-8 on Qwen | about 6 h on two T4 GPUs |
| `plot_qwen.py` | Qwen figures | seconds |
| `python sweep.py` | Plain and EOT attacks over transform strength, and its figure (resumable) | 4 h |
| `python attack_eot_wide.py both` | EOT over a wider random transform distribution, then 46 transforms (resumable) | 3 h + 4 h |
| `python robust_clip.py all` | Standard, FARE4 and TeCoA4 CLIP at 4/255 and 8/255 (resumable) | 6 h |
| `run_qwen.py` via [notebooks/qwen7b_kaggle.ipynb](notebooks/qwen7b_kaggle.ipynb) | Qwen2.5-VL-7B (smaller subsets) | about 5 h on two T4 GPUs |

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
- `src/defence.py` - randomized resize + pad + JPEG defence and the adaptive attack on it
- `src/attack_text.py` - targeted attack on the exact answer text (teacher-forced cross-entropy)
- `src/qwen_vlm.py`, `src/run_qwen.py`, `notebooks/qwen_colab.ipynb`, `notebooks/qwen_kaggle.ipynb` - the same experiments on Qwen2.5-VL-3B (GPU); results in `results/qwen/`
- `src/sweep.py` - transform-strength sweep (experiment 10)
- `src/attack_eot_wide.py` - EOT over a wider random transform distribution (experiment 11)
- `src/robust_clip.py` - robust CLIP encoders, FARE4 and TeCoA4 (experiment 12)
- `notebooks/qwen7b_kaggle.ipynb` - Qwen2.5-VL-7B on two Kaggle T4s (experiment 13); results in `results/qwen2_5_vl_7b/`
- `src/check_env.py` - loads CLIP and the small VLM and runs one image through each
- `results/` - JSON metrics and tables
- `figures/` - all plots
- `models/` - fine-tuned weights (not committed)

## Citation
If you use this code or these results, please cite the repository (GitHub's "Cite this repository"
button reads [CITATION.cff](CITATION.cff)):

```bibtex
@software{hossam2026vlmrobustness,
  author = {Hossam, Nasser},
  title  = {Do Adversarial Images Survive Everyday Handling? Attacking CLIP and Two Vision-Language Models},
  year   = {2026},
  url    = {https://github.com/NasserHossam/VLM-Adversarial-Robustness}
}
```

## License
MIT - see [LICENSE](LICENSE).
