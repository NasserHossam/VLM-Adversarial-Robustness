# Do Adversarial Images Survive Everyday Handling? Attacking CLIP and a Small Vision-Language Model

**Individual research project — Adversarial robustness of vision-language models**
Author: Nasser Hossam · December 2026

## Abstract

Everyday image handling stops a naive adversarial attack on a small vision-language model (VLM), but it does not stop an attacker who plans for it. With a budget of L∞ = 8/255, a transform-aware attack fooled SmolVLM-256M on 100% of 40 test images under all eight transforms tested. This held for both untargeted and targeted attacks, with JPEG down to quality 50, a 10% crop, 50% downscaling and a Gaussian blur. Two follow-up checks set its limits: the attack only partly survives *unseen* stronger compression, resizing and rotation, and in the model's own free-text answers it reliably destroys the true answer but rarely makes the model say the attacker's chosen class.

The study uses 100 Imagenette images (10 classes). Each attack is measured after eight everyday transforms: JPEG at three qualities, 50% downscaling, a 125% "screenshot" rescale, a 90% centre crop and a Gaussian blur. Six findings:

1. A projected-gradient-descent (PGD) attack on CLIP ViT-B/32 survives screenshots and high-quality JPEG completely. Crops and downscaling remove most of it, and targeted attacks are always more fragile than untargeted ones.
2. The same images do not transfer to SmolVLM, whose vision encoder is SigLIP. They flip 11% of its answers, the same rate as random noise of the same size (12%).
3. A minimal white-box PGD attack on SmolVLM succeeds on every image in a median of 1–3 steps. It is very fragile: JPEG at quality 95 already removes a third of the untargeted and two thirds of the targeted successes.
4. An Expectation-over-Transformation (EOT) attack [5] removes that fragility. It optimises through differentiable copies of the transforms, with straight-through gradients for JPEG [6], and reaches 100% under every transform at the same budget. It costs only about 15–20 times more gradient computations.
5. Under eight *unseen* transforms the EOT attack keeps 83–100% success against new colour, brightness, noise and codec (WebP) changes, but falls to 53–78% untargeted and 11–22% targeted under JPEG 30, a 1/3 downscale and a 5° rotation. The plain attack gets 0–31% on those.
6. When SmolVLM answers in free text, 96% of untargeted EOT images make it stop naming the true object, but only 17% of targeted images make it name the target. The 100% targeted rate is a ranking among 10 class names, not what the model says.

Transforms that happen to remove an attack are therefore not a defence; robustness has to be measured against an attacker who knows the transforms.

## 1. Introduction and objectives

Adversarial examples are inputs changed by a small, deliberate amount so that a model gives a wrong answer [1, 2]. Vision-language models such as LLaVA, Qwen-VL and SmolVLM answer questions about images. They inherit this weakness from their vision encoders [11, 12], which matters because they are increasingly used to read images that users upload or that come from the web.

An attacked image rarely reaches a model untouched. It is usually compressed to JPEG, resized for a thumbnail, cropped, or captured in a screenshot. Earlier work on image classifiers found that such transforms can remove some perturbations [7, 8], that adversarial images can survive being printed and photographed [4], and that an attacker can make perturbations robust to them [5]. **This project asks whether these effects hold for a modern VLM:** do adversarial images that fool a VLM survive everyday handling, and what does it cost an attacker to make them survive?

**Research questions.**

1. How much of a white-box attack on CLIP survives each everyday transform?
2. Do CLIP-made adversarial images transfer to a VLM with a different vision encoder?
3. How much of a white-box attack on the VLM itself survives each transform?
4. Can an attacker who optimises through the transforms (EOT) make the attack survive all of them, and at what cost?
5. Does that attack also survive transforms it was not optimised for?
6. Does the attack change what the VLM actually *says*, not only how it ranks a fixed list of answers?

**Threat model.** The attacker has full white-box access to the model's weights and gradients. The perturbation is bounded by L∞ ≤ 8/255 (pixels in [0, 1]), the standard budget for ImageNet-scale images [3]. Adversarial images are saved as 8-bit PNG, so the budget is measured after rounding. The defender does not train or change the model; the only "defence" is whatever transforms the image goes through on its way.

**Metrics.**

- **Clean accuracy:** the share of clean images the model classifies correctly after each transform.
- **Attack success:** measured only on images the model classifies correctly *when clean, after the same transform*. Untargeted success is any wrong answer. Targeted success is the attacker's chosen wrong class.

Measuring success on clean-correct images separates "the attack survived" from "the transform alone broke the model".

## 2. Data, models and transforms

**Dataset.** Imagenette [10] is a 10-class subset of ImageNet: fish (tench), dog (English springer), cassette player, chainsaw, church, French horn, garbage truck, gas pump, golf ball and parachute. Its classes are distinct and easy to name in words, which suits a VLM. The test set has 10 random validation images per class (100 in total, seed 42), centre-cropped and resized to 224×224 with bicubic interpolation. It is saved once and reused by every experiment.

Each targeted attack uses a fixed target class per image, drawn at random from the 9 wrong classes (seed 42). Every model and attack uses the same target.

**Models.**

| Role | Model | Vision encoder | Input | Clean accuracy |
|---|---|---|---|---|
| Surrogate and white-box target | CLIP ViT-B/32 (OpenAI) [13] | ViT-B/32 | 224×224 | 100% |
| Target VLM | SmolVLM-256M-Instruct [14] | SigLIP-base [15] | 512×512 | 81% |

**CLIP as a classifier.** Zero-shot classification averages the text embeddings of five prompt templates per class ("a photo of a {}.", "a blurry photo of a {}.", and three others). The model uses the `ViT-B-32-quickgelu` weights from OpenCLIP.

**SmolVLM as a classifier.** A VLM produces free text, so attacking it needs a score for each class. The model is asked *"What is the main object in this image? Answer with just its name."* Each class is then scored by the summed log-likelihood of its name as the answer. The prediction is the class with the highest score, and the 10 scores are used as logits in the attack loss.

Three implementation details matter:

- **Speed:** the image and prompt are run once and their key-value cache is copied to the 10 candidate answers. This made scoring 12× faster (27 s to 2.3 s per image on CPU) with identical results.
- **Prompt choice:** two alternatives were tested. Averaging the log-likelihood per token reached only 58% clean accuracy, and listing the 10 options in the prompt reached only 30%. The open question with summed scores reached 81% and is used throughout.
- **Preprocessing:** image splitting is turned off, so each image is a single 512×512 view. For gradient attacks, the processor's resize-and-normalise step is rebuilt in PyTorch (bicubic with antialiasing, mean = std = 0.5). This makes the model differentiable end to end from the 224×224 pixels.

**Everyday transforms.** All eight are deterministic and implemented with PIL. The output is evaluated by each model's *own* real preprocessing.

| Transform | What it simulates | Implementation |
|---|---|---|
| None | Image used as saved | Identity |
| JPEG 95 / 75 / 50 | Saving or uploading to a site or messenger | PIL JPEG at that quality |
| Downscale 50% | Thumbnail or low-resolution copy | Bilinear down to 112 px and back up |
| Screenshot 125% | Screenshot on a 125%-scaled Windows display | Bicubic upscale to 280 px, lossless |
| Crop 90% | Quick crop before sharing | Centre 90% crop, bicubic resize back |
| Blur r=1 | Mild smoothing or filtering | Gaussian blur, radius 1 |

## 3. Experiment 1 — CLIP attack and its survival

**Method.** The attack is L∞ PGD [3] with a random start, ε = 8/255, step size 1/255 and 100 steps, on CLIP's cross-entropy loss. It is run untargeted (increase the loss of the true class) and targeted (decrease the loss of the target class). The attack uses its full step budget, with no early stopping.

**Result.** The attack succeeds on 100% of the images in both modes, with a measured L∞ of exactly 8/255.

| Transform | Untargeted | Targeted |
|---|---|---|
| None | 100% | 100% |
| Screenshot 125% | 100% | 100% |
| JPEG 95 | 100% | 100% |
| JPEG 75 | 100% | 93% |
| JPEG 50 | 94% | 58% |
| Blur r=1 | 94% | 57% |
| Downscale 50% | 63% | 16% |
| Crop 90% | 38% | 6% |

CLIP's clean accuracy stays at 99–100% under every transform, so the drop is caused by the attack weakening, not by the model failing.

Three patterns emerge, and they repeat in every later experiment:

- **Upscaling preserves the attack.** A 125% screenshot interpolates between pixels and keeps all of their information, so it never removes anything.
- **Geometric change hurts most.** A crop shifts the perturbation relative to CLIP's 32-pixel patch grid and rescales it. A downscale discards half of the high-frequency content the perturbation lives in.
- **Targeted attacks are always more fragile.** Pushing the model to one specific class needs a more precise pattern than pushing it to any wrong one.

**Control: random noise.** Random ±8/255 sign noise flips 1% of CLIP's answers (0–1% under every transform). The 100% success is therefore due to the optimisation, not the noise budget.

## 4. Experiment 2 — Transfer from CLIP to SmolVLM

**Method.** The CLIP adversarial images from Experiment 1 are given unchanged to SmolVLM and evaluated under every transform.

**Result.** The attack **does not transfer**. Untargeted success is 10–18% under every transform and targeted success is 0–1%. Random ±8/255 noise of the same size flips 12% of SmolVLM's answers, so the CLIP perturbation does no better than chance.

SmolVLM's clean accuracy (70–83% depending on the transform) is clearly lower than CLIP's, and a 90% crop or 50% downscale costs it about 10 points by itself.

Three differences likely explain the lack of transfer:

- **Encoder:** SigLIP is a different architecture trained on different data with a different loss [15].
- **Resolution:** SmolVLM upsamples the 224-pixel image to 512 before encoding, so a perturbation shaped for a 32-pixel patch grid lands on a different grid.
- **Language model:** the language model between the encoder and the answer can absorb small changes in the visual features.

Transfer from a single surrogate is known to be weak without ensembles or input diversity [11]. This result shows that the effect also holds across vision encoders.

## 5. Experiment 3 — White-box attack on SmolVLM and its survival

**Method.** PGD runs through the full differentiable model: from 224×224 pixels, through the rebuilt preprocessing, to the 10 class scores. Settings are L∞ = 8/255, step size 1/255, a random start and up to 40 steps. The attack stops as soon as it wins by a margin of 1 log-probability. In untargeted mode a wrong class leads the true class by that margin; in targeted mode the target leads every other class by that margin. Only the 81 images SmolVLM gets right when clean are attacked.

**Result.** The attack succeeds on 81 of 81 images in both modes. It needs a median of 1 step untargeted (maximum 3) and 3 steps targeted (maximum 7), with a mean absolute perturbation of 3.9/255. SmolVLM is far easier to fool than CLIP was with transferred images.

| Transform | Untargeted | Targeted |
|---|---|---|
| None | 100% | 100% |
| Screenshot 125% | 100% | 100% |
| JPEG 95 | 68% | 36% |
| JPEG 75 | 39% | 11% |
| Blur r=1 | 30% | 5% |
| JPEG 50 | 20% | 4% |
| Crop 90% | 17% | 1% |
| Downscale 50% | 9% | 3% |

These perturbations are **much more fragile** than the CLIP ones. JPEG 95 is visually lossless, yet it already removes a third of the untargeted and two thirds of the targeted successes. JPEG 50, crop and downscale bring the attack back to the random-noise level.

The early stop is part of the reason. A perturbation that wins by just 1 log-probability sits close to the decision boundary, and any change can push it back. The CLIP attack, by contrast, ran its full 100 steps and went deep past the boundary. A naive reading of this table would conclude that JPEG compression "protects" the VLM. The next experiment tests whether that holds against an attacker who plans for it.

## 6. Experiment 4 — Transform-aware (EOT) attack

**Method.** Expectation over Transformation (EOT) [5] optimises the expected loss over a distribution of transforms instead of the loss on the raw image. At every PGD step, K = 4 of the 8 transforms are sampled, the image is passed through each and then through SmolVLM, and the gradients of the 4 losses are averaged.

This needs every transform to be differentiable, so all eight were rebuilt in PyTorch:

- **Resizes, crop and blur** are written with `F.interpolate` (with antialiasing) and separable convolutions. They match the PIL versions to within 0.6/255.
- **JPEG** cannot be differentiated: quantisation has zero gradient almost everywhere. It uses BPDA [6]: the forward pass applies the *real* PIL JPEG, and the backward pass treats it as the identity (`x + (jpeg(x) − x).detach()`).

The attack runs up to 20 steps (ε = 8/255, step size 1/255, random start). Every 5 steps it checks whether the image wins by the margin under *all eight* transforms, and stops if so.

Each step costs 4 forward and backward passes, so the attack runs on a fixed subset: the first 4 clean-correct images of each class, 40 images in total. The final images are then evaluated exactly like Experiments 1–3, with the real PIL transforms and SmolVLM's real processor, not the differentiable copies.

**Result.** **The attack succeeds on 100% of the 40 images under every transform, in both modes.**

| Transform | Clean acc. (subset) | Untargeted | Targeted |
|---|---|---|---|
| None | 100% | 100% | 100% |
| JPEG 95 | 95% | 100% | 100% |
| JPEG 75 | 98% | 100% | 100% |
| JPEG 50 | 90% | 100% | 100% |
| Downscale 50% | 82% | 100% | 100% |
| Screenshot 125% | 95% | 100% | 100% |
| Crop 90% | 82% | 100% | 100% |
| Blur r=1 | 88% | 100% | 100% |

**Cost.** The attack needed a median of 5 steps untargeted and 10 steps targeted (20 gradient passes and 40 gradient passes, at 4 per step). The plain attack needed a median of 1 and 3 gradient passes, so EOT costs roughly 15–20× more. On a 2015 laptop CPU that is 2–7 minutes per image, well within reach of any attacker.

The perturbation is no larger: its mean absolute value is 4.1/255, against 3.9/255 for the fragile white-box attack. Figure 2 shows that it is still invisible at normal viewing.

During optimisation, 2 of the 80 runs (one per mode) had not passed the internal all-transforms check after 20 steps. Both still fool the real model under every transform.

![Attack survival across all four experiments](figures/survival.png)
*Figure 1. Attack success after each transform. Top left: CLIP attacked directly. Top right: CLIP attack transferred to SmolVLM. Bottom left: SmolVLM's own minimal white-box attack. Bottom right: the EOT attack (40-image subset).*

![EOT adversarial examples](figures/examples.png)
*Figure 2. Three EOT adversarial images. The adversarial copies (columns 2–3) are visually identical to the clean image; the perturbations (columns 4–5) are amplified 8× to be visible.*

## 7. Experiment 5 — Unseen transforms

**Method.** The EOT attack was optimised on the same eight transforms it was evaluated on, which shows only that *known* transforms are no defence. To test how far it generalises, both the plain white-box images (Experiment 3) and the EOT images (Experiment 4) are evaluated on the same 40-image subset under eight held-out transforms that the attack never saw:

- **Stronger versions of seen families:** JPEG at quality 30, and downscaling to 1/3.
- **A different codec:** WebP at quality 75.
- **New geometric change:** a 5° rotation, followed by an 85% centre crop to remove the empty corners.
- **New photometric changes:** 20% lower brightness, 30% higher saturation, and Gaussian sensor noise (σ = 4/255).
- **A realistic chain:** a "messenger" pipeline of a 90% crop, a shrink to a 160-pixel preview and JPEG 70.

**Result.**

| Unseen transform | Clean acc. | Plain attack (untargeted / targeted) | EOT attack (untargeted / targeted) |
|---|---|---|---|
| Brightness −20% | 90% | 100 / 92% | **100 / 97%** |
| Saturation +30% | 95% | 100 / 95% | **100 / 100%** |
| Sensor noise σ = 4/255 | 95% | 95 / 84% | **100 / 100%** |
| WebP 75 | 90% | 31 / 3% | **100 / 83%** |
| JPEG 30 | 90% | 14 / 0% | **78 / 22%** |
| Downscale 1/3 | 68% | 11 / 0% | **56 / 11%** |
| Rotate 5° | 75% | 17 / 0% | **53 / 13%** |
| Messenger chain | 72% | 0 / 0% | **38 / 3%** |

Three patterns stand out:

- **Colour and noise changes were never the problem.** Even the fragile plain attack survives brightness, saturation and sensor noise at 84–100%. These changes are smooth or small and leave the high-frequency pattern mostly intact.
- **The EOT attack generalises across codecs.** It was never optimised for WebP but keeps 100% untargeted and 83% targeted, against 31% and 3% for the plain attack. Robustness to JPEG carries over to a similar lossy codec.
- **Stronger or new geometric change is still a partial defence.** JPEG 30, a 1/3 downscale and a 5° rotation cut the EOT attack to 53–78% untargeted and 11–22% targeted. The realistic messenger chain, which combines three transforms, cuts it to 38% and 3%. EOT still does far better than the plain attack everywhere, but its protection does not extend much beyond the transform family and strength it was trained on.

![Unseen transforms](figures/heldout.png)
*Figure 3. Plain vs EOT attack under eight transforms that the EOT attack never saw (40 images).*

## 8. Experiment 6 — What does the model actually say?

**Method.** All previous experiments score the 10 class names by likelihood and take the top one. A real user sees the model's own answer instead. Here SmolVLM answers the same question by greedy decoding (up to 24 tokens) for the clean, untargeted-EOT and targeted-EOT versions of the 40 images. Four settings are used: no transform, JPEG 50, crop 90% and the unseen messenger chain.

Each answer is matched to a class with a short keyword list (e.g. "tench", "carp" or "fish" for *fish*; any brass instrument for *French horn*). Success is measured on the images whose clean free-text answer names the true class:

- **Untargeted success:** the adversarial answer no longer names the true class.
- **Targeted success:** the answer names the target class and not the true class.

All raw answers are saved in `results/step6_free_answers.csv`.

**Result.**

| Setting | Clean answer correct | Untargeted success | Targeted success |
|---|---|---|---|
| None | 60% (24) | 96% | 17% |
| JPEG 50 | 68% (27) | 85% | 11% |
| Crop 90% | 50% (20) | 90% | 10% |
| Messenger chain (unseen) | 52% (21) | 48% | 0% |

**The untargeted attack is real.** In free text it still removes the true answer on 85–96% of the images under the seen transforms. Typical examples are "Fish." becoming "Dog." and "Dog." becoming "Golf ball.". Under the unseen messenger chain the rate is 48%, close to the 38% measured by ranking.

**The targeted attack mostly is not.** Targeted images make SmolVLM name the attacker's chosen class in only 17% of cases with no transform, and 0–11% under transforms. They do break the true answer: only 3 of 24 targeted answers still name the true object. But the model says something else instead: "Parrot." instead of *dog*, "Guitar Case." instead of *cassette player*, "Wristwatch." instead of *parachute*.

The likely explanation is that the attack only had to make the target score highest *among 10 fixed names*. It does this mostly by pushing the true class down, while the model's free answer comes from a vocabulary of tens of thousands of tokens. The 100% targeted rate of Experiments 3–4 is therefore a property of the closed-set measurement, not of what the model says. A targeted attack on free text would have to maximise the likelihood of the target answer against all possible answers, for example with a cross-entropy loss on the generated sequence [11, 12].

**Caveat.** Keyword matching is strict: reasonable answers such as "clock tower" for a church or "musical instrument" for a French horn count as wrong. This is why only 50–68% of clean answers are counted correct, compared with 100% when ranking the 10 names on this subset. The free-text rates therefore rest on 20–27 images each and are coarse.

## 9. Discussion and limitations

**"The attack disappeared after JPEG" is not evidence of robustness.** Experiment 3 on its own would suggest that a VLM pipeline which compresses or resizes its inputs is largely protected. Experiment 4 shows that this protection disappears as soon as the attacker includes those transforms in the optimisation. The cost is small: about 15–20× more gradient passes, a few minutes per image on a laptop.

This is the VLM version of a known lesson for image classifiers [6, 9]. Input transforms that are fixed and known to the attacker give a false sense of security. A robustness claim has to rest on an adaptive attack.

**Untargeted vs targeted.** Targeted attacks were always more fragile under naive attacks: for example 36% vs 68% at JPEG 95 on SmolVLM, and 6% vs 38% under a crop on CLIP. EOT closes this gap when success is measured by ranking 10 class names, but Experiment 6 shows that the gap reopens in free text: the targeted EOT images make SmolVLM name the chosen class only 17% of the time. Under everyday handling the attacker can reliably make the VLM wrong, but not yet choose *what* it says.

**What survives, and why.**

| | CLIP attack on CLIP | Plain attack on SmolVLM | EOT attack on SmolVLM |
|---|---|---|---|
| Optimisation | Full 100 steps | Stops at margin 1 | Stops at margin 1 under all transforms |
| Median gradient passes | 100 | 1 (untargeted) / 3 (targeted) | 20 (untargeted) / 40 (targeted) |
| Survives screenshot | Yes | Yes | Yes |
| Survives JPEG 50 | Mostly (94/58%) | No (20/4%) | Yes (100/100%) |
| Survives crop / downscale | Partly | No | Yes |
| Transfers to the other model | No (= random noise) | Not tested | Not tested |

**Limitations.**

- **Unseen transforms were tested on one fixed set.** Experiment 5 uses eight held-out transforms at one strength each. A sweep over strengths (JPEG quality, rotation angle, scale) would show more precisely where the EOT attack breaks down. Adding rotation and stronger scaling to the EOT training distribution is the obvious way to close the gap.
- **One small VLM.** SmolVLM-256M is tiny compared with production VLMs. Larger models with different encoders and higher resolutions (e.g. Qwen2.5-VL-3B) may behave differently, especially in how they resize inputs.
- **Closed-set attack objective.** All attacks optimise a ranking among 10 class names. Experiment 6 shows that this overstates targeted success in free text. Its keyword matching is strict and covers only 20–27 clean-correct images per setting.
- **Sample sizes.** 100 images for Experiments 1–3 and 40 for EOT give coarse rates (1 or 2.5 points per image). There is one seed and one ε. The EOT subset only contains images SmolVLM got right when clean.
- **Minimal plain attack.** Stopping at a margin of 1 makes the plain SmolVLM attack weaker against transforms than a full-length attack would be. Its fragility is therefore an upper bound on what transforms can remove, not a typical value.
- **Simulated handling.** Transforms are applied in software with PIL. A real messenger or platform may chain several, with different encoders and settings, and a physical screen-and-camera capture was not tested.

## 10. Reproducibility

Every experiment uses seed 42 and fixed library versions:

- Python 3.12
- torch 2.15.0 (CPU), torchvision 0.29.2
- transformers 5.24.1, open_clip_torch 4.2.2
- pillow 13.0.0, numpy 2.5.4

The 100 test images and labels are saved to `results/test_set.npz`, and the target classes to `results/adv_images.npz`; every step reuses them. All runs were on a CPU-only Windows laptop (Intel i7-6700HQ, 16 GB RAM).

| Script (from `src/`) | Step | Output |
|---|---|---|
| `data.py` | Download Imagenette, fix the 100 test images | `results/test_set.npz` |
| `attack.py` | PGD on CLIP (Experiment 1) | `results/adv_images.npz`, `results/step1_attack.json` |
| `evaluate.py clip` / `vlm` | Survival on CLIP / transfer to SmolVLM (Experiments 1–2) | `results/step2_survival.json`, `results/step2_table.md` |
| `control_noise.py` | Random-noise control | `results/control_noise.json` |
| `attack_vlm.py` | White-box PGD on SmolVLM (Experiment 3) | `results/adv_vlm.npz`, `results/attack_vlm.log` |
| `evaluate.py vlm-whitebox` | Its survival | `results/step2_survival.json` |
| `attack_eot.py` | EOT attack (Experiment 4), resumable | `results/adv_eot.npz`, `results/attack_eot.log` |
| `evaluate.py vlm-eot` | Its survival | `results/step2_survival.json`, `results/eval_vlm_eot.log` |
| `plot.py`, `plot_examples.py` | Figures 1 and 2 | `figures/survival.png`, `figures/examples.png` |
| `evaluate.py heldout`, `plot_heldout.py` | Unseen transforms (Experiment 5), Figure 3 | `results/step5_heldout.json`, `results/step5_heldout_table.md`, `figures/heldout.png` |
| `free_answer.py` | Free-text answers (Experiment 6) | `results/step6_free_answer.json`, `results/step6_free_answers.csv` |

Shared settings (ε, step sizes, seeds, model IDs, classes) are in `src/config.py`. See `README.md` for setup and running times. Adversarial image files (`.npz`) are not committed because of their size; the scripts recreate them.

## 11. Conclusion

Everyday handling changes the outcome of an attack on a VLM a great deal, but in a way that is easy to misread.

- **A naive white-box attack is easily removed.** On SmolVLM-256M, near-lossless JPEG already removes a third of its untargeted successes, and JPEG 50, crop and downscale remove almost all of it.
- **Attacks on CLIP do not carry over.** They transfer to SmolVLM no better than random noise.
- **A transform-aware attacker loses nothing on the transforms it plans for.** Optimising through them with EOT and straight-through JPEG gradients gives images that fool SmolVLM on 100% of the tested images under every one, at the same perturbation size and minutes per image on a laptop CPU.
- **That robustness extends to similar changes, not to everything.** The EOT images survive an unseen codec and colour or noise changes, but only partly survive stronger compression, stronger resizing and rotation.
- **Breaking the answer is easy; choosing it is not.** In free text the attack removes the correct answer almost every time, but makes the model say the attacker's chosen class in only about one case in six.

Image transforms that happen to remove an attack should therefore not be counted as a defence. The next steps are a larger GPU-hosted VLM (Qwen2.5-VL-3B), EOT over a wider transform distribution (rotation, stronger scaling), and a targeted attack on the generated text itself rather than on a fixed list of answers.

## References

1. C. Szegedy et al. Intriguing properties of neural networks. ICLR 2014. [arXiv:1312.6199](https://arxiv.org/abs/1312.6199)
2. I. Goodfellow, J. Shlens, C. Szegedy. Explaining and harnessing adversarial examples. ICLR 2015. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
3. A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. Towards deep learning models resistant to adversarial attacks. ICLR 2018. [arXiv:1706.06083](https://arxiv.org/abs/1706.06083)
4. A. Kurakin, I. Goodfellow, S. Bengio. Adversarial examples in the physical world. ICLR Workshop 2017. [arXiv:1607.02533](https://arxiv.org/abs/1607.02533)
5. A. Athalye, L. Engstrom, A. Ilyas, K. Kwok. Synthesizing robust adversarial examples. ICML 2018. [arXiv:1707.07397](https://arxiv.org/abs/1707.07397)
6. A. Athalye, N. Carlini, D. Wagner. Obfuscated gradients give a false sense of security. ICML 2018. [arXiv:1802.00420](https://arxiv.org/abs/1802.00420)
7. G. K. Dziugaite, Z. Ghahramani, D. M. Roy. A study of the effect of JPG compression on adversarial images. 2016. [arXiv:1608.00853](https://arxiv.org/abs/1608.00853)
8. C. Guo, M. Rana, M. Cissé, L. van der Maaten. Countering adversarial images using input transformations. ICLR 2018. [arXiv:1711.00117](https://arxiv.org/abs/1711.00117)
9. N. Carlini et al. On evaluating adversarial robustness. 2019. [arXiv:1902.06705](https://arxiv.org/abs/1902.06705)
10. J. Howard. Imagenette: a smaller subset of 10 easily classified classes from ImageNet. 2019. [github.com/fastai/imagenette](https://github.com/fastai/imagenette)
11. Y. Zhao et al. On evaluating adversarial robustness of large vision-language models. NeurIPS 2023. [arXiv:2305.16934](https://arxiv.org/abs/2305.16934)
12. X. Qi et al. Visual adversarial examples jailbreak aligned large language models. AAAI 2024. [arXiv:2306.13213](https://arxiv.org/abs/2306.13213)
13. A. Radford et al. Learning transferable visual models from natural language supervision. ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
14. A. Marafioti et al. SmolVLM: redefining small and efficient multimodal models. 2025. [arXiv:2504.05299](https://arxiv.org/abs/2504.05299)
15. X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer. Sigmoid loss for language image pre-training. ICCV 2023. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
