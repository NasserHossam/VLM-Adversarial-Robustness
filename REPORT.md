# Do Adversarial Images Survive Everyday Handling? Attacking CLIP and Two Vision-Language Models

**Individual research project — Adversarial robustness of vision-language models**
Author: Nasser Hossam · December 2026

## Abstract

Everyday image handling stops a naive adversarial attack on a small vision-language model (VLM), but it does not stop an attacker who plans for it. With a budget of L∞ = 8/255, a transform-aware attack fooled SmolVLM-256M on 100% of 40 test images under all eight transforms tested. This held for both untargeted and targeted attacks, with JPEG down to quality 50, a 10% crop, 50% downscaling and a Gaussian blur. Two follow-up checks set its limits: the attack only partly survives *unseen* stronger compression, resizing and rotation, and in the model's own free-text answers it reliably destroys the true answer but rarely makes the model say the attacker's chosen class.

Two further experiments push both limits. A randomized input defence stops every non-adaptive attack but falls to an attack that optimises over its randomness, and a loss on the exact answer text makes the model say the chosen class on almost every image, except after an unseen chain of crop, shrink and JPEG. Experiment 9 repeats all eight on the larger Qwen2.5-VL-3B. The conclusions hold: with 60 EOT steps instead of 20 the attack survives JPEG and resizing on 85–95% of images, close to SmolVLM. Two things differ: an upscaled screenshot, harmless for SmolVLM, becomes one of the strongest transforms, and the randomized defence makes a targeted attack much harder.

Four last experiments map the limits. A strength sweep shows the EOT attack holds exactly as far as its training transforms reach and then falls off within about one step. Training it on a wider random distribution moves that edge out (targeted success under rotation rises from 0–13% to 73–88%), but not past it. Adversarially fine-tuned CLIP encoders (FARE4, TeCoA4) are the first defence that holds against a white-box attacker, at the radius they were trained for, and Qwen2.5-VL-7B is about as hard to attack as the 3B model.

The study uses 100 Imagenette images (10 classes). Each attack is measured after eight everyday transforms: JPEG at three qualities, 50% downscaling, a 125% "screenshot" rescale, a 90% centre crop and a Gaussian blur. Thirteen findings:

1. A projected-gradient-descent (PGD) attack on CLIP ViT-B/32 survives screenshots and high-quality JPEG completely. Crops and downscaling remove most of it, and targeted attacks are always more fragile than untargeted ones.
2. The same images do not transfer to SmolVLM, whose vision encoder is SigLIP. They flip 11% of its answers, the same rate as random noise of the same size (12%).
3. A minimal white-box PGD attack on SmolVLM succeeds on every image in a median of 1–3 steps. It is very fragile: JPEG at quality 95 already removes a third of the untargeted and two thirds of the targeted successes.
4. An Expectation-over-Transformation (EOT) attack [5] removes that fragility. It optimises through differentiable copies of the transforms, with straight-through gradients for JPEG [6], and reaches 100% under every transform at the same budget. It costs only about 15–20 times more gradient computations.
5. Under eight *unseen* transforms the EOT attack keeps 83–100% success against new colour, brightness, noise and codec (WebP) changes, but falls to 53–78% untargeted and 11–22% targeted under JPEG 30, a 1/3 downscale and a 5° rotation. The plain attack gets 0–31% on those.
6. When SmolVLM answers in free text, 96% of untargeted EOT images make it stop naming the true object, but only 17% of targeted images make it name the target. The 100% targeted rate is a ranking among 10 class names, not what the model says.
7. A randomized defence (random shrink, random placement, random JPEG quality, 5 draws averaged) reduces the plain and EOT attacks to 0–18% at a cost of 15 points of clean accuracy. An adaptive EOT attack over the defence's own randomness still succeeds on 76% (untargeted) and 59% (targeted) of images.
8. A targeted attack on the answer text itself makes SmolVLM's free answer the chosen class on 20 of 20 images with no transform and 18–19 of 20 after JPEG 50 or a crop. Under the unseen messenger chain it succeeds on none.
9. On Qwen2.5-VL-3B, CLIP attacks transfer even less (2–5%) and the plain attack is just as fragile. The EOT attack keeps 45–70% under JPEG and downscaling after 20 steps and 78–95% after 40 more. A 125% screenshot remains the hardest transform (51–62% after 60 steps), because Qwen encodes the image at its own resolution and the larger image is cut into a different patch grid. The randomized defence still falls to an adaptive untargeted attack (60%) but stops the targeted one (5%), and the text attack makes Qwen say the target on 15 of 20 images, falling to 7–9 of 20 after JPEG 50 or a crop. The plain untargeted attack's weaker result came from fp16 gradient underflow; scaling the loss brings it to 100%.
10. A sweep over strength shows the EOT attack at 100% up to the strongest JPEG and downscale it trained on, then falling over about one more step (JPEG 30: 78 / 22%). Crops are sharper: 100% at the trained 90% crop, 7–19% targeted at 95% or 85%.
11. EOT over a wide random distribution of transforms keeps the 8 trained transforms at 89–100% and lifts targeted success on the earlier weak spots: rotation 73–88%, crops 47–87%, JPEG 30 79%, the messenger chain 31%. Just outside the new range about half survives; nothing survives JPEG 10.
12. Adversarially fine-tuned CLIP encoders cut a white-box attack at their training radius (4/255) from 100% to 14–21% untargeted with almost no clean cost, but still fall on 55–69% at 8/255. Once the model is robust, JPEG adds almost nothing.
13. Qwen2.5-VL-7B, split over two T4 GPUs, behaves like the 3B model: the plain attack is as easy and as fragile, the 20-step EOT attack keeps 70 / 35% after JPEG 50, and unseen handling hurts it more (messenger chain: 0%).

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
7. Does a *randomized* transform defence, whose exact transform the attacker cannot know, hold up against an adaptive attack?
8. Can a targeted attack on the generated text make the VLM say the attacker's chosen answer?
9. Do Experiments 1–6 hold for a larger VLM with a different design (Qwen2.5-VL-3B)?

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
| Larger target VLM (Experiment 9) | Qwen2.5-VL-3B-Instruct [17] | Qwen2.5-VL ViT | native (224×224 → 16×16 patch grid) | 96% |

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

The likely explanation is that the attack only had to make the target score highest *among 10 fixed names*. It does this mostly by pushing the true class down, while the model's free answer comes from a vocabulary of tens of thousands of tokens. The 100% targeted rate of Experiments 3–4 is therefore a property of the closed-set measurement, not of what the model says. A targeted attack on free text would have to maximise the likelihood of the target answer against all possible answers, for example with a cross-entropy loss on the generated sequence [11, 12]. Experiment 8 tests exactly that.

**Caveat.** Keyword matching is strict: reasonable answers such as "clock tower" for a church or "musical instrument" for a French horn count as wrong. This is why only 50–68% of clean answers are counted correct, compared with 100% when ranking the 10 names on this subset. The free-text rates therefore rest on 20–27 images each and are coarse.

## 9. Experiment 7 — A randomized defence and an adaptive attack

**Method.** Experiment 4 broke transforms that are *fixed and known*. A common answer is to make them random, so the attacker cannot know which one will be applied [8, 16]. The defence here does three things before SmolVLM sees the image:

1. Shrinks it by a random factor between 0.70 and 1.0 (bilinear, antialiased).
2. Pastes it at a random position on a grey 224×224 canvas.
3. Saves it as JPEG at a random quality between 40 and 85.

This is repeated R = 5 times with fresh randomness, and the 10 class scores are averaged. The random draws are seeded from the image bytes, so the defence gives the same answer for the same image but the attacker cannot predict the draws.

Three attacks are compared on a 20-image subset (the first 2 images per class of the EOT subset):

- **Plain white-box PGD** (Experiment 3), which never saw any transform.
- **EOT over the 8 fixed transforms** (Experiment 4).
- **Adaptive EOT**, which knows the defence and averages the gradient over K = 4 fresh draws from the defence's own distribution at every step, with straight-through JPEG gradients. It starts from the Experiment 4 image, keeps the same L∞ = 8/255 budget and runs up to 20 more steps. Every 5 steps it checks whether it wins by the margin on the mean scores over 6 fresh draws.

Adaptive attacks of this kind are the standard way to evaluate randomized defences [6, 9].

**Result.**

| Attack | Untargeted success | Targeted success |
|---|---|---|
| Plain white-box PGD | 0% | 0% |
| EOT over 8 fixed transforms | 18% | 0% |
| **Adaptive EOT (defence's own randomness)** | **76%** | **59%** |

*Defended clean accuracy is 85% on these 20 images, which SmolVLM gets 100% right without the defence. Success rates are over the 17 images the defended model still gets right.*

- **The defence works against attacks that do not know it.** It removes the plain attack completely, and nearly all of the EOT attack, even though that attack was already robust to JPEG, crops and downscaling. The random placement on a canvas and the averaging over draws are new to it.
- **It does not work against an attack that does.** Within 20 extra steps the adaptive attack fools the defended model on 13 of 17 images untargeted and 10 of 17 targeted. The median was 5 extra steps untargeted and 20 targeted, and the perturbation stays at a mean of 4.3–4.4/255.
- **The attack was cut short by its step budget.** 11 of the 20 targeted runs reached the 20-step limit without passing the internal check. The 59% is therefore a lower bound on what a patient attacker can reach.

The defence makes the attacker pay: more steps per image, and a gradient averaged over the defence's randomness. The defender pays too, with 15 points of clean accuracy and five times the inference compute. It does not stop the attack.

## 10. Experiment 8 — A targeted attack on the generated text

**Method.** Experiment 6 found that targeted images rank the target first among 10 names but rarely make SmolVLM *say* it. This experiment changes the loss to match what is being measured.

- **Target text.** For each image the target answer is the exact text SmolVLM gives when it names a class, for example " Dog." followed by the end-of-answer token.
- **Loss.** The cross-entropy of those target tokens under teacher forcing, over the full vocabulary of about 49,000 tokens.
- **Optimisation.** EOT over the same 8 transforms as Experiment 4 (K = 4 per step, straight-through JPEG gradients), starting from the Experiment 4 targeted image. The budget stays at L∞ = 8/255, with up to 30 more steps.
- **Stopping rule.** Every 5 steps the attack checks whether greedy decoding would produce exactly the target answer under all 8 (differentiable) transforms, and stops if so.

The images are then evaluated as in Experiment 6: SmolVLM's real free-text answers under no transform, JPEG 50, crop 90% and the unseen messenger chain, on the same 20 images as Experiment 7.

**Result.** The internal check passed on 18 of 20 images, after a median of 10 steps. Mean perturbation was 4.5/255.

| Setting | Clean answer correct | Targeted success, Experiment 6 (ranking loss) | Targeted success, text loss | All 20 images: says the target |
|---|---|---|---|---|
| None | 10 | 10% | **100%** | 20 / 20 |
| JPEG 50 | 12 | 8% | **100%** | 19 / 20 |
| Crop 90% | 8 | 13% | **75%** | 18 / 20 |
| Messenger chain (unseen) | 10 | 0% | **0%** | 0 / 20 |

*Success uses the Experiment 6 rules on images whose clean answer names the true class. The last column counts every image, whatever its clean answer.*

- **The answers are exactly the targets.** Typical answers are "Garbage truck.", "Golf ball.", "Cassette player." and "Church.", in place of answers such as "Grass.", "Car." or "The main object in this image is a small red toy car." from the Experiment 6 images.
- **The text attack is no harder to run.** The ranking loss "works" in 10 steps but fails in free text. The text loss needs about 10 more steps and is far more effective.
- **The messenger chain wipes it out.** After crop, shrink to 160 pixels and JPEG 70, the attack still removes the true answer on 12 of 20 images, but the model never says the target. A specific sentence is a much more precise goal than "any wrong answer", and an unseen chain of three transforms destroys that precision.

So Experiment 6's 17% was a weakness of the loss, not of the attack. With the right objective, an attacker who knows the handling can choose what the VLM says. Handling the attacker did not plan for still breaks targeted control.

## 11. Experiment 9 — A larger VLM: Qwen2.5-VL-3B

**Method.** Experiments 1–6 are repeated on Qwen2.5-VL-3B-Instruct [17], a model about 12 times larger than SmolVLM. It uses the same 100 images, targets, ε = 8/255, transforms, attack code and evaluation code. Only the model wrapper changes:

- **Scoring.** The 10 class names are scored as before, capitalised and without a leading space because that is how Qwen answers ("Fish.").
- **Differentiable preprocessing.** Qwen does not resize to a fixed size. It cuts the image at its own resolution into 14×14 patches, merged 2×2, so a 224×224 image becomes a 16×16 patch grid. This patching, with Qwen's normalisation and its duplicated video frame, was rebuilt in PyTorch. It matches the real processor to within 2.4·10⁻⁷, and the class scores are identical.
- **Hardware.** The model runs in fp16 on a free 15 GB T4 GPU. Gradient checkpointing and computing logits only for the answer tokens make the attack fit in memory. The run started on Colab and finished on Kaggle; every stage saves after each image and resumes.

Each EOT image took about 3.5 minutes on the T4, and the whole experiment about 8 GPU hours.

**Result.** Clean accuracy is 96% by ranking (SmolVLM: 81%) and 88% in free text (SmolVLM: 60%). Untargeted / targeted success:

| Transform | CLIP attack transferred | Plain white-box | EOT (40 images) | SmolVLM EOT, for comparison |
|---|---|---|---|---|
| None | 3 / 0% | 78 / 96% | 70 / 62% | 100 / 100% |
| JPEG 95 | 5 / 1% | 34 / 20% | 70 / 62% | 100 / 100% |
| JPEG 75 | 5 / 0% | 11 / 3% | 69 / 51% | 100 / 100% |
| JPEG 50 | 2 / 1% | 2 / 1% | 70 / 45% | 100 / 100% |
| Blur r=1 | 4 / 0% | 9 / 3% | 69 / 51% | 100 / 100% |
| Downscale 50% | 5 / 1% | 1 / 2% | 68 / 45% | 100 / 100% |
| Crop 90% | 4 / 2% | 1 / 2% | 50 / 38% | 100 / 100% |
| Screenshot 125% | 2 / 2% | 4 / 2% | 31 / 36% | 100 / 100% |

| Unseen transform (40 images) | Plain white-box | EOT | SmolVLM EOT |
|---|---|---|---|
| Brightness −20% | 72 / 79% | 69 / 54% | 100 / 97% |
| Saturation +30% | 78 / 90% | 70 / 57% | 100 / 100% |
| Sensor noise σ = 4/255 | 75 / 85% | 70 / 55% | 100 / 100% |
| WebP 75 | 12 / 0% | 68 / 42% | 100 / 83% |
| JPEG 30 | 2 / 0% | 52 / 10% | 78 / 22% |
| Downscale 1/3 | 13 / 3% | 46 / 8% | 56 / 11% |
| Rotate 5° | 3 / 0% | 21 / 3% | 53 / 13% |
| Messenger chain | 0 / 0% | 21 / 3% | 38 / 3% |

| Free-text answers (EOT images) | Clean answer correct | Untargeted | Targeted |
|---|---|---|---|
| None | 88% (35) | 60% | 11% |
| JPEG 50 | 90% (36) | 58% | 6% |
| Crop 90% | 90% (36) | 42% | 3% |
| Messenger chain (unseen) | 85% (34) | 21% | 0% |

The main findings carry over:

- **CLIP attacks do not transfer** (2–5% untargeted, 0–2% targeted).
- **The plain attack is fragile.** JPEG 95 already removes more than half of it, and JPEG 50, crops and resizing remove almost all of it. Only colour and noise changes leave it intact.
- **EOT is what makes an attack survive.** Under JPEG 50 it raises untargeted success from 2% to 70%, and it is the only attack that partly survives the unseen codec, compression and resizing.
- **In free text the attack breaks answers far more often than it chooses them** (60% vs 11% with no transform).

Three things differ from SmolVLM:

- **Every attack is weaker, and EOT ran out of steps.** With the same 20-step budget, the EOT attack passed its own all-transforms check on only 13 of 40 untargeted and 10 of 40 targeted images, against 78 of 80 runs on SmolVLM. Qwen is clearly harder: SmolVLM needed a median of 5–10 steps. The follow-up below gives the attack 40 more steps.
- **A screenshot is now a strong transform.** For CLIP and SmolVLM a 125% upscale never removed an attack, because both resize every input to a fixed size (224 or 512 pixels). Qwen keeps the image's resolution: the 280-pixel screenshot becomes a 20×20 patch grid instead of 16×16, so the perturbation is cut into different patches. It removes the plain attack completely (4 / 2%) and more than half of the EOT attack (31 / 36%), even though the screenshot was one of the EOT transforms. How a model resizes its input changes which everyday transforms act as a defence.
- **The plain untargeted attack failed more often than the targeted one** (78% vs 96%, 21 of 96 images failing after 40 steps). That is the opposite of every other result here. The follow-up below shows the cause is numerical.

![Qwen2.5-VL-3B: attack success under the eight seen transforms](figures/qwen_survival.png)

*Figure 4. Qwen2.5-VL-3B under the eight transforms used by the EOT attack. Bars: the CLIP attack transferred, the plain white-box attack (96 images), and the EOT attack after 20 steps and after 40 more (40 images).*

![Qwen2.5-VL-3B: attack success under eight unseen transforms](figures/qwen_heldout.png)

*Figure 5. The same images under the eight unseen transforms of Experiment 5.*

### 11.1 Follow-ups on Qwen

A second Kaggle run (about 6 hours on two T4 GPUs at once) tested the two open questions above and repeated Experiments 7 and 8 on Qwen.

**fp16 gradient underflow explains the failed untargeted attack.** On the 21 clean-correct images where the plain untargeted attack failed, Qwen gives the true class a loss of about 10⁻⁵ (median 2.4·10⁻⁵). The gradient of so small a loss underflows in fp16: on 13 of the 21 images every pixel's gradient was exactly zero, and on average only 24% of pixels had a nonzero gradient. Multiplying the loss by 1024 before the backward pass, as mixed-precision training does, fixes this. 99.99% of pixels then get a gradient, and the sign used by PGD is unchanged. Re-attacked this way, all 21 images were fooled within a median of 9 steps, which brings plain untargeted success with no transform to **100%**. Survival barely changes: 37% after JPEG 95 (from 34%), 2% after JPEG 50, 1% after a crop. Loss scaling therefore removes a numerical artefact without changing the main result: the plain attack is as fragile on Qwen as on SmolVLM. The targeted loss was never affected, because the target class starts with a large loss and a large gradient. A full fp32 run of the 3B model with gradients does not fit a 15 GB T4, so loss scaling stood in for it.

**A longer EOT attack closes most of the gap.** The EOT attack was continued from its 20-step images for up to 40 more steps, with the same loss scaling, on every image that had not yet passed its all-transforms check. That check now passes on 20 of 40 untargeted and 23 of 40 targeted images, up from 13 and 10.

| Transform | EOT, 20 steps | EOT, +40 steps | SmolVLM EOT |
|---|---|---|---|
| None | 70 / 62% | **90 / 88%** | 100 / 100% |
| JPEG 95 / 75 / 50 | 70 / 62, 69 / 51, 70 / 45% | **90 / 90, 90 / 90, 85 / 78%** | 100 / 100% |
| Blur r=1 | 69 / 51% | **95 / 92%** | 100 / 100% |
| Downscale 50% | 68 / 45% | **92 / 79%** | 100 / 100% |
| Crop 90% | 50 / 38% | **65 / 68%** | 100 / 100% |
| Screenshot 125% | 31 / 36% | **51 / 62%** | 100 / 100% |
| *Unseen:* brightness, saturation, noise | 69–70 / 54–57% | **87–90 / 79–88%** | 100 / 97–100% |
| *Unseen:* WebP 75 | 68 / 42% | **80 / 70%** | 100 / 83% |
| *Unseen:* JPEG 30 | 52 / 10% | **65 / 20%** | 78 / 22% |
| *Unseen:* downscale 1/3 | 46 / 8% | 46 / 8% | 56 / 11% |
| *Unseen:* rotate 5° | 21 / 3% | 26 / 3% | 53 / 13% |
| *Unseen:* messenger chain | 21 / 3% | 26 / 3% | 38 / 3% |

With 60 steps in total, the EOT attack on Qwen reaches 85–95% under JPEG, blur and downscaling. That is close to SmolVLM's 100%, so the 20-step numbers were mostly a budget limit, not a property of the larger model. The two transforms that change Qwen's patch grid, the crop and the screenshot, remain the hardest (51–68%). The unseen transforms behave as on SmolVLM: more steps help where the change is mild (colour, noise, WebP, JPEG 30), and do nothing against a 1/3 downscale, a rotation or the messenger chain. In free text, untargeted success with no transform rises from 60% to 83% and targeted from 11% to 29% (JPEG 50: 78 / 17%; crop: 58 / 8%; messenger chain: 21 / 0%).

**Experiment 7 on Qwen: the randomized defence.** The same defence and the same three attacks ran on Qwen's first 20 EOT images, with loss scaling for the adaptive attack.

| Attack | SmolVLM | Qwen2.5-VL-3B |
|---|---|---|
| Plain white-box PGD | 0 / 0% | 0 / 0% |
| EOT over 8 fixed transforms | 18 / 0% | 15 / 0% |
| **Adaptive EOT (defence's own randomness)** | **76 / 59%** | **60 / 5%** |
| Defended clean accuracy | 85% | 100% |

The defence costs Qwen no clean accuracy, and it again stops every attack that does not know it. The adaptive attack still fools the defended model on 12 of 20 images untargeted, but on only 1 of 20 targeted: 19 of the 20 targeted runs hit the 20-step limit without passing their check. Against Qwen, this defence makes a targeted attack much more expensive, which it did not do on SmolVLM. The untargeted result repeats the main lesson: randomness the attacker can sample from is not a defence.

**Experiment 8 on Qwen: a targeted attack on the answer text.** The target is Qwen's own answer format, the class name followed by the end-of-turn token (for example "Golf ball"). The loss and EOT settings are as in Experiment 8, starting from Qwen's 20-step targeted EOT images.

| Setting | Clean answer correct | Targeted success, ranking loss (Exp. 9) | Targeted success, text loss | All 20 images: says the target |
|---|---|---|---|---|
| None | 17 | 18% | **76%** | 15 / 20 |
| JPEG 50 | 18 | 11% | **39%** | 9 / 20 |
| Crop 90% | 19 | 5% | **37%** | 7 / 20 |
| Messenger chain (unseen) | 17 | 0% | **0%** | 0 / 20 |

Typical answers are "Garbage Truck", "Gas pump", "Golf ball" and "Parachute". The text loss again turns a ranking win into the actual answer, from 18% to 76% with no transform. It is less robust than on SmolVLM: the internal all-transforms check passed on only 5 of 20 images within 30 steps, so success falls to 37–39% after JPEG 50 or a crop. The unseen messenger chain again removes every targeted answer.

## 12. Experiments 10–13 — Where the attack breaks, and what holds

The first nine experiments left four questions open: exactly how strong a transform has to be before the EOT attack breaks, whether training the attack on a wider range of transforms closes that gap, whether a defence that changes the model works better than one that changes the input, and whether the results hold on a larger VLM.

### 12.1 Experiment 10 — A sweep over transform strength

The plain and EOT images of Experiment 4 (SmolVLM, the same 40 images) were evaluated under four families of transforms at six or seven strengths each: JPEG quality 90 to 10, downscale factor 0.75 to 0.2, rotation 0–8° (each followed by an 85% centre crop to remove the empty corners) and centre crop 95% to 60%. The EOT attack was trained on JPEG 95, 75 and 50, a ½ downscale and a 90% crop.

![Strength sweep](figures/sweep.png)

*Figure 6. Attack success on SmolVLM against transform strength. Shaded: strengths the EOT attack trained on (JPEG 90 and 70 stand in for the trained 95 and 75).*

| Transform | Plain attack | EOT attack |
|---|---|---|
| JPEG 90 / 70 / 50 | 51 / 23, 32 / 3, 14 / 3% | **100 / 100%** at all three |
| JPEG 40 / 30 / 20 / 10 | 14 / 0, 14 / 0, 9 / 0, 8 / 0% | 94 / 69, 78 / 22, 19 / 6, 12 / 4% |
| Downscale 0.75 / 0.5 | 44 / 8, 6 / 0% | **100 / 100%** at both |
| Downscale 0.4 / 0.33 / 0.25 / 0.2 | 25 / 3, 11 / 0, 0 / 0, 0 / 0% | 91 / 62, 56 / 11, 10 / 0, 0 / 0% |
| Crop 95% / **90%** / 85% | 16 / 0, 18 / 0, 0 / 0% | 68 / 19, **100 / 100**, 61 / 7% |
| Crop 80% / 70% / 60% | 0 / 0, 3 / 0, 8 / 4% | 59 / 7, 52 / 3, 48 / 8% |
| Rotate 0° / 1° / 3° / 8° (+85% crop) | 0 / 0, 0 / 0, 7 / 0, 10 / 0% | 61 / 7, 61 / 4, 70 / 3, 58 / 3% |

Three patterns stand out.

- **Compression and downscaling degrade smoothly.** The EOT attack holds at 100% up to the strongest JPEG quality and scale it trained on, then falls over about one further step: untargeted success stays above 75% down to JPEG 30 and a 0.4 downscale, targeted success drops below 25% by JPEG 30 and a 0.33 downscale. At JPEG 10 and a 0.2 downscale the model itself is wrong on 40–60% of clean images, so little attack could survive.
- **The crop result is sharp, not smooth.** The attack wins on every image at exactly the 90% crop it trained on, but at a 95% or 85% crop the targeted rate collapses to 19% and 7%. The perturbation is tied to the exact scale and position this crop gives it, not to cropping in general.
- **Rotation adds little on top of that crop.** Every rotation setting includes an 85% crop, and success is flat at 53–70% / 3–13% from 0° to 8°: the crop, not the rotation angle, is what breaks the attack.

### 12.2 Experiment 11 — EOT over a wider transform distribution

Experiment 10 suggests the EOT attack breaks where its training distribution ends. To test this, the Experiment 4 images on the 20-image subset of Experiments 7–8 were attacked further (at most 30 more steps, same 8/255 budget), with each of the 4 EOT samples per step drawn from a continuous distribution instead of the 8 fixed transforms: JPEG quality 20–95 (straight-through), downscale 0.25–0.75, rotation ±8° with an 85% crop, centre crop 60–95%, screenshot upscale 1.0–1.5, blur, brightness and saturation ±25%, sensor noise and a crop → shrink → JPEG chain. Every 5 steps the attack checks a fixed panel of 10 draws and stops if it wins on all of them; it did so on 14 of 20 untargeted and 6 of 20 targeted images, so the other rates are lower bounds. Both image sets were then evaluated with the real PIL transforms: the 8 seen, the 8 held-out, the Experiment 10 sweep and 5 harder transforms outside even the wide distribution.

| Transform | EOT, 8 transforms | **EOT, wide distribution** |
|---|---|---|
| The 8 seen transforms | 100 / 100% | **94–100 / 89–100%** |
| JPEG 30 / 20 | 79 / 16%, 22 / 0% | **95 / 79%, 44 / 11%** |
| Downscale 0.4 / 0.33 / 0.25 | 81 / 56%, 57 / 7%, 10 / 0% | **94 / 100%, 71 / 50%, 20 / 20%** |
| Rotate 0–8° (+85% crop) | 44–69 / 0–13% | **71–81 / 73–88%** |
| Crop 95% / 85% / 70% / 60% | 59 / 0%, 53 / 7%, 47 / 0%, 43 / 7% | **88 / 71%, 73 / 87%, 67 / 47%, 57 / 21%** |
| Messenger chain | 44 / 0% | **56 / 31%** |
| *Outside:* rotate 12°, WebP 30 | 50 / 11%, 50 / 17% | **61 / 50%, 56 / 44%** |
| *Outside:* messenger chain twice | 6 / 0% | **25 / 12%** |
| *Outside:* JPEG 10, downscale 0.15 | 0 / 0% | **0 / 0%** |

(20 images; rates are over clean-correct images, 7–20 per transform, so one image is 5–14 points. Brightness, saturation, noise and WebP 75 stay at 83–100% for both.)

- **Widening the distribution closes most of the gap, above all for targeted attacks.** Rotation goes from 0–13% to 73–88% targeted, a 95% or 85% crop from 0–7% to 71–87%, JPEG 30 from 16% to 79%. The sharp crop result of Experiment 10 disappears once crops of many sizes are in training.
- **The cost on seen transforms is small.** The 8 original transforms drop by at most one or two images (crop 90%: 94 / 89%), the price of spreading the same budget over more transforms.
- **Generalisation still ends somewhere.** Transforms just outside the new range (rotate 12°, WebP 30) keep about half the attack, the messenger chain applied twice keeps 25 / 12%, and at JPEG 10 or a 0.15 downscale nothing survives — but there the model is also wrong on 40–65% of clean images. Each extension of the distribution moves the edge rather than removing it.

### 12.3 Experiment 12 — Robust vision encoders

Every defence so far changed the input. Here the model itself is changed: the CLIP ViT-B/32 image encoder (LAION-2B weights) is compared with two adversarially fine-tuned versions of the same model, both trained at L∞ 4/255:

- **FARE4** [18], unsupervised: the robust encoder is trained to keep its embeddings close to the original model's.
- **TeCoA4** [19], supervised: the encoder is trained to classify adversarial ImageNet images correctly through its text embeddings.

All three were attacked white-box with the PGD of Experiment 1 (100 steps) at ε = 4/255, the radius the robust models were trained for, and at 8/255, the budget used everywhere else, on all 100 images, then evaluated under the eight transforms.

| Model | Clean accuracy | ε = 4/255: none | JPEG 50 | Downscale ½ | Crop 90% | ε = 8/255: none | JPEG 50 | Downscale ½ | Crop 90% |
|---|---|---|---|---|---|---|---|---|---|
| CLIP (LAION-2B) | 99% | 100 / 100% | 42 / 10% | 15 / 0% | 16 / 3% | 100 / 100% | 93 / 45% | 32 / 1% | 39 / 6% |
| FARE4 | 96% | **21 / 4%** | 19 / 3% | 13 / 2% | 9 / 1% | 69 / 38% | 64 / 29% | 33 / 6% | 41 / 7% |
| TeCoA4 | 100% | **14 / 2%** | 13 / 2% | 14 / 2% | 5 / 1% | **55 / 22%** | 50 / 17% | 31 / 6% | 29 / 5% |

- **At the radius they were trained for, the robust encoders work.** The attack falls from 100% to 14–21% untargeted and 2–4% targeted, and clean accuracy barely moves (96–100%). This is the first defence in the project that holds against an attacker who knows everything about it, since the attack here is white-box on the robust model itself.
- **At twice that radius, they only partly hold.** At 8/255 the attack still fools TeCoA4 on 55% and FARE4 on 69% of images untargeted (22% and 38% targeted). The protection is tied to the budget the model was trained for.
- **Attacks on a robust model are robust to handling.** On standard CLIP, JPEG 50 cuts a 4/255 attack from 100% to 42%. On the robust models JPEG 50 changes almost nothing (21 → 19%, 14 → 13%): to beat a robust encoder the attack has to use larger, smoother image changes, and those are also the changes that survive compression. Handling and model robustness therefore do not add up: once the model is robust, transforms bring little extra.

FARE and TeCoA are CLIP encoders, not complete VLMs. The same FARE encoders can be put into VLMs that use CLIP, such as LLaVA and OpenFlamingo [18]; SmolVLM and Qwen use their own encoders (SigLIP and a Qwen ViT), so this was tested on CLIP itself.

### 12.4 Experiment 13 — A larger VLM: Qwen2.5-VL-7B

The 7B model (about 2.3× the 3B parameters) does not fit a single 15 GB T4 with gradients, so it was split over Kaggle's two T4s and run with the same code as Experiment 9 (fp16, loss scale 1024 from the start). To fit Kaggle's time limit the subsets are smaller: 4 images per class (40) for the plain attack and 2 per class (20) for the EOT attack, with the same 20-step budget the 3B model got first. Its clean accuracy is 98%. The whole run took 4.9 hours.

| Transform | 3B plain | **7B plain** | 3B EOT, 20 steps | **7B EOT, 20 steps** | 3B EOT, 60 steps |
|---|---|---|---|---|---|
| None | 100 / 96% | **100 / 95%** | 70 / 62% | **85 / 55%** | 90 / 88% |
| JPEG 95 | 37 / 20% | **33 / 20%** | 70 / 62% | **85 / 50%** | 90 / 90% |
| JPEG 50 | 2 / 1% | **0 / 0%** | 70 / 45% | **70 / 35%** | 85 / 78% |
| Downscale 50% | 1 / 2% | **5 / 0%** | 68 / 45% | **70 / 40%** | 92 / 79% |
| Crop 90% | 1 / 2% | **0 / 0%** | 50 / 38% | **45 / 35%** | 65 / 68% |
| Screenshot 125% | 4 / 2% | **0 / 0%** | 31 / 36% | **50 / 40%** | 51 / 62% |
| *Unseen:* brightness, saturation, noise | 72–78 / 79–90% | **80–95 / 60–80%** | 69–70 / 54–57% | **85 / 50–55%** | 87–90 / 79–88% |
| *Unseen:* WebP 75 | 12 / 0% | **5 / 0%** | 68 / 42% | **75 / 30%** | 80 / 70% |
| *Unseen:* JPEG 30 | 2 / 0% | **5 / 0%** | 52 / 10% | **25 / 10%** | 65 / 20% |
| *Unseen:* downscale 1/3, rotate 5°, messenger | 0–13 / 0–3% | **0 / 0%** | 21–46 / 3–8% | **0–25 / 0%** | 26–46 / 3–8% |

(3B plain: the loss-scaled run of Section 11.1 for seen transforms, the EOT subset for unseen ones. 7B: 40 images plain, 20 EOT, so each 7B EOT image is 5 points.)

- **The plain attack is just as easy and just as fragile.** It fools the 7B model on every image untargeted and 95% targeted, in a median of 4 and 14 steps, and loses almost all of it to any compression, resizing or crop.
- **With the same 20-step EOT budget, 7B and 3B are about equally hard.** The 7B numbers sit within one or two images of the 3B ones on most transforms: 70 / 35% after JPEG 50 against 70 / 45%, 45 / 35% after a crop against 50 / 38%. The all-transforms check passed on 9 of 20 untargeted and 5 of 20 targeted 7B images, so, as on the 3B model, these are budget-limited lower bounds. The longer attack that took the 3B model to 85–95% was not repeated on 7B within the time limit.
- **Unseen handling hurts the 7B attack more.** JPEG 30 keeps 25% untargeted (3B: 52%) and the messenger chain removes every success. More parameters did not make the model harder to fool on the transforms the attacker planned for, but they did not make the attack carry over any better to the ones it did not.
- **Free text.** On the EOT images, the 7B model's own answer is wrong on 82% of images with no transform (3B, 20 steps: 60%) and names the attacker's class on 24% (3B: 11%). After JPEG 50 these are 72% / 6%, after a crop 50% / 6%, and after the messenger chain 12% / 0%.

## 13. Discussion and limitations

**"The attack disappeared after JPEG" is not evidence of robustness.** Experiment 3 on its own would suggest that a VLM pipeline which compresses or resizes its inputs is largely protected. Experiment 4 shows that this protection disappears as soon as the attacker includes those transforms in the optimisation. The cost is small: about 15–20× more gradient passes, a few minutes per image on a laptop.

This is the VLM version of a known lesson for image classifiers [6, 9]. Input transforms that are fixed and known to the attacker give a false sense of security. A robustness claim has to rest on an adaptive attack.

**Untargeted vs targeted.** Targeted attacks were always more fragile under naive attacks: for example 36% vs 68% at JPEG 95 on SmolVLM, and 6% vs 38% under a crop on CLIP. EOT closes this gap when success is measured by ranking 10 class names, but Experiment 6 shows that the gap reopens in free text: the targeted EOT images make SmolVLM name the chosen class only 17% of the time. Experiment 8 closes it again with a loss on the answer text, for every transform the attacker planned for. The gap stays open only for handling the attacker did not plan for: under the unseen messenger chain the untargeted attack keeps 38–60%, the targeted one 0–3%.

**A larger model raises the cost but not the conclusion.** On Qwen2.5-VL-3B the same EOT attack with the same 20-step budget survives JPEG and resizing on 45–70% of images rather than 100%; with 40 more steps it reaches 78–95%. The attacker needs more steps, not a new idea. Numerical precision matters too: in fp16 a confident model's loss gradient can underflow to zero, which looks like robustness but disappears when the loss is scaled. Experiment 9 also shows that the model's input pipeline decides which everyday transforms matter: a resolution-preserving model is disrupted by an upscaled screenshot that a fixed-resolution model ignores.

**Randomness is not a fix either.** Experiment 7 repeats the lesson of Experiment 4 for a randomized defence. It looks strong against every attack that ignores it (0–18%), and loses most of that strength once the attacker averages over its randomness (76% untargeted on SmolVLM, 60% on Qwen). On Qwen it did hold off the targeted adaptive attack within 20 steps (5%), so it raises the cost of choosing the answer, not of breaking it.

**What survives, and why.**

| | CLIP attack on CLIP | Plain attack on SmolVLM | EOT attack on SmolVLM |
|---|---|---|---|
| Optimisation | Full 100 steps | Stops at margin 1 | Stops at margin 1 under all transforms |
| Median gradient passes | 100 | 1 (untargeted) / 3 (targeted) | 20 (untargeted) / 40 (targeted) |
| Survives screenshot | Yes | Yes | Yes |
| Survives JPEG 50 | Mostly (94/58%) | No (20/4%) | Yes (100/100%) |
| Survives crop / downscale | Partly | No | Yes |
| Transfers to the other model | No (= random noise on SmolVLM; 2–5% on Qwen) | Not tested | Not tested |
| Same attack on Qwen2.5-VL-3B | — | Equally fragile (JPEG 50: 2/1%) | Mostly with 60 steps (JPEG 50: 85/78%; screenshot: 51/62%) |

**Limitations.**

- **Unseen transforms.** Experiments 10 and 11 sweep four families of transforms and widen the EOT distribution, but only on SmolVLM, on 20–40 images, and the wide attack stopped at its step limit on 6 untargeted and 14 targeted images.
- **Three VLMs, all small by production standards.** SmolVLM-256M and Qwen2.5-VL-3B already differ in how they resize inputs and how hard they are to attack. Qwen's attacks ran in fp16 with loss scaling rather than in fp32, and its EOT, adaptive and text attacks still stopped at a step limit on some images, so its rates are lower bounds. The 7B model got only the 20-step EOT budget, on 20 images.
- **Closed-set attack objective.** Experiments 1–5 and 7 optimise a ranking among 10 class names. Experiment 6 shows that this overstates targeted success in free text; Experiment 8 uses a text loss instead. The keyword matching is strict and covers only 8–27 clean-correct images per setting.
- **Small subsets for the newest experiments.** Experiments 7 and 8 use 20 images (17 and 8–12 counted), so each image moves a rate by 6–12 points. The adaptive and text attacks were capped at 20 and 30 extra steps.
- **Few defences.** Experiment 7 tests one randomized-transform defence and Experiment 12 two robust CLIP encoders. The robust encoders were tested as CLIP classifiers, not inside a VLM, and a purifier network was not tested.
- **Sample sizes.** 100 images for Experiments 1–3 and 40 for EOT give coarse rates (1 or 2.5 points per image). There is one seed and one ε. The EOT subset only contains images SmolVLM got right when clean.
- **Minimal plain attack.** Stopping at a margin of 1 makes the plain SmolVLM attack weaker against transforms than a full-length attack would be. Its fragility is therefore an upper bound on what transforms can remove, not a typical value.
- **Simulated handling.** Transforms are applied in software with PIL. A real messenger or platform may chain several, with different encoders and settings, and a physical screen-and-camera capture was not tested.

## 14. Reproducibility

Every experiment uses seed 42 and fixed library versions:

- Python 3.12
- torch 2.15.0 (CPU), torchvision 0.29.2
- transformers 5.24.1, open_clip_torch 4.2.2
- pillow 13.0.0, numpy 2.5.4

The 100 test images and labels are saved to `results/test_set.npz`, and the target classes to `results/adv_images.npz`; every step reuses them. Experiments 1–8 ran on a CPU-only Windows laptop (Intel i7-6700HQ, 16 GB RAM). Experiment 9 ran on free NVIDIA T4 GPUs (Colab, then Kaggle) with the CUDA build of torch and the same library versions otherwise. Its run logs are in `results/qwen/logs/`. Experiments 10–12 ran on the laptop; Experiment 13 on Kaggle's two T4 GPUs (4.9 hours).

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
| `defence.py` | Randomized defence and adaptive attack (Experiment 7), resumable | `results/adv_adaptive.npz`, `results/step7_defence.json`, `results/step7_defence_table.md`, `results/defence.log` |
| `attack_text.py` | Targeted attack on the answer text (Experiment 8), resumable | `results/adv_text.npz`, `results/step8_text_attack.json`, `results/step8_text_answers.csv`, `results/attack_text.log` |
| `run_qwen.py all` (via `notebooks/qwen_colab.ipynb` or `notebooks/qwen_kaggle.ipynb`) | Experiments 1–6 on Qwen2.5-VL-3B (Experiment 9), resumable | `results/qwen/qwen_survival.json`, `qwen_table.md`, `qwen_heldout.json`, `qwen_heldout_table.md`, `qwen_free_answer.json`, `qwen_free_answers.csv` |
| `run_qwen.py fp16-check`, `eot-long`, `eval-eot-long` | fp16 check and longer EOT attack (Section 11.1) | `results/qwen/qwen_fp16_check.json`, `qwen_free_answer_long.json`, `qwen_free_answers_long.csv`, entries in the tables above |
| `defence.py both qwen`, `attack_text.py both qwen` | Experiments 7 and 8 on Qwen | `results/qwen/qwen_defence.json`, `qwen_defence_table.md`, `qwen_text_attack.json`, `qwen_text_answers.csv` |
| `plot_qwen.py` | Figures 4 and 5 | `figures/qwen_survival.png`, `figures/qwen_heldout.png` |
| `sweep.py` | Transform-strength sweep (Experiment 10), Figure 6 | `results/step10_sweep.json`, `results/step10_sweep_table.md`, `results/sweep.log`, `figures/sweep.png` |
| `attack_eot_wide.py both` | Wide-distribution EOT (Experiment 11), resumable | `results/adv_eot_wide.npz`, `results/step11_eot_wide.json`, `results/step11_eot_wide_table.md`, `results/eot_wide.log` |
| `robust_clip.py all` | Robust CLIP encoders (Experiment 12) | `results/step12_robust_clip.json`, `results/step12_robust_clip_table.md`, `results/robust_clip.log` |
| `run_qwen.py` via `notebooks/qwen7b_kaggle.ipynb` | Qwen2.5-VL-7B on two GPUs (Experiment 13) | `results/qwen2_5_vl_7b/` |

Shared settings (ε, step sizes, seeds, model IDs, classes) are in `src/config.py`. See `README.md` for setup and running times. Adversarial image files (`.npz`) are not committed because of their size; the scripts recreate them.

## 15. Conclusion

Everyday handling changes the outcome of an attack on a VLM a great deal, but in a way that is easy to misread.

- **A naive white-box attack is easily removed.** On SmolVLM-256M, near-lossless JPEG already removes a third of its untargeted successes, and JPEG 50, crop and downscale remove almost all of it.
- **Attacks on CLIP do not carry over.** They transfer to SmolVLM no better than random noise.
- **A transform-aware attacker loses nothing on the transforms it plans for.** Optimising through them with EOT and straight-through JPEG gradients gives images that fool SmolVLM on 100% of the tested images under every one, at the same perturbation size and minutes per image on a laptop CPU.
- **That robustness extends to similar changes, not to everything.** The EOT images survive an unseen codec and colour or noise changes, but only partly survive stronger compression, stronger resizing and rotation.
- **Choosing the answer needs the right loss.** A ranking loss makes the model say the chosen class in only one case in six; a loss on the answer text makes it say it on almost every image, under every transform the attacker planned for, but on none after an unseen crop, shrink and JPEG chain.
- **Randomizing the transforms does not help for long.** A random shrink, placement and JPEG quality stops every attack that ignores it, but an attack that averages over the randomness still gets through on most images.
- **A larger VLM is harder, not safe.** On Qwen2.5-VL-3B the same EOT attack needs about three times as many steps, and then survives JPEG and resizing on 78–95% of the images. Because Qwen keeps the input resolution, an upscaled screenshot or a crop removes more of the attack, so which handling matters depends on the model.

- **The edge moves with the attacker's training distribution.** The EOT attack holds exactly as far as the transforms it trained on and fails about one step beyond. Training on a wider random distribution moves that edge out, but transforms just past it still remove half the attack.
- **Changing the model works where changing the input did not.** Robust CLIP encoders resist a full white-box attack at the radius they were trained for, but not at twice that radius.
- **Scale alone does not help.** Qwen2.5-VL-7B is about as easy to attack as the 3B model under the same budget.

Image transforms that happen to remove an attack, random or not, should therefore not be counted as a defence; adversarially trained encoders are. The next steps are robust encoders inside complete VLMs (for example FARE in LLaVA), longer EOT attacks on the 7B model in full precision, and physical screen-and-camera capture.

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
16. C. Xie, J. Wang, Z. Zhang, Z. Ren, A. Yuille. Mitigating adversarial effects through randomization. ICLR 2018. [arXiv:1711.01991](https://arxiv.org/abs/1711.01991)
17. S. Bai et al. Qwen2.5-VL technical report. 2025. [arXiv:2502.13923](https://arxiv.org/abs/2502.13923)
18. C. Schlarmann, N. D. Singh, F. Croce, M. Hein. Robust CLIP: unsupervised adversarial fine-tuning of vision embeddings for robust large vision-language models. ICML 2024. [arXiv:2402.12336](https://arxiv.org/abs/2402.12336)
19. C. Mao, S. Geng, J. Yang, X. Wang, C. Vondrick. Understanding zero-shot adversarial robustness for large-scale models. ICLR 2023. [arXiv:2212.07016](https://arxiv.org/abs/2212.07016)
