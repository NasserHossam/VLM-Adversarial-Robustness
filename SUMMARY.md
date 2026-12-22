# Do adversarial images survive everyday handling?

**Nasser Hossam** · two-page summary · [full report](REPORT.md) · [code](https://github.com/NasserHossam/VLM-Adversarial-Robustness)

## Question

An adversarial image carries a change too small to see that makes a model answer wrongly. In practice
images are compressed, resized, cropped and screenshotted before a model sees them. Does the attack
survive that, and can the handling be relied on as a defence?

## Method

- **Models:** CLIP ViT-B/32, SmolVLM-256M, Qwen2.5-VL-3B and -7B, and two adversarially fine-tuned CLIP
  encoders (FARE4, TeCoA4).
- **Data:** 100 Imagenette images, 10 classes. Smaller fixed subsets (20-40 images) for the costly attacks.
- **Attack:** projected gradient descent (PGD), no pixel changed by more than 8/255. *Untargeted* means any
  wrong answer; *targeted* means a chosen wrong answer.
- **Transform-aware attack (EOT):** each step averages the gradient over random transforms, so the change
  is optimised to survive them. JPEG has no gradient, so it is passed straight through.
- **Measure:** success on images the model gets right when clean, after the same transform.

## Finding 1: handling removes a naive attack, not a planned one

| SmolVLM, untargeted / targeted | No transform | JPEG 50 | Crop 90% | Downscale 50% |
|---|---|---|---|---|
| Minimal plain attack (81 of 100 images) | 100 / 100% | 20 / 4% | 17 / 1% | 9 / 3% |
| Transform-aware attack (40 images) | 100 / 100% | 100 / 100% | 100 / 100% | 100 / 100% |

![Attack survival across transforms](figures/survival.png)

## Finding 2: the protection ends where the attacker's preparation ends

The attack holds up to the strongest compression and downscaling it trained on, then falls over about one
more step (JPEG 30: 78 / 22%). Training on a wider random range moves that limit: targeted success under
rotation rises from 0-13% to 73-88% (20 images). Just outside the new range, about half or less survives.

## Finding 3: change the model, not the input

- A **randomized input defence** stops attacks that ignore it (0-18%) but an attack that averages over its
  randomness succeeds on 76% of images (59% targeted; 17 images).
- **Robust CLIP encoders** cut a full white-box attack from 100% to 14-21% at the budget they were trained
  for (4/255), with 96-100% clean accuracy. At 8/255 they still fail on 55-69% of images.
- **A larger model is not by itself a defence.** Qwen2.5-VL needs more attack steps than SmolVLM, and the
  3B and 7B models are about equally hard at the same budget.

## Also observed

- Attacks made on CLIP did not transfer to SmolVLM: 11% of answers flipped, random noise gives 12%.
- Ranking class names overstates control over a model. Images that "succeed" on 100% of targeted runs make
  SmolVLM *say* the target only 17% of the time, until the attack optimises the answer text itself.

## Limitations

- Small subsets: 40 of 40 successes has a 95% interval of 91-100%; 76% of 17 images, 52-90%.
  All intervals are in [results/confidence_intervals.md](results/confidence_intervals.md).
- One random seed, 10 easy classes, and simulated transforms rather than a real messenger or camera.
- The plain SmolVLM attack stops as soon as it wins, which makes it look more fragile than a full-length
  attack might. Treat the plain-versus-EOT gap as an upper bound until that comparison is run.
- Qwen ran in half precision under a step limit, so its success rates are lower bounds.
- Robust encoders were tested as CLIP classifiers, not inside a full vision-language model.
