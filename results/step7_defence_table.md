Randomized defence (resize 0.7-1.0 + random pad + JPEG q40-85, 5 draws averaged). 20 images; clean accuracy with defence 85% (17 images used below).

| Attack | Untargeted success | Targeted success |
|---|---|---|
| Plain white-box PGD | 0% | 0% |
| EOT (8 fixed transforms) | 18% | 0% |
| Adaptive EOT (defence's own randomness) | 76% | 59% |
