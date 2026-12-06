Randomized defence (resize 0.7-1.0 + random pad + JPEG q40-85, 5 draws averaged). 20 images; clean accuracy with defence 100% (20 images used below).

| Attack | Untargeted success | Targeted success |
|---|---|---|
| Plain white-box PGD | 0% | 0% |
| EOT (8 fixed transforms) | 15% | 0% |
| Adaptive EOT (defence's own randomness) | 60% | 5% |
