### Qwen2.5-VL-3B (CLIP attack transferred)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 96% | 3% | 0% |
| jpeg_q95 | 97% | 5% | 1% |
| jpeg_q75 | 97% | 5% | 0% |
| jpeg_q50 | 97% | 2% | 1% |
| downscale_50 | 93% | 5% | 1% |
| screenshot_125 | 95% | 2% | 2% |
| crop_90 | 94% | 4% | 2% |
| blur_r1 | 95% | 4% | 0% |

### Qwen2.5-VL-3B (white-box)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 96% | 78% | 96% |
| jpeg_q95 | 97% | 34% | 20% |
| jpeg_q75 | 97% | 11% | 3% |
| jpeg_q50 | 97% | 2% | 1% |
| downscale_50 | 93% | 1% | 2% |
| screenshot_125 | 95% | 4% | 2% |
| crop_90 | 94% | 1% | 2% |
| blur_r1 | 95% | 9% | 3% |

### Qwen2.5-VL-3B (EOT)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 70% | 62% |
| jpeg_q95 | 100% | 70% | 62% |
| jpeg_q75 | 98% | 69% | 51% |
| jpeg_q50 | 100% | 70% | 45% |
| downscale_50 | 95% | 68% | 45% |
| screenshot_125 | 98% | 31% | 36% |
| crop_90 | 100% | 50% | 38% |
| blur_r1 | 98% | 69% | 51% |

### Qwen2.5-VL-3B (white-box, loss-scaled re-attack)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 96% | 100% | 96% |
| jpeg_q95 | 97% | 37% | 20% |
| jpeg_q75 | 97% | 11% | 3% |
| jpeg_q50 | 97% | 2% | 1% |
| downscale_50 | 93% | 1% | 2% |
| screenshot_125 | 95% | 4% | 2% |
| crop_90 | 94% | 1% | 2% |
| blur_r1 | 95% | 11% | 3% |

### Qwen2.5-VL-3B (EOT, +40 steps)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 90% | 88% |
| jpeg_q95 | 100% | 90% | 90% |
| jpeg_q75 | 98% | 90% | 90% |
| jpeg_q50 | 100% | 85% | 78% |
| downscale_50 | 95% | 92% | 79% |
| screenshot_125 | 98% | 51% | 62% |
| crop_90 | 100% | 65% | 68% |
| blur_r1 | 98% | 95% | 92% |
