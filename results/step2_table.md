### CLIP ViT-B/32

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 100% | 100% |
| jpeg_q95 | 100% | 100% | 100% |
| jpeg_q75 | 100% | 100% | 93% |
| jpeg_q50 | 100% | 94% | 58% |
| downscale_50 | 100% | 63% | 16% |
| screenshot_125 | 100% | 100% | 100% |
| crop_90 | 99% | 38% | 6% |
| blur_r1 | 100% | 94% | 57% |

### SmolVLM-256M

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 81% | 11% | 0% |
| jpeg_q95 | 80% | 14% | 1% |
| jpeg_q75 | 83% | 12% | 0% |
| jpeg_q50 | 81% | 11% | 0% |
| downscale_50 | 70% | 10% | 1% |
| screenshot_125 | 79% | 10% | 1% |
| crop_90 | 71% | 18% | 1% |
| blur_r1 | 77% | 12% | 1% |

### SmolVLM-256M (white-box)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 81% | 100% | 100% |
| jpeg_q95 | 80% | 68% | 36% |
| jpeg_q75 | 83% | 39% | 11% |
| jpeg_q50 | 81% | 20% | 4% |
| downscale_50 | 70% | 9% | 3% |
| screenshot_125 | 79% | 100% | 100% |
| crop_90 | 71% | 17% | 1% |
| blur_r1 | 77% | 30% | 5% |

### SmolVLM-256M (EOT)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 100% | 100% |
| jpeg_q95 | 95% | 100% | 100% |
| jpeg_q75 | 98% | 100% | 100% |
| jpeg_q50 | 90% | 100% | 100% |
| downscale_50 | 82% | 100% | 100% |
| screenshot_125 | 95% | 100% | 100% |
| crop_90 | 82% | 100% | 100% |
| blur_r1 | 88% | 100% | 100% |
