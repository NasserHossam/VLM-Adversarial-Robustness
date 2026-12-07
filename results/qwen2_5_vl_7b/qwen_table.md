### Qwen2.5-VL-7B (white-box)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 100% | 95% |
| jpeg_q95 | 100% | 32% | 20% |
| jpeg_q75 | 100% | 2% | 0% |
| jpeg_q50 | 100% | 0% | 0% |
| downscale_50 | 100% | 5% | 0% |
| screenshot_125 | 100% | 0% | 0% |
| crop_90 | 100% | 0% | 0% |
| blur_r1 | 100% | 8% | 0% |

### Qwen2.5-VL-7B (EOT)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 85% | 55% |
| jpeg_q95 | 100% | 85% | 50% |
| jpeg_q75 | 100% | 80% | 50% |
| jpeg_q50 | 100% | 70% | 35% |
| downscale_50 | 100% | 70% | 40% |
| screenshot_125 | 100% | 50% | 40% |
| crop_90 | 100% | 45% | 35% |
| blur_r1 | 100% | 70% | 50% |
