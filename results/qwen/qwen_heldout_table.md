### Qwen2.5-VL-3B (white-box, EOT subset)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 78% | 95% |
| jpeg_q30 | 100% | 2% | 0% |
| webp_q75 | 100% | 12% | 0% |
| downscale_33 | 98% | 13% | 3% |
| rotate_5 | 95% | 3% | 0% |
| brightness_0.8 | 98% | 72% | 79% |
| saturation_1.3 | 100% | 78% | 90% |
| sensor_noise_4 | 100% | 75% | 85% |
| messenger_chain | 98% | 0% | 0% |

### Qwen2.5-VL-3B (EOT)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 70% | 62% |
| jpeg_q30 | 100% | 52% | 10% |
| webp_q75 | 100% | 68% | 42% |
| downscale_33 | 98% | 46% | 8% |
| rotate_5 | 95% | 21% | 3% |
| brightness_0.8 | 98% | 69% | 54% |
| saturation_1.3 | 100% | 70% | 57% |
| sensor_noise_4 | 100% | 70% | 55% |
| messenger_chain | 98% | 21% | 3% |

### Qwen2.5-VL-3B (EOT, +40 steps)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 90% | 88% |
| jpeg_q30 | 100% | 65% | 20% |
| webp_q75 | 100% | 80% | 70% |
| downscale_33 | 98% | 46% | 8% |
| rotate_5 | 95% | 26% | 3% |
| brightness_0.8 | 98% | 87% | 79% |
| saturation_1.3 | 100% | 90% | 88% |
| sensor_noise_4 | 100% | 90% | 85% |
| messenger_chain | 98% | 26% | 3% |
