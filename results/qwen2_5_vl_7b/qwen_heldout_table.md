### Qwen2.5-VL-7B (white-box, EOT subset)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 100% | 90% |
| jpeg_q30 | 100% | 5% | 0% |
| webp_q75 | 100% | 5% | 0% |
| downscale_33 | 90% | 0% | 0% |
| rotate_5 | 100% | 0% | 0% |
| brightness_0.8 | 100% | 95% | 80% |
| saturation_1.3 | 100% | 95% | 80% |
| sensor_noise_4 | 100% | 80% | 60% |
| messenger_chain | 100% | 0% | 0% |

### Qwen2.5-VL-7B (EOT)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 85% | 55% |
| jpeg_q30 | 100% | 25% | 10% |
| webp_q75 | 100% | 75% | 30% |
| downscale_33 | 90% | 22% | 0% |
| rotate_5 | 100% | 25% | 0% |
| brightness_0.8 | 100% | 85% | 55% |
| saturation_1.3 | 100% | 85% | 50% |
| sensor_noise_4 | 100% | 85% | 50% |
| messenger_chain | 100% | 0% | 0% |
