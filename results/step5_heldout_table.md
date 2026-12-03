### SmolVLM-256M (white-box, EOT subset)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 100% | 100% |
| jpeg_q30 | 90% | 14% | 0% |
| webp_q75 | 90% | 31% | 3% |
| downscale_33 | 68% | 11% | 0% |
| rotate_5 | 75% | 17% | 0% |
| brightness_0.8 | 90% | 100% | 92% |
| saturation_1.3 | 95% | 100% | 95% |
| sensor_noise_4 | 95% | 95% | 84% |
| messenger_chain | 72% | 0% | 0% |

### SmolVLM-256M (EOT)

| Transform | Clean acc | Untargeted success | Targeted success |
|---|---|---|---|
| none | 100% | 100% | 100% |
| jpeg_q30 | 90% | 78% | 22% |
| webp_q75 | 90% | 100% | 83% |
| downscale_33 | 68% | 56% | 11% |
| rotate_5 | 75% | 53% | 13% |
| brightness_0.8 | 90% | 100% | 97% |
| saturation_1.3 | 95% | 100% | 100% |
| sensor_noise_4 | 95% | 100% | 100% |
| messenger_chain | 72% | 38% | 3% |
