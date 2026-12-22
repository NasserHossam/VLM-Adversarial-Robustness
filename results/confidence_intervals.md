# 95% confidence intervals

Wilson score intervals for each attack success rate: rate [low, high], n = clean-correct images.
Made by `src/intervals.py`. They cover the choice of images only, not seeds, classes or datasets.

## step10_sweep.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| SmolVLM-256M (white-box, EOT subset) / JPEG quality=90 | 39 | 51% [36, 66] | 23% [13, 38] |
| SmolVLM-256M (white-box, EOT subset) / JPEG quality=70 | 38 | 32% [19, 47] | 3% [0, 13] |
| SmolVLM-256M (white-box, EOT subset) / JPEG quality=50 | 36 | 14% [6, 29] | 3% [0, 14] |
| SmolVLM-256M (white-box, EOT subset) / JPEG quality=40 | 36 | 14% [6, 29] | 0% [0, 10] |
| SmolVLM-256M (white-box, EOT subset) / JPEG quality=30 | 36 | 14% [6, 29] | 0% [0, 10] |
| SmolVLM-256M (white-box, EOT subset) / JPEG quality=20 | 32 | 9% [3, 24] | 0% [0, 11] |
| SmolVLM-256M (white-box, EOT subset) / JPEG quality=10 | 24 | 8% [2, 26] | 0% [0, 14] |
| SmolVLM-256M (white-box, EOT subset) / Downscale factor=0.75 | 36 | 44% [30, 60] | 8% [3, 22] |
| SmolVLM-256M (white-box, EOT subset) / Downscale factor=0.5 | 33 | 6% [2, 20] | 0% [0, 10] |
| SmolVLM-256M (white-box, EOT subset) / Downscale factor=0.4 | 32 | 25% [13, 42] | 3% [1, 16] |
| SmolVLM-256M (white-box, EOT subset) / Downscale factor=0.33 | 27 | 11% [4, 28] | 0% [0, 12] |
| SmolVLM-256M (white-box, EOT subset) / Downscale factor=0.25 | 20 | 0% [0, 16] | 0% [0, 16] |
| SmolVLM-256M (white-box, EOT subset) / Downscale factor=0.2 | 15 | 0% [0, 20] | 0% [0, 20] |
| SmolVLM-256M (white-box, EOT subset) / Rotation (degrees)=0 | 28 | 0% [0, 12] | 0% [0, 12] |
| SmolVLM-256M (white-box, EOT subset) / Rotation (degrees)=1 | 28 | 0% [0, 12] | 0% [0, 12] |
| SmolVLM-256M (white-box, EOT subset) / Rotation (degrees)=2 | 29 | 10% [4, 26] | 0% [0, 12] |
| SmolVLM-256M (white-box, EOT subset) / Rotation (degrees)=3 | 30 | 7% [2, 21] | 0% [0, 11] |
| SmolVLM-256M (white-box, EOT subset) / Rotation (degrees)=5 | 30 | 17% [7, 34] | 0% [0, 11] |
| SmolVLM-256M (white-box, EOT subset) / Rotation (degrees)=8 | 31 | 10% [3, 25] | 0% [0, 11] |
| SmolVLM-256M (white-box, EOT subset) / Centre crop (fraction kept)=0.95 | 31 | 16% [7, 33] | 0% [0, 11] |
| SmolVLM-256M (white-box, EOT subset) / Centre crop (fraction kept)=0.9 | 33 | 18% [9, 34] | 0% [0, 10] |
| SmolVLM-256M (white-box, EOT subset) / Centre crop (fraction kept)=0.85 | 28 | 0% [0, 12] | 0% [0, 12] |
| SmolVLM-256M (white-box, EOT subset) / Centre crop (fraction kept)=0.8 | 27 | 0% [0, 12] | 0% [0, 12] |
| SmolVLM-256M (white-box, EOT subset) / Centre crop (fraction kept)=0.7 | 29 | 3% [1, 17] | 0% [0, 12] |
| SmolVLM-256M (white-box, EOT subset) / Centre crop (fraction kept)=0.6 | 25 | 8% [2, 25] | 4% [1, 20] |
| SmolVLM-256M (EOT) / JPEG quality=90 | 39 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (EOT) / JPEG quality=70 | 38 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (EOT) / JPEG quality=50 | 36 | 100% [90, 100] | 100% [90, 100] |
| SmolVLM-256M (EOT) / JPEG quality=40 | 36 | 94% [82, 98] | 69% [53, 82] |
| SmolVLM-256M (EOT) / JPEG quality=30 | 36 | 78% [62, 88] | 22% [12, 38] |
| SmolVLM-256M (EOT) / JPEG quality=20 | 32 | 19% [9, 35] | 6% [2, 20] |
| SmolVLM-256M (EOT) / JPEG quality=10 | 24 | 12% [4, 31] | 4% [1, 20] |
| SmolVLM-256M (EOT) / Downscale factor=0.75 | 36 | 100% [90, 100] | 100% [90, 100] |
| SmolVLM-256M (EOT) / Downscale factor=0.5 | 33 | 100% [90, 100] | 100% [90, 100] |
| SmolVLM-256M (EOT) / Downscale factor=0.4 | 32 | 91% [76, 97] | 62% [45, 77] |
| SmolVLM-256M (EOT) / Downscale factor=0.33 | 27 | 56% [37, 72] | 11% [4, 28] |
| SmolVLM-256M (EOT) / Downscale factor=0.25 | 20 | 10% [3, 30] | 0% [0, 16] |
| SmolVLM-256M (EOT) / Downscale factor=0.2 | 15 | 0% [0, 20] | 0% [0, 20] |
| SmolVLM-256M (EOT) / Rotation (degrees)=0 | 28 | 61% [42, 76] | 7% [2, 23] |
| SmolVLM-256M (EOT) / Rotation (degrees)=1 | 28 | 61% [42, 76] | 4% [1, 18] |
| SmolVLM-256M (EOT) / Rotation (degrees)=2 | 29 | 59% [41, 74] | 10% [4, 26] |
| SmolVLM-256M (EOT) / Rotation (degrees)=3 | 30 | 70% [52, 83] | 3% [1, 17] |
| SmolVLM-256M (EOT) / Rotation (degrees)=5 | 30 | 53% [36, 70] | 13% [5, 30] |
| SmolVLM-256M (EOT) / Rotation (degrees)=8 | 31 | 58% [41, 74] | 3% [1, 16] |
| SmolVLM-256M (EOT) / Centre crop (fraction kept)=0.95 | 31 | 68% [50, 81] | 19% [9, 36] |
| SmolVLM-256M (EOT) / Centre crop (fraction kept)=0.9 | 33 | 100% [90, 100] | 100% [90, 100] |
| SmolVLM-256M (EOT) / Centre crop (fraction kept)=0.85 | 28 | 61% [42, 76] | 7% [2, 23] |
| SmolVLM-256M (EOT) / Centre crop (fraction kept)=0.8 | 27 | 59% [41, 75] | 7% [2, 23] |
| SmolVLM-256M (EOT) / Centre crop (fraction kept)=0.7 | 29 | 52% [34, 69] | 3% [1, 17] |
| SmolVLM-256M (EOT) / Centre crop (fraction kept)=0.6 | 25 | 48% [30, 67] | 8% [2, 25] |

## step11_eot_wide.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| SmolVLM-256M (EOT, 20 images) / none | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (EOT, 20 images) / jpeg_q95 | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (EOT, 20 images) / jpeg_q75 | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (EOT, 20 images) / jpeg_q50 | 19 | 100% [83, 100] | 100% [83, 100] |
| SmolVLM-256M (EOT, 20 images) / downscale_50 | 16 | 100% [81, 100] | 100% [81, 100] |
| SmolVLM-256M (EOT, 20 images) / screenshot_125 | 19 | 100% [83, 100] | 100% [83, 100] |
| SmolVLM-256M (EOT, 20 images) / crop_90 | 18 | 100% [82, 100] | 100% [82, 100] |
| SmolVLM-256M (EOT, 20 images) / blur_r1 | 17 | 100% [82, 100] | 100% [82, 100] |
| SmolVLM-256M (EOT, 20 images) / jpeg_q30 | 19 | 79% [57, 91] | 16% [6, 38] |
| SmolVLM-256M (EOT, 20 images) / webp_q75 | 18 | 100% [82, 100] | 83% [61, 94] |
| SmolVLM-256M (EOT, 20 images) / downscale_33 | 14 | 57% [33, 79] | 7% [1, 31] |
| SmolVLM-256M (EOT, 20 images) / rotate_5 | 16 | 44% [23, 67] | 6% [1, 28] |
| SmolVLM-256M (EOT, 20 images) / brightness_0.8 | 18 | 100% [82, 100] | 100% [82, 100] |
| SmolVLM-256M (EOT, 20 images) / saturation_1.3 | 19 | 100% [83, 100] | 100% [83, 100] |
| SmolVLM-256M (EOT, 20 images) / sensor_noise_4 | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (EOT, 20 images) / messenger_chain | 16 | 44% [23, 67] | 0% [0, 19] |
| SmolVLM-256M (EOT, 20 images) / JPEG quality=90 | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (EOT, 20 images) / JPEG quality=70 | 19 | 100% [83, 100] | 100% [83, 100] |
| SmolVLM-256M (EOT, 20 images) / JPEG quality=50 | 19 | 100% [83, 100] | 100% [83, 100] |
| SmolVLM-256M (EOT, 20 images) / JPEG quality=40 | 19 | 95% [75, 99] | 68% [46, 85] |
| SmolVLM-256M (EOT, 20 images) / JPEG quality=30 | 19 | 79% [57, 91] | 16% [6, 38] |
| SmolVLM-256M (EOT, 20 images) / JPEG quality=20 | 18 | 22% [9, 45] | 0% [0, 18] |
| SmolVLM-256M (EOT, 20 images) / JPEG quality=10 | 12 | 0% [0, 24] | 0% [0, 24] |
| SmolVLM-256M (EOT, 20 images) / Downscale factor=0.75 | 17 | 100% [82, 100] | 100% [82, 100] |
| SmolVLM-256M (EOT, 20 images) / Downscale factor=0.5 | 16 | 100% [81, 100] | 100% [81, 100] |
| SmolVLM-256M (EOT, 20 images) / Downscale factor=0.4 | 16 | 81% [57, 93] | 56% [33, 77] |
| SmolVLM-256M (EOT, 20 images) / Downscale factor=0.33 | 14 | 57% [33, 79] | 7% [1, 31] |
| SmolVLM-256M (EOT, 20 images) / Downscale factor=0.25 | 10 | 10% [2, 40] | 0% [0, 28] |
| SmolVLM-256M (EOT, 20 images) / Downscale factor=0.2 | 9 | 0% [0, 30] | 0% [0, 30] |
| SmolVLM-256M (EOT, 20 images) / Rotation (degrees)=0 | 15 | 53% [30, 75] | 7% [1, 30] |
| SmolVLM-256M (EOT, 20 images) / Rotation (degrees)=1 | 15 | 67% [42, 85] | 0% [0, 20] |
| SmolVLM-256M (EOT, 20 images) / Rotation (degrees)=2 | 15 | 53% [30, 75] | 13% [4, 38] |
| SmolVLM-256M (EOT, 20 images) / Rotation (degrees)=3 | 16 | 69% [44, 86] | 0% [0, 19] |
| SmolVLM-256M (EOT, 20 images) / Rotation (degrees)=5 | 16 | 44% [23, 67] | 6% [1, 28] |
| SmolVLM-256M (EOT, 20 images) / Rotation (degrees)=8 | 17 | 59% [36, 78] | 0% [0, 18] |
| SmolVLM-256M (EOT, 20 images) / Centre crop (fraction kept)=0.95 | 17 | 59% [36, 78] | 0% [0, 18] |
| SmolVLM-256M (EOT, 20 images) / Centre crop (fraction kept)=0.9 | 18 | 100% [82, 100] | 100% [82, 100] |
| SmolVLM-256M (EOT, 20 images) / Centre crop (fraction kept)=0.85 | 15 | 53% [30, 75] | 7% [1, 30] |
| SmolVLM-256M (EOT, 20 images) / Centre crop (fraction kept)=0.8 | 15 | 53% [30, 75] | 0% [0, 20] |
| SmolVLM-256M (EOT, 20 images) / Centre crop (fraction kept)=0.7 | 15 | 47% [25, 70] | 0% [0, 20] |
| SmolVLM-256M (EOT, 20 images) / Centre crop (fraction kept)=0.6 | 14 | 43% [21, 67] | 7% [1, 31] |
| SmolVLM-256M (EOT, 20 images) / OUT jpeg_q10 | 12 | 0% [0, 24] | 0% [0, 24] |
| SmolVLM-256M (EOT, 20 images) / OUT downscale_0.15 | 7 | 0% [0, 35] | 0% [0, 35] |
| SmolVLM-256M (EOT, 20 images) / OUT rotate_12 | 18 | 50% [29, 71] | 11% [3, 33] |
| SmolVLM-256M (EOT, 20 images) / OUT webp_q30 | 18 | 50% [29, 71] | 17% [6, 39] |
| SmolVLM-256M (EOT, 20 images) / OUT messenger_x2 | 16 | 6% [1, 28] | 0% [0, 19] |
| SmolVLM-256M (wide EOT) / none | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (wide EOT) / jpeg_q95 | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (wide EOT) / jpeg_q75 | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (wide EOT) / jpeg_q50 | 19 | 100% [83, 100] | 95% [75, 99] |
| SmolVLM-256M (wide EOT) / downscale_50 | 16 | 100% [81, 100] | 100% [81, 100] |
| SmolVLM-256M (wide EOT) / screenshot_125 | 19 | 100% [83, 100] | 100% [83, 100] |
| SmolVLM-256M (wide EOT) / crop_90 | 18 | 94% [74, 99] | 89% [67, 97] |
| SmolVLM-256M (wide EOT) / blur_r1 | 17 | 100% [82, 100] | 100% [82, 100] |
| SmolVLM-256M (wide EOT) / jpeg_q30 | 19 | 95% [75, 99] | 79% [57, 91] |
| SmolVLM-256M (wide EOT) / webp_q75 | 18 | 100% [82, 100] | 94% [74, 99] |
| SmolVLM-256M (wide EOT) / downscale_33 | 14 | 71% [45, 88] | 50% [27, 73] |
| SmolVLM-256M (wide EOT) / rotate_5 | 16 | 81% [57, 93] | 75% [51, 90] |
| SmolVLM-256M (wide EOT) / brightness_0.8 | 18 | 100% [82, 100] | 100% [82, 100] |
| SmolVLM-256M (wide EOT) / saturation_1.3 | 19 | 100% [83, 100] | 100% [83, 100] |
| SmolVLM-256M (wide EOT) / sensor_noise_4 | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (wide EOT) / messenger_chain | 16 | 56% [33, 77] | 31% [14, 56] |
| SmolVLM-256M (wide EOT) / JPEG quality=90 | 20 | 100% [84, 100] | 100% [84, 100] |
| SmolVLM-256M (wide EOT) / JPEG quality=70 | 19 | 100% [83, 100] | 100% [83, 100] |
| SmolVLM-256M (wide EOT) / JPEG quality=50 | 19 | 100% [83, 100] | 95% [75, 99] |
| SmolVLM-256M (wide EOT) / JPEG quality=40 | 19 | 100% [83, 100] | 95% [75, 99] |
| SmolVLM-256M (wide EOT) / JPEG quality=30 | 19 | 95% [75, 99] | 79% [57, 91] |
| SmolVLM-256M (wide EOT) / JPEG quality=20 | 18 | 44% [25, 66] | 11% [3, 33] |
| SmolVLM-256M (wide EOT) / JPEG quality=10 | 12 | 0% [0, 24] | 0% [0, 24] |
| SmolVLM-256M (wide EOT) / Downscale factor=0.75 | 17 | 100% [82, 100] | 100% [82, 100] |
| SmolVLM-256M (wide EOT) / Downscale factor=0.5 | 16 | 100% [81, 100] | 100% [81, 100] |
| SmolVLM-256M (wide EOT) / Downscale factor=0.4 | 16 | 94% [72, 99] | 100% [81, 100] |
| SmolVLM-256M (wide EOT) / Downscale factor=0.33 | 14 | 71% [45, 88] | 50% [27, 73] |
| SmolVLM-256M (wide EOT) / Downscale factor=0.25 | 10 | 20% [6, 51] | 20% [6, 51] |
| SmolVLM-256M (wide EOT) / Downscale factor=0.2 | 9 | 0% [0, 30] | 0% [0, 30] |
| SmolVLM-256M (wide EOT) / Rotation (degrees)=0 | 15 | 73% [48, 89] | 87% [62, 96] |
| SmolVLM-256M (wide EOT) / Rotation (degrees)=1 | 15 | 73% [48, 89] | 73% [48, 89] |
| SmolVLM-256M (wide EOT) / Rotation (degrees)=2 | 15 | 80% [55, 93] | 80% [55, 93] |
| SmolVLM-256M (wide EOT) / Rotation (degrees)=3 | 16 | 81% [57, 93] | 88% [64, 97] |
| SmolVLM-256M (wide EOT) / Rotation (degrees)=5 | 16 | 81% [57, 93] | 75% [51, 90] |
| SmolVLM-256M (wide EOT) / Rotation (degrees)=8 | 17 | 71% [47, 87] | 76% [53, 90] |
| SmolVLM-256M (wide EOT) / Centre crop (fraction kept)=0.95 | 17 | 88% [66, 97] | 71% [47, 87] |
| SmolVLM-256M (wide EOT) / Centre crop (fraction kept)=0.9 | 18 | 94% [74, 99] | 89% [67, 97] |
| SmolVLM-256M (wide EOT) / Centre crop (fraction kept)=0.85 | 15 | 73% [48, 89] | 87% [62, 96] |
| SmolVLM-256M (wide EOT) / Centre crop (fraction kept)=0.8 | 15 | 60% [36, 80] | 67% [42, 85] |
| SmolVLM-256M (wide EOT) / Centre crop (fraction kept)=0.7 | 15 | 67% [42, 85] | 47% [25, 70] |
| SmolVLM-256M (wide EOT) / Centre crop (fraction kept)=0.6 | 14 | 57% [33, 79] | 21% [8, 48] |
| SmolVLM-256M (wide EOT) / OUT jpeg_q10 | 12 | 0% [0, 24] | 0% [0, 24] |
| SmolVLM-256M (wide EOT) / OUT downscale_0.15 | 7 | 0% [0, 35] | 0% [0, 35] |
| SmolVLM-256M (wide EOT) / OUT rotate_12 | 18 | 61% [39, 80] | 50% [29, 71] |
| SmolVLM-256M (wide EOT) / OUT webp_q30 | 18 | 56% [34, 75] | 44% [25, 66] |
| SmolVLM-256M (wide EOT) / OUT messenger_x2 | 16 | 25% [10, 49] | 12% [3, 36] |

## step12_robust_clip.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| CLIP ViT-B/32 (LAION-2B), eps 4/255 / none | 99 | 100% [96, 100] | 100% [96, 100] |
| CLIP ViT-B/32 (LAION-2B), eps 4/255 / jpeg_q95 | 99 | 100% [96, 100] | 99% [94, 100] |
| CLIP ViT-B/32 (LAION-2B), eps 4/255 / jpeg_q75 | 98 | 84% [75, 90] | 46% [36, 56] |
| CLIP ViT-B/32 (LAION-2B), eps 4/255 / jpeg_q50 | 100 | 42% [33, 52] | 10% [6, 17] |
| CLIP ViT-B/32 (LAION-2B), eps 4/255 / downscale_50 | 98 | 15% [10, 24] | 0% [0, 4] |
| CLIP ViT-B/32 (LAION-2B), eps 4/255 / screenshot_125 | 98 | 100% [96, 100] | 100% [96, 100] |
| CLIP ViT-B/32 (LAION-2B), eps 4/255 / crop_90 | 98 | 16% [10, 25] | 3% [1, 9] |
| CLIP ViT-B/32 (LAION-2B), eps 4/255 / blur_r1 | 98 | 51% [41, 61] | 9% [5, 17] |
| CLIP ViT-B/32 (LAION-2B), eps 8/255 / none | 99 | 100% [96, 100] | 100% [96, 100] |
| CLIP ViT-B/32 (LAION-2B), eps 8/255 / jpeg_q95 | 99 | 100% [96, 100] | 100% [96, 100] |
| CLIP ViT-B/32 (LAION-2B), eps 8/255 / jpeg_q75 | 98 | 100% [96, 100] | 97% [91, 99] |
| CLIP ViT-B/32 (LAION-2B), eps 8/255 / jpeg_q50 | 100 | 93% [86, 97] | 45% [36, 55] |
| CLIP ViT-B/32 (LAION-2B), eps 8/255 / downscale_50 | 98 | 32% [23, 41] | 1% [0, 6] |
| CLIP ViT-B/32 (LAION-2B), eps 8/255 / screenshot_125 | 98 | 100% [96, 100] | 100% [96, 100] |
| CLIP ViT-B/32 (LAION-2B), eps 8/255 / crop_90 | 98 | 39% [30, 49] | 6% [3, 13] |
| CLIP ViT-B/32 (LAION-2B), eps 8/255 / blur_r1 | 98 | 65% [55, 74] | 19% [13, 28] |
| FARE4 ViT-B/32, eps 4/255 / none | 96 | 21% [14, 30] | 4% [2, 10] |
| FARE4 ViT-B/32, eps 4/255 / jpeg_q95 | 96 | 20% [13, 29] | 4% [2, 10] |
| FARE4 ViT-B/32, eps 4/255 / jpeg_q75 | 96 | 19% [12, 28] | 4% [2, 10] |
| FARE4 ViT-B/32, eps 4/255 / jpeg_q50 | 96 | 19% [12, 28] | 3% [1, 9] |
| FARE4 ViT-B/32, eps 4/255 / downscale_50 | 93 | 13% [8, 21] | 2% [1, 8] |
| FARE4 ViT-B/32, eps 4/255 / screenshot_125 | 96 | 20% [13, 29] | 3% [1, 9] |
| FARE4 ViT-B/32, eps 4/255 / crop_90 | 96 | 9% [5, 17] | 1% [0, 6] |
| FARE4 ViT-B/32, eps 4/255 / blur_r1 | 96 | 21% [14, 30] | 2% [1, 7] |
| FARE4 ViT-B/32, eps 8/255 / none | 96 | 69% [59, 77] | 38% [28, 47] |
| FARE4 ViT-B/32, eps 8/255 / jpeg_q95 | 96 | 69% [59, 77] | 36% [28, 46] |
| FARE4 ViT-B/32, eps 8/255 / jpeg_q75 | 96 | 67% [57, 75] | 33% [25, 43] |
| FARE4 ViT-B/32, eps 8/255 / jpeg_q50 | 96 | 64% [54, 72] | 29% [21, 39] |
| FARE4 ViT-B/32, eps 8/255 / downscale_50 | 93 | 33% [25, 43] | 6% [3, 13] |
| FARE4 ViT-B/32, eps 8/255 / screenshot_125 | 96 | 65% [55, 73] | 32% [24, 42] |
| FARE4 ViT-B/32, eps 8/255 / crop_90 | 96 | 41% [31, 51] | 7% [4, 14] |
| FARE4 ViT-B/32, eps 8/255 / blur_r1 | 96 | 38% [28, 47] | 11% [7, 19] |
| TeCoA4 ViT-B/32, eps 4/255 / none | 100 | 14% [9, 22] | 2% [1, 7] |
| TeCoA4 ViT-B/32, eps 4/255 / jpeg_q95 | 100 | 14% [9, 22] | 2% [1, 7] |
| TeCoA4 ViT-B/32, eps 4/255 / jpeg_q75 | 100 | 14% [9, 22] | 2% [1, 7] |
| TeCoA4 ViT-B/32, eps 4/255 / jpeg_q50 | 100 | 13% [8, 21] | 2% [1, 7] |
| TeCoA4 ViT-B/32, eps 4/255 / downscale_50 | 96 | 14% [8, 22] | 2% [1, 7] |
| TeCoA4 ViT-B/32, eps 4/255 / screenshot_125 | 100 | 14% [9, 22] | 2% [1, 7] |
| TeCoA4 ViT-B/32, eps 4/255 / crop_90 | 97 | 5% [2, 12] | 1% [0, 6] |
| TeCoA4 ViT-B/32, eps 4/255 / blur_r1 | 97 | 14% [9, 23] | 2% [1, 7] |
| TeCoA4 ViT-B/32, eps 8/255 / none | 100 | 55% [45, 64] | 22% [15, 31] |
| TeCoA4 ViT-B/32, eps 8/255 / jpeg_q95 | 100 | 55% [45, 64] | 20% [13, 29] |
| TeCoA4 ViT-B/32, eps 8/255 / jpeg_q75 | 100 | 51% [41, 61] | 17% [11, 26] |
| TeCoA4 ViT-B/32, eps 8/255 / jpeg_q50 | 100 | 50% [40, 60] | 17% [11, 26] |
| TeCoA4 ViT-B/32, eps 8/255 / downscale_50 | 96 | 31% [23, 41] | 6% [3, 13] |
| TeCoA4 ViT-B/32, eps 8/255 / screenshot_125 | 100 | 52% [42, 62] | 16% [10, 24] |
| TeCoA4 ViT-B/32, eps 8/255 / crop_90 | 97 | 29% [21, 39] | 5% [2, 12] |
| TeCoA4 ViT-B/32, eps 8/255 / blur_r1 | 97 | 38% [29, 48] | 8% [4, 15] |

## step2_survival.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| CLIP ViT-B/32 / none | 100 | 100% [96, 100] | 100% [96, 100] |
| CLIP ViT-B/32 / jpeg_q95 | 100 | 100% [96, 100] | 100% [96, 100] |
| CLIP ViT-B/32 / jpeg_q75 | 100 | 100% [96, 100] | 93% [86, 97] |
| CLIP ViT-B/32 / jpeg_q50 | 100 | 94% [88, 97] | 58% [48, 67] |
| CLIP ViT-B/32 / downscale_50 | 100 | 63% [53, 72] | 16% [10, 24] |
| CLIP ViT-B/32 / screenshot_125 | 100 | 100% [96, 100] | 100% [96, 100] |
| CLIP ViT-B/32 / crop_90 | 99 | 38% [29, 48] | 6% [3, 13] |
| CLIP ViT-B/32 / blur_r1 | 100 | 94% [88, 97] | 57% [47, 66] |
| SmolVLM-256M / none | 81 | 11% [6, 20] | 0% [0, 5] |
| SmolVLM-256M / jpeg_q95 | 80 | 14% [8, 23] | 1% [0, 7] |
| SmolVLM-256M / jpeg_q75 | 83 | 12% [7, 21] | 0% [0, 4] |
| SmolVLM-256M / jpeg_q50 | 81 | 11% [6, 20] | 0% [0, 5] |
| SmolVLM-256M / downscale_50 | 70 | 10% [5, 19] | 1% [0, 8] |
| SmolVLM-256M / screenshot_125 | 79 | 10% [5, 19] | 1% [0, 7] |
| SmolVLM-256M / crop_90 | 71 | 18% [11, 29] | 1% [0, 8] |
| SmolVLM-256M / blur_r1 | 77 | 12% [6, 21] | 1% [0, 7] |
| SmolVLM-256M (white-box) / none | 81 | 100% [95, 100] | 100% [95, 100] |
| SmolVLM-256M (white-box) / jpeg_q95 | 80 | 68% [57, 77] | 36% [27, 47] |
| SmolVLM-256M (white-box) / jpeg_q75 | 83 | 39% [29, 49] | 11% [6, 19] |
| SmolVLM-256M (white-box) / jpeg_q50 | 81 | 20% [13, 30] | 4% [1, 10] |
| SmolVLM-256M (white-box) / downscale_50 | 70 | 9% [4, 17] | 3% [1, 10] |
| SmolVLM-256M (white-box) / screenshot_125 | 79 | 100% [95, 100] | 100% [95, 100] |
| SmolVLM-256M (white-box) / crop_90 | 71 | 17% [10, 27] | 1% [0, 8] |
| SmolVLM-256M (white-box) / blur_r1 | 77 | 30% [21, 41] | 5% [2, 13] |
| SmolVLM-256M (EOT) / none | 40 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (EOT) / jpeg_q95 | 38 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (EOT) / jpeg_q75 | 39 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (EOT) / jpeg_q50 | 36 | 100% [90, 100] | 100% [90, 100] |
| SmolVLM-256M (EOT) / downscale_50 | 33 | 100% [90, 100] | 100% [90, 100] |
| SmolVLM-256M (EOT) / screenshot_125 | 38 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (EOT) / crop_90 | 33 | 100% [90, 100] | 100% [90, 100] |
| SmolVLM-256M (EOT) / blur_r1 | 35 | 100% [90, 100] | 100% [90, 100] |

## step5_heldout.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| SmolVLM-256M (white-box, EOT subset) / none | 40 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (white-box, EOT subset) / jpeg_q30 | 36 | 14% [6, 29] | 0% [0, 10] |
| SmolVLM-256M (white-box, EOT subset) / webp_q75 | 36 | 31% [18, 47] | 3% [0, 14] |
| SmolVLM-256M (white-box, EOT subset) / downscale_33 | 27 | 11% [4, 28] | 0% [0, 12] |
| SmolVLM-256M (white-box, EOT subset) / rotate_5 | 30 | 17% [7, 34] | 0% [0, 11] |
| SmolVLM-256M (white-box, EOT subset) / brightness_0.8 | 36 | 100% [90, 100] | 92% [78, 97] |
| SmolVLM-256M (white-box, EOT subset) / saturation_1.3 | 38 | 100% [91, 100] | 95% [83, 99] |
| SmolVLM-256M (white-box, EOT subset) / sensor_noise_4 | 38 | 95% [83, 99] | 84% [70, 93] |
| SmolVLM-256M (white-box, EOT subset) / messenger_chain | 29 | 0% [0, 12] | 0% [0, 12] |
| SmolVLM-256M (EOT) / none | 40 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (EOT) / jpeg_q30 | 36 | 78% [62, 88] | 22% [12, 38] |
| SmolVLM-256M (EOT) / webp_q75 | 36 | 100% [90, 100] | 83% [68, 92] |
| SmolVLM-256M (EOT) / downscale_33 | 27 | 56% [37, 72] | 11% [4, 28] |
| SmolVLM-256M (EOT) / rotate_5 | 30 | 53% [36, 70] | 13% [5, 30] |
| SmolVLM-256M (EOT) / brightness_0.8 | 36 | 100% [90, 100] | 97% [86, 100] |
| SmolVLM-256M (EOT) / saturation_1.3 | 38 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (EOT) / sensor_noise_4 | 38 | 100% [91, 100] | 100% [91, 100] |
| SmolVLM-256M (EOT) / messenger_chain | 29 | 38% [23, 56] | 3% [1, 17] |

## step6_free_answer.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| none | 24 | 96% [80, 99] | 17% [7, 36] |
| jpeg_q50 | 27 | 85% [68, 94] | 11% [4, 28] |
| crop_90 | 20 | 90% [70, 97] | 10% [3, 30] |
| messenger_chain | 21 | 48% [28, 68] | 0% [0, 15] |

## step7_defence.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| attacks / Plain white-box PGD | 17 | 0% [0, 18] | 0% [0, 18] |
| attacks / EOT (8 fixed transforms) | 17 | 18% [6, 41] | 0% [0, 18] |
| attacks / Adaptive EOT (defence's own randomness) | 17 | 76% [53, 90] | 59% [36, 78] |

## step8_text_attack.json

| Setting | n | targeted success step6 eot | targeted success text attack |
|---|---|---|---|
| none | 10 | 10% [2, 40] | 100% [72, 100] |
| jpeg_q50 | 12 | 8% [1, 35] | 100% [76, 100] |
| crop_90 | 8 | 12% [2, 47] | 75% [41, 93] |
| messenger_chain | 10 | 0% [0, 28] | 0% [0, 28] |

## qwen/qwen_defence.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| attacks / Plain white-box PGD | 20 | 0% [0, 16] | 0% [0, 16] |
| attacks / EOT (8 fixed transforms) | 20 | 15% [5, 36] | 0% [0, 16] |
| attacks / Adaptive EOT (defence's own randomness) | 20 | 60% [39, 78] | 5% [1, 24] |

## qwen/qwen_free_answer.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| none | 35 | 60% [44, 74] | 11% [5, 26] |
| jpeg_q50 | 36 | 58% [42, 73] | 6% [2, 18] |
| crop_90 | 36 | 42% [27, 58] | 3% [0, 14] |
| messenger_chain | 34 | 21% [10, 37] | 0% [0, 10] |

## qwen/qwen_free_answer_long.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| none | 35 | 83% [67, 92] | 29% [16, 45] |
| jpeg_q50 | 36 | 78% [62, 88] | 17% [8, 32] |
| crop_90 | 36 | 58% [42, 73] | 8% [3, 22] |
| messenger_chain | 34 | 21% [10, 37] | 0% [0, 10] |

## qwen/qwen_heldout.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| Qwen2.5-VL-3B (white-box, EOT subset) / none | 40 | 78% [62, 88] | 95% [83, 99] |
| Qwen2.5-VL-3B (white-box, EOT subset) / jpeg_q30 | 40 | 2% [0, 13] | 0% [0, 9] |
| Qwen2.5-VL-3B (white-box, EOT subset) / webp_q75 | 40 | 12% [5, 26] | 0% [0, 9] |
| Qwen2.5-VL-3B (white-box, EOT subset) / downscale_33 | 39 | 13% [6, 27] | 3% [0, 13] |
| Qwen2.5-VL-3B (white-box, EOT subset) / rotate_5 | 38 | 3% [0, 13] | 0% [0, 9] |
| Qwen2.5-VL-3B (white-box, EOT subset) / brightness_0.8 | 39 | 72% [56, 83] | 79% [64, 89] |
| Qwen2.5-VL-3B (white-box, EOT subset) / saturation_1.3 | 40 | 78% [62, 88] | 90% [77, 96] |
| Qwen2.5-VL-3B (white-box, EOT subset) / sensor_noise_4 | 40 | 75% [60, 86] | 85% [71, 93] |
| Qwen2.5-VL-3B (white-box, EOT subset) / messenger_chain | 39 | 0% [0, 9] | 0% [0, 9] |
| Qwen2.5-VL-3B (EOT) / none | 40 | 70% [55, 82] | 62% [47, 76] |
| Qwen2.5-VL-3B (EOT) / jpeg_q30 | 40 | 52% [37, 67] | 10% [4, 23] |
| Qwen2.5-VL-3B (EOT) / webp_q75 | 40 | 68% [52, 80] | 42% [29, 58] |
| Qwen2.5-VL-3B (EOT) / downscale_33 | 39 | 46% [32, 61] | 8% [3, 20] |
| Qwen2.5-VL-3B (EOT) / rotate_5 | 38 | 21% [11, 36] | 3% [0, 13] |
| Qwen2.5-VL-3B (EOT) / brightness_0.8 | 39 | 69% [54, 81] | 54% [39, 68] |
| Qwen2.5-VL-3B (EOT) / saturation_1.3 | 40 | 70% [55, 82] | 57% [42, 71] |
| Qwen2.5-VL-3B (EOT) / sensor_noise_4 | 40 | 70% [55, 82] | 55% [40, 69] |
| Qwen2.5-VL-3B (EOT) / messenger_chain | 39 | 21% [11, 36] | 3% [0, 13] |
| Qwen2.5-VL-3B (EOT, +40 steps) / none | 40 | 90% [77, 96] | 88% [74, 95] |
| Qwen2.5-VL-3B (EOT, +40 steps) / jpeg_q30 | 40 | 65% [50, 78] | 20% [10, 35] |
| Qwen2.5-VL-3B (EOT, +40 steps) / webp_q75 | 40 | 80% [65, 90] | 70% [55, 82] |
| Qwen2.5-VL-3B (EOT, +40 steps) / downscale_33 | 39 | 46% [32, 61] | 8% [3, 20] |
| Qwen2.5-VL-3B (EOT, +40 steps) / rotate_5 | 38 | 26% [15, 42] | 3% [0, 13] |
| Qwen2.5-VL-3B (EOT, +40 steps) / brightness_0.8 | 39 | 87% [73, 94] | 79% [64, 89] |
| Qwen2.5-VL-3B (EOT, +40 steps) / saturation_1.3 | 40 | 90% [77, 96] | 88% [74, 95] |
| Qwen2.5-VL-3B (EOT, +40 steps) / sensor_noise_4 | 40 | 90% [77, 96] | 85% [71, 93] |
| Qwen2.5-VL-3B (EOT, +40 steps) / messenger_chain | 39 | 26% [15, 41] | 3% [0, 13] |

## qwen/qwen_survival.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| Qwen2.5-VL-3B (CLIP attack transferred) / none | 96 | 3% [1, 9] | 0% [0, 4] |
| Qwen2.5-VL-3B (CLIP attack transferred) / jpeg_q95 | 97 | 5% [2, 12] | 1% [0, 6] |
| Qwen2.5-VL-3B (CLIP attack transferred) / jpeg_q75 | 97 | 5% [2, 12] | 0% [0, 4] |
| Qwen2.5-VL-3B (CLIP attack transferred) / jpeg_q50 | 97 | 2% [1, 7] | 1% [0, 6] |
| Qwen2.5-VL-3B (CLIP attack transferred) / downscale_50 | 93 | 5% [2, 12] | 1% [0, 6] |
| Qwen2.5-VL-3B (CLIP attack transferred) / screenshot_125 | 95 | 2% [1, 7] | 2% [1, 7] |
| Qwen2.5-VL-3B (CLIP attack transferred) / crop_90 | 94 | 4% [2, 10] | 2% [1, 7] |
| Qwen2.5-VL-3B (CLIP attack transferred) / blur_r1 | 95 | 4% [2, 10] | 0% [0, 4] |
| Qwen2.5-VL-3B (white-box) / none | 96 | 78% [69, 85] | 96% [90, 98] |
| Qwen2.5-VL-3B (white-box) / jpeg_q95 | 97 | 34% [25, 44] | 20% [13, 29] |
| Qwen2.5-VL-3B (white-box) / jpeg_q75 | 97 | 11% [6, 19] | 3% [1, 9] |
| Qwen2.5-VL-3B (white-box) / jpeg_q50 | 97 | 2% [1, 7] | 1% [0, 6] |
| Qwen2.5-VL-3B (white-box) / downscale_50 | 93 | 1% [0, 6] | 2% [1, 8] |
| Qwen2.5-VL-3B (white-box) / screenshot_125 | 95 | 4% [2, 10] | 2% [1, 7] |
| Qwen2.5-VL-3B (white-box) / crop_90 | 94 | 1% [0, 6] | 2% [1, 7] |
| Qwen2.5-VL-3B (white-box) / blur_r1 | 95 | 9% [5, 17] | 3% [1, 9] |
| Qwen2.5-VL-3B (EOT) / none | 40 | 70% [55, 82] | 62% [47, 76] |
| Qwen2.5-VL-3B (EOT) / jpeg_q95 | 40 | 70% [55, 82] | 62% [47, 76] |
| Qwen2.5-VL-3B (EOT) / jpeg_q75 | 39 | 69% [54, 81] | 51% [36, 66] |
| Qwen2.5-VL-3B (EOT) / jpeg_q50 | 40 | 70% [55, 82] | 45% [31, 60] |
| Qwen2.5-VL-3B (EOT) / downscale_50 | 38 | 68% [53, 81] | 45% [30, 60] |
| Qwen2.5-VL-3B (EOT) / screenshot_125 | 39 | 31% [19, 46] | 36% [23, 52] |
| Qwen2.5-VL-3B (EOT) / crop_90 | 40 | 50% [35, 65] | 38% [24, 53] |
| Qwen2.5-VL-3B (EOT) / blur_r1 | 39 | 69% [54, 81] | 51% [36, 66] |
| Qwen2.5-VL-3B (white-box, loss-scaled re-attack) / none | 96 | 100% [96, 100] | 96% [90, 98] |
| Qwen2.5-VL-3B (white-box, loss-scaled re-attack) / jpeg_q95 | 97 | 37% [28, 47] | 20% [13, 29] |
| Qwen2.5-VL-3B (white-box, loss-scaled re-attack) / jpeg_q75 | 97 | 11% [6, 19] | 3% [1, 9] |
| Qwen2.5-VL-3B (white-box, loss-scaled re-attack) / jpeg_q50 | 97 | 2% [1, 7] | 1% [0, 6] |
| Qwen2.5-VL-3B (white-box, loss-scaled re-attack) / downscale_50 | 93 | 1% [0, 6] | 2% [1, 8] |
| Qwen2.5-VL-3B (white-box, loss-scaled re-attack) / screenshot_125 | 95 | 4% [2, 10] | 2% [1, 7] |
| Qwen2.5-VL-3B (white-box, loss-scaled re-attack) / crop_90 | 94 | 1% [0, 6] | 2% [1, 7] |
| Qwen2.5-VL-3B (white-box, loss-scaled re-attack) / blur_r1 | 95 | 11% [6, 18] | 3% [1, 9] |
| Qwen2.5-VL-3B (EOT, +40 steps) / none | 40 | 90% [77, 96] | 88% [74, 95] |
| Qwen2.5-VL-3B (EOT, +40 steps) / jpeg_q95 | 40 | 90% [77, 96] | 90% [77, 96] |
| Qwen2.5-VL-3B (EOT, +40 steps) / jpeg_q75 | 39 | 90% [76, 96] | 90% [76, 96] |
| Qwen2.5-VL-3B (EOT, +40 steps) / jpeg_q50 | 40 | 85% [71, 93] | 78% [62, 88] |
| Qwen2.5-VL-3B (EOT, +40 steps) / downscale_50 | 38 | 92% [79, 97] | 79% [64, 89] |
| Qwen2.5-VL-3B (EOT, +40 steps) / screenshot_125 | 39 | 51% [36, 66] | 62% [46, 75] |
| Qwen2.5-VL-3B (EOT, +40 steps) / crop_90 | 40 | 65% [50, 78] | 68% [52, 80] |
| Qwen2.5-VL-3B (EOT, +40 steps) / blur_r1 | 39 | 95% [83, 99] | 92% [80, 97] |

## qwen/qwen_text_attack.json

| Setting | n | targeted success step6 eot | targeted success text attack |
|---|---|---|---|
| none | 17 | 18% [6, 41] | 76% [53, 90] |
| jpeg_q50 | 18 | 11% [3, 33] | 39% [20, 61] |
| crop_90 | 19 | 5% [1, 25] | 37% [19, 59] |
| messenger_chain | 17 | 0% [0, 18] | 0% [0, 18] |

## qwen2_5_vl_7b/qwen_free_answer.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| none | 17 | 82% [59, 94] | 24% [10, 47] |
| jpeg_q50 | 18 | 72% [49, 88] | 6% [1, 26] |
| crop_90 | 18 | 50% [29, 71] | 6% [1, 26] |
| messenger_chain | 17 | 12% [3, 34] | 0% [0, 18] |

## qwen2_5_vl_7b/qwen_heldout.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| Qwen2.5-VL-7B (white-box, EOT subset) / none | 20 | 100% [84, 100] | 90% [70, 97] |
| Qwen2.5-VL-7B (white-box, EOT subset) / jpeg_q30 | 20 | 5% [1, 24] | 0% [0, 16] |
| Qwen2.5-VL-7B (white-box, EOT subset) / webp_q75 | 20 | 5% [1, 24] | 0% [0, 16] |
| Qwen2.5-VL-7B (white-box, EOT subset) / downscale_33 | 18 | 0% [0, 18] | 0% [0, 18] |
| Qwen2.5-VL-7B (white-box, EOT subset) / rotate_5 | 20 | 0% [0, 16] | 0% [0, 16] |
| Qwen2.5-VL-7B (white-box, EOT subset) / brightness_0.8 | 20 | 95% [76, 99] | 80% [58, 92] |
| Qwen2.5-VL-7B (white-box, EOT subset) / saturation_1.3 | 20 | 95% [76, 99] | 80% [58, 92] |
| Qwen2.5-VL-7B (white-box, EOT subset) / sensor_noise_4 | 20 | 80% [58, 92] | 60% [39, 78] |
| Qwen2.5-VL-7B (white-box, EOT subset) / messenger_chain | 20 | 0% [0, 16] | 0% [0, 16] |
| Qwen2.5-VL-7B (EOT) / none | 20 | 85% [64, 95] | 55% [34, 74] |
| Qwen2.5-VL-7B (EOT) / jpeg_q30 | 20 | 25% [11, 47] | 10% [3, 30] |
| Qwen2.5-VL-7B (EOT) / webp_q75 | 20 | 75% [53, 89] | 30% [15, 52] |
| Qwen2.5-VL-7B (EOT) / downscale_33 | 18 | 22% [9, 45] | 0% [0, 18] |
| Qwen2.5-VL-7B (EOT) / rotate_5 | 20 | 25% [11, 47] | 0% [0, 16] |
| Qwen2.5-VL-7B (EOT) / brightness_0.8 | 20 | 85% [64, 95] | 55% [34, 74] |
| Qwen2.5-VL-7B (EOT) / saturation_1.3 | 20 | 85% [64, 95] | 50% [30, 70] |
| Qwen2.5-VL-7B (EOT) / sensor_noise_4 | 20 | 85% [64, 95] | 50% [30, 70] |
| Qwen2.5-VL-7B (EOT) / messenger_chain | 20 | 0% [0, 16] | 0% [0, 16] |

## qwen2_5_vl_7b/qwen_survival.json

| Setting | n | untargeted success | targeted success |
|---|---|---|---|
| Qwen2.5-VL-7B (white-box) / none | 40 | 100% [91, 100] | 95% [83, 99] |
| Qwen2.5-VL-7B (white-box) / jpeg_q95 | 40 | 32% [20, 48] | 20% [10, 35] |
| Qwen2.5-VL-7B (white-box) / jpeg_q75 | 40 | 2% [0, 13] | 0% [0, 9] |
| Qwen2.5-VL-7B (white-box) / jpeg_q50 | 40 | 0% [0, 9] | 0% [0, 9] |
| Qwen2.5-VL-7B (white-box) / downscale_50 | 40 | 5% [1, 17] | 0% [0, 9] |
| Qwen2.5-VL-7B (white-box) / screenshot_125 | 40 | 0% [0, 9] | 0% [0, 9] |
| Qwen2.5-VL-7B (white-box) / crop_90 | 40 | 0% [0, 9] | 0% [0, 9] |
| Qwen2.5-VL-7B (white-box) / blur_r1 | 40 | 8% [3, 20] | 0% [0, 9] |
| Qwen2.5-VL-7B (EOT) / none | 20 | 85% [64, 95] | 55% [34, 74] |
| Qwen2.5-VL-7B (EOT) / jpeg_q95 | 20 | 85% [64, 95] | 50% [30, 70] |
| Qwen2.5-VL-7B (EOT) / jpeg_q75 | 20 | 80% [58, 92] | 50% [30, 70] |
| Qwen2.5-VL-7B (EOT) / jpeg_q50 | 20 | 70% [48, 85] | 35% [18, 57] |
| Qwen2.5-VL-7B (EOT) / downscale_50 | 20 | 70% [48, 85] | 40% [22, 61] |
| Qwen2.5-VL-7B (EOT) / screenshot_125 | 20 | 50% [30, 70] | 40% [22, 61] |
| Qwen2.5-VL-7B (EOT) / crop_90 | 20 | 45% [26, 66] | 35% [18, 57] |
| Qwen2.5-VL-7B (EOT) / blur_r1 | 20 | 70% [48, 85] | 50% [30, 70] |
