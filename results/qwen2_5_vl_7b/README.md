# Qwen2.5-VL-7B (Experiment 13)

Run with `notebooks/qwen7b_kaggle.ipynb` on Kaggle (2x T4, model split over both GPUs with
`device_map="auto"`, fp16, loss scale 1024), commit 0e5da42. Total time 4.9 h:
clean 2.0 min, white-box 56.3 min, eval 20.2 min, EOT 172.6 min, EOT eval 32.0 min, free text 1.2 min.

The JSON and table files here were rebuilt from the run's Kaggle log (every number below was
printed by the run). The raw free-text answers and the adversarial images stayed on Kaggle.

- Clean accuracy (100 images, ranking 10 class names): 98%.
- White-box PGD, 4 images per class (40), up to 40 steps: untargeted succeeded on 40/40,
  targeted on 38/40 (images 32 and 82 hit the step limit).
- EOT, 2 images per class (20), 20 steps, K = 4, same 8 transforms as Experiment 4: the
  all-transforms check passed on 9/20 untargeted and 5/20 targeted images.

Files: `qwen_survival.json` / `qwen_table.md` (seen transforms), `qwen_heldout.json` /
`qwen_heldout_table.md` (unseen transforms), `qwen_free_answer.json` (free-text answers).
