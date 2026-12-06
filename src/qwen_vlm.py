"""Qwen2.5-VL-3B as a 10-way classifier, with the same interface as models.VlmClassifier
(scores / diff_scores / predict / answer), so the SmolVLM attack and evaluation code runs on it
unchanged. GPU only (Colab / Kaggle T4: about 8 GB in fp16).

Each class name is scored by the summed log-likelihood the model gives it as the answer.
diff_scores rebuilds Qwen's image preprocessing in torch (normalise with the CLIP mean/std,
duplicate the frame for the temporal patch, cut into 14x14 patches in Qwen's 2x2-merge order),
so gradients flow from the answer back to the pixels. `run_qwen.py check` verifies that this
matches the real processor.
Set QWEN_DTYPE=fp32 / bf16 to change precision (default fp16).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

from config import GPU_VLMS, CLASSES, DEVICE

QWEN = os.environ.get("QWEN_MODEL", GPU_VLMS[0])     # e.g. Qwen/Qwen2.5-VL-7B-Instruct
QWEN_DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16,
              "fp32": torch.float32}[os.environ.get("QWEN_DTYPE", "fp16")]


class QwenClassifier:
    name = QWEN.split("/")[-1].replace("-Instruct", "")
    QUESTION = "What is the main object in this image? Answer with just its name."

    def __init__(self, model_id: str = QWEN):
        self.processor = AutoProcessor.from_pretrained(model_id)
        if torch.cuda.device_count() > 1 and "7B" in model_id:     # split a 7B model over two T4s
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=QWEN_DTYPE, device_map="auto")
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=QWEN_DTYPE)
            self.model.to(DEVICE)
        for p in self.model.parameters():
            p.requires_grad_(False)
        # Gradients for 10 answers x 3B parameters do not fit a 15 GB T4: recompute each layer in
        # the backward pass instead of storing it. HF only checkpoints in train mode, which changes
        # nothing else here (Qwen's dropout is 0); generation switches to eval mode.
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()
        ip = self.processor.image_processor
        self.patch, self.merge, self.tps = ip.patch_size, ip.merge_size, ip.temporal_patch_size
        self.mean = torch.tensor(ip.image_mean).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std).view(1, 3, 1, 1)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.QUESTION}]}]
        self.prompt = self.processor.apply_chat_template(msgs, add_generation_prompt=True)
        tok = self.processor.tokenizer
        # Qwen answers like "Fish." - score the capitalised name, no leading space
        self.answers = [tok(c[0].upper() + c[1:], add_special_tokens=False).input_ids for c in CLASSES]
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        self._prompts = {}

    # ---- inputs ----
    def _prompt(self, h, w):
        """Prompt ids and image grid for an h x w image (the number of image tokens depends on size)."""
        if (h, w) not in self._prompts:
            p = self.processor(text=[self.prompt], images=[Image.new("RGB", (w, h))], return_tensors="pt")
            self._prompts[(h, w)] = (p["input_ids"], p["image_grid_thw"])
        return self._prompts[(h, w)]

    def real_inputs(self, img: Image.Image):
        p = self.processor(text=[self.prompt], images=[img], return_tensors="pt")
        return p["input_ids"], p["pixel_values"], p["image_grid_thw"]

    def diff_inputs(self, x: torch.Tensor):
        """x: (1, 3, H, W) in [0, 1] -> (input_ids, pixel_values, grid), differentiable in x."""
        ids, grid = self._prompt(*x.shape[-2:])
        gh, gw, P, m, t = int(grid[0, 1]), int(grid[0, 2]), self.patch, self.merge, self.tps
        if (gh * P, gw * P) != tuple(x.shape[-2:]):
            x = F.interpolate(x, size=(gh * P, gw * P), mode="bicubic", align_corners=False,
                              antialias=True).clamp(0, 1)
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        p = x.repeat(t, 1, 1, 1)                                         # (t, 3, H, W)
        p = p.reshape(1, t, 3, gh // m, m, P, gw // m, m, P)
        p = p.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh * gw, 3 * t * P * P)
        return ids, p, grid

    # ---- scoring ----
    def _scores(self, ids, pv, grid) -> torch.Tensor:
        n, L = len(self.answers), ids.shape[1]
        A = max(len(a) for a in self.answers)
        full = torch.full((n, L + A), self.pad_id, dtype=torch.long)
        mask = torch.zeros_like(full)
        for k, a in enumerate(self.answers):
            full[k, :L], full[k, L:L + len(a)], mask[k, :L + len(a)] = ids[0], torch.tensor(a), 1
        out = self.model(input_ids=full.to(DEVICE), attention_mask=mask.to(DEVICE),
                         pixel_values=pv.to(DEVICE, QWEN_DTYPE).repeat(n, 1),
                         image_grid_thw=grid.repeat(n, 1).to(DEVICE),
                         logits_to_keep=A + 1)             # only positions L-1 .. L+A-1
        lp = out.logits[:, :A].float().log_softmax(-1)
        return torch.stack([lp[k, torch.arange(len(a)), torch.tensor(a, device=lp.device)].sum()
                            for k, a in enumerate(self.answers)]).cpu()

    @torch.no_grad()
    def scores(self, img: Image.Image) -> np.ndarray:
        return self._scores(*self.real_inputs(img)).numpy()

    def diff_scores(self, x: torch.Tensor) -> torch.Tensor:
        """(1, 3, H, W) in [0, 1] -> (10,) scores on the CPU (so attack code can stay device-agnostic)."""
        return self._scores(*self.diff_inputs(x))

    # ---- free-text target (attack_text.py) ----
    def answer_ids(self, c: int) -> torch.Tensor:
        """The exact answer Qwen gives when it names class c: "Golf ball" + <|im_end|> (no full stop)."""
        end = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        return torch.tensor(self.answers[c] + [end])

    def answer_logits(self, x: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits for the answer tokens tgt, shape (len(tgt), vocab), on the CPU."""
        ids, pv, grid = self.diff_inputs(x)
        full = torch.cat([ids, tgt.unsqueeze(0)], dim=1).to(DEVICE)
        out = self.model(input_ids=full, attention_mask=torch.ones_like(full),
                         pixel_values=pv.to(DEVICE, QWEN_DTYPE), image_grid_thw=grid.to(DEVICE),
                         logits_to_keep=len(tgt) + 1)      # positions L-1 .. L+len(tgt)-1
        return out.logits[0, :len(tgt)].float().cpu()

    def predict(self, images: np.ndarray) -> np.ndarray:
        return np.array([self.scores(Image.fromarray(im)).argmax() for im in images])

    @torch.no_grad()
    def answer(self, img: Image.Image, max_new_tokens: int = 24) -> str:
        inputs = self.processor(text=[self.prompt], images=[img], return_tensors="pt").to(DEVICE)
        self.model.eval()
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        self.model.train()
        return self.processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
