"""The two models under test, both exposed as 10-way classifiers over CLASSES.

- ClipClassifier: zero-shot CLIP, differentiable in pixel space (used to craft attacks).
- VlmClassifier: SmolVLM asked "What is the main object?"; each class name is scored by
  the log-likelihood the model assigns to it as the answer. No text parsing needed.
"""
import numpy as np
import torch
import torch.nn.functional as F
import open_clip
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

from config import CLIP_MODEL, SMALL_VLM, CLASSES, DEVICE, DTYPE

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
TEMPLATES = ["a photo of a {}.", "a blurry photo of a {}.", "a close-up photo of a {}.",
             "a photo of the {}.", "a bright photo of a {}."]


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float in [0, 1]."""
    return torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """(N, 3, H, W) float in [0, 1] -> (N, H, W, 3) uint8 (rounded, like saving a PNG)."""
    return (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


class ClipClassifier:
    name = "CLIP ViT-B/32"

    def __init__(self):
        self.model, _, _ = open_clip.create_model_and_transforms(*CLIP_MODEL)
        self.model.eval().to(DEVICE)
        for p in self.model.parameters():
            p.requires_grad_(False)
        tok = open_clip.get_tokenizer(CLIP_MODEL[0])
        with torch.no_grad():
            emb = torch.stack([
                F.normalize(self.model.encode_text(
                    tok([t.format(c) for t in TEMPLATES]).to(DEVICE)), dim=-1).mean(0)
                for c in CLASSES])
        self.text_emb = F.normalize(emb, dim=-1)
        self.scale = self.model.logit_scale.exp().item()

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, 3, 224, 224) in [0, 1]; differentiable. Returned on x's device (CPU labels work on GPU)."""
        dev = x.device
        x = (x.to(DEVICE) - CLIP_MEAN.to(DEVICE)) / CLIP_STD.to(DEVICE)
        img = F.normalize(self.model.encode_image(x), dim=-1)
        return (self.scale * img @ self.text_emb.T).to(dev)

    @torch.no_grad()
    def predict(self, images: np.ndarray, batch: int = 50) -> np.ndarray:
        return np.concatenate([self.logits(to_tensor(images[i:i + batch])).argmax(1).cpu().numpy()
                               for i in range(0, len(images), batch)])


class VlmClassifier:
    name = "SmolVLM-256M"
    QUESTION = "What is the main object in this image? Answer with just its name."

    def __init__(self, model_id: str = SMALL_VLM):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "right"
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=DTYPE)
        self.model.eval().to(DEVICE)
        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": self.QUESTION}]}]
        self.prompt = self.processor.apply_chat_template(msgs, add_generation_prompt=True)
        self.answers = [" " + c for c in CLASSES]
        self.answer_ids = self.processor.tokenizer(self.answers, add_special_tokens=False,
                                                   padding=True, return_tensors="pt").to(DEVICE)

    @torch.no_grad()
    def scores(self, img: Image.Image) -> np.ndarray:
        """Summed log-probability of each class name as the answer, shape (len(CLASSES),)."""
        prompt = self.processor(text=[self.prompt], images=[[img]], return_tensors="pt",
                                do_image_splitting=False).to(DEVICE)
        return self._answer_scores(prompt).cpu().numpy()

    def diff_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Differentiable version for ONE image x: (1, 3, 224, 224) in [0, 1] -> (10,) scores."""
        return self._answer_scores(self.diff_inputs(x))

    def diff_inputs(self, x: torch.Tensor) -> dict:
        """Model inputs (prompt + image) for ONE image x, differentiable in x.
        Rebuilds the processor's steps in torch: resize to 512 (bicubic instead of Lanczos),
        then normalise with mean = std = 0.5."""
        if not hasattr(self, "_prompt_ids"):
            dummy = Image.new("RGB", (x.shape[-1], x.shape[-2]))
            p = self.processor(text=[self.prompt], images=[[dummy]], return_tensors="pt",
                               do_image_splitting=False)
            self._prompt_ids = p["input_ids"].to(DEVICE)
            self._pix_mask = p["pixel_attention_mask"].to(DEVICE)
            self._pix_size = p["pixel_values"].shape[-2:]
        px = F.interpolate(x.to(DEVICE), size=tuple(self._pix_size), mode="bicubic",
                           align_corners=False, antialias=True).clamp(0, 1)
        px = ((px - 0.5) / 0.5).to(DTYPE).unsqueeze(1)              # (1, 1, 3, H, W)
        return {"input_ids": self._prompt_ids,
                "attention_mask": torch.ones_like(self._prompt_ids),
                "pixel_values": px, "pixel_attention_mask": self._pix_mask}

    def _answer_scores(self, prompt) -> torch.Tensor:
        # Encode image + question once, then score all answers from the cached state.
        n = len(self.answers)
        out = self.model(**prompt, use_cache=True)
        first = out.logits[0, -1].float().log_softmax(-1)          # predicts answer token 1
        cache = out.past_key_values
        cache.batch_repeat_interleave(n)
        cand = self.answer_ids
        mask = torch.cat([torch.ones(n, prompt["input_ids"].shape[1], dtype=torch.long,
                                     device=DEVICE), cand["attention_mask"]], dim=1)
        rest = self.model(input_ids=cand["input_ids"], attention_mask=mask,
                          past_key_values=cache).logits.float().log_softmax(-1)
        ids, amask = cand["input_ids"], cand["attention_mask"]
        scores = first[ids[:, 0]].clone()
        for t in range(1, ids.shape[1]):                          # answer tokens 2..L
            scores = scores + rest[:, t - 1].gather(1, ids[:, t:t + 1]).squeeze(1) * amask[:, t]
        return scores

    def predict(self, images: np.ndarray) -> np.ndarray:
        return np.array([self.scores(Image.fromarray(im)).argmax() for im in images])

    @torch.no_grad()
    def answer(self, img: Image.Image, max_new_tokens: int = 24) -> str:
        """The model's own free-text answer (greedy decoding), same prompt and preprocessing."""
        inputs = self.processor(text=[self.prompt], images=[[img]], return_tensors="pt",
                                do_image_splitting=False).to(DEVICE)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.decode(out[0, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()
