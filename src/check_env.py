"""Sanity check: load CLIP and a small VLM, run one image through each."""
import time
import torch
import open_clip
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

from config import CLIP_MODEL, SMALL_VLM, DEVICE, DTYPE, set_seed

set_seed()
print(f"torch {torch.__version__} | device: {DEVICE}")

# A plain synthetic image: red square on white
img = Image.new("RGB", (224, 224), "white")
img.paste((220, 30, 30), (60, 60, 164, 164))

# 1. CLIP zero-shot
t = time.time()
model, _, preprocess = open_clip.create_model_and_transforms(*CLIP_MODEL)
tokenizer = open_clip.get_tokenizer(CLIP_MODEL[0])
model.eval().to(DEVICE)
labels = ["a red square", "a blue circle", "a dog"]
with torch.no_grad():
    im = model.encode_image(preprocess(img).unsqueeze(0).to(DEVICE))
    tx = model.encode_text(tokenizer(labels).to(DEVICE))
    probs = (100 * torch.nn.functional.normalize(im, dim=-1)
             @ torch.nn.functional.normalize(tx, dim=-1).T).softmax(-1)[0]
print(f"CLIP ({time.time() - t:.1f}s):", {l: round(p.item(), 3) for l, p in zip(labels, probs)})

# 2. Small VLM generation
t = time.time()
processor = AutoProcessor.from_pretrained(SMALL_VLM)
vlm = AutoModelForImageTextToText.from_pretrained(SMALL_VLM, dtype=DTYPE).to(DEVICE).eval()
messages = [{"role": "user", "content": [{"type": "image"},
            {"type": "text", "text": "What shape and colour is in this image?"}]}]
prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
inputs = processor(text=prompt, images=[img], return_tensors="pt").to(DEVICE)
with torch.no_grad():
    out = vlm.generate(**inputs, max_new_tokens=30, do_sample=False)
answer = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
print(f"VLM ({time.time() - t:.1f}s):", answer.strip())
print("Environment OK")
