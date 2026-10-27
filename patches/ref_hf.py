"""HF reference: hidden_states[L] (output of decoder layer L-1) at the last prompt token, Qwen3-VL-2B-Thinking fp32 CPU."""
import sys, json, glob, numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
snap = glob.glob('/home/host/.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Thinking/snapshots/*/')[0]
proc = AutoProcessor.from_pretrained(snap)
model = Qwen3VLForConditionalGeneration.from_pretrained(snap, dtype=torch.float32).eval()
layers = model.model.language_model.layers
LS = [12, 24]
cases = json.load(open(sys.argv[1]))
out = {}
for name, c in cases.items():
    if c.get("image"):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": c["text"]}]}]
        prefix = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = proc(text=[prefix], images=[Image.open(c["image"]).convert("RGB")], return_tensors="pt")
    else:
        msgs = [{"role": "user", "content": [{"type": "text", "text": c["text"]}]}]
        prefix = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = proc(text=[prefix], return_tensors="pt")
    store = {}
    hs = [layers[L - 1].register_forward_hook(lambda m, i, o, L=L: store.__setitem__(L, (o[0] if isinstance(o, (tuple, list)) else o)[0, -1].float().numpy())) for L in LS]
    with torch.no_grad():
        model.model(**enc)
    for h in hs: h.remove()
    out[name] = np.concatenate([store[L] for L in LS])
    print(name, "n_tokens", enc["input_ids"].shape[1], repr(prefix[-40:]))
np.savez(sys.argv[2], **out)
