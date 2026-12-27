"""What torch says about the small part, on the CPU in FP32: the loss, every gradient, and the folded folder.
Run `tune -- check` first; it writes the small part, two texts and the folded model to out/tune.

    python examples/tune/reference.py <model folder>    then run `tune -- check` again
"""

import json
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

HERE = "out/tune/check"
small = load_file(f"{HERE}-FP32")
texts = json.load(open(f"{HERE}-texts.json"))
scale = small.pop("scale").item()
small = {name: x.requires_grad_() for name, x in small.items()}


def losses(model):
    """Added up over the answers, and the likeliest token at every place."""
    total, choices = 0, []
    for text in texts:
        scores = model(torch.tensor([text["tokens"][:-1]])).logits[0]
        choices += scores.argmax(-1).tolist()
        here = slice(text["asked"] - 1, None)
        total = total + torch.nn.functional.cross_entropy(scores[here], torch.tensor(text["tokens"][text["asked"]:]), reduction="sum")
    return total, choices


def load(folder):
    return AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager").eval()


model = load(sys.argv[1])
model.requires_grad_(False)
for name, module in model.named_modules():
    if f"{name}.lora_A.weight" in small:
        a, b = small[f"{name}.lora_A.weight"], small[f"{name}.lora_B.weight"]
        module.register_forward_hook(lambda _, x, y, a=a, b=b: y + scale * (x[0] @ a.T) @ b.T)
loss, choices = losses(model)
loss.backward()
save_file({name: x.grad.contiguous() for name, x in small.items()}, f"{HERE}-grads.safetensors")
del model
with torch.no_grad():
    folded, folded_choices = losses(load(f"{HERE}-folded"))
same = sum(a == b for a, b in zip(choices, folded_choices))
answer = {"loss": loss.item(), "folded_loss": folded.item(), "folded_same": same, "places": len(choices), "torch": torch.__version__}
json.dump(answer, open(f"{HERE}-torch.json", "w"))
print(answer)
