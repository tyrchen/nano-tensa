"""One training step by torch on the CPU in FP32: the loss, every gradient, the loss after AdamW."""
import json, sys
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

M, OUT = sys.argv[1:3]
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, attn_implementation="eager")
ask = tok.apply_chat_template([{"role": "user", "content": "“床前明月光”的下一句是什么？"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ask, answer = tok(ask)["input_ids"], tok("疑是地上霜。" + tok.eos_token)["input_ids"]
ids = torch.tensor([ask + answer])
labels = ids.clone(); labels[0, :len(ask)] = -100
def loss():
    logits = model(ids[:, :-1]).logits[0]
    return torch.nn.functional.cross_entropy(logits, labels[0, 1:], ignore_index=-100)
opt = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)
before = loss(); before.backward()
save_file({n: p.grad.contiguous() for n, p in model.named_parameters()}, OUT + "/grads.safetensors")
losses = [before.item()]
for _ in range(5):
    opt.step(); opt.zero_grad()
    l = loss(); losses.append(l.item()); l.backward()
json.dump({"ask": ask, "answer": answer, "losses": losses}, open(OUT + "/step.json", "w"))
print(len(ask), len(answer), losses)
