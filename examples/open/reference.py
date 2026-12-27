"""The independent answer: transformers on the CPU in FP32."""
import json, resource, sys, time
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

M, VAL, OUT = sys.argv[1:4]
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, attn_implementation="eager").eval()
u = lambda s: {"role": "user", "content": s}
a = lambda s: {"role": "assistant", "content": s}
chats = [
    ("intro", [u("你好，请用一句话介绍你自己。")], False),
    ("poem", [u("“床前明月光”的下一句是什么？这首诗是谁写的？")], False),
    ("code", [u("Write a Python function that reverses a string, and explain it.")], False),
    ("rare", [u("「龘」字怎么读？😀 1234.5 + 6 = ?\n\n  请解释。")], False),
    ("think", [u("9.11 和 9.9 哪个大？")], True),
    ("turns", [u("我叫小明，我喜欢爬山。"), a("你好，小明！爬山是很好的运动。"), u("我叫什么名字？我喜欢什么？")], False),
]
poems = "\n".join(open(VAL, encoding="utf8").read().splitlines()[:12])
cases = [(n, t, th, tok.apply_chat_template(t, tokenize=False, add_generation_prompt=True, enable_thinking=th)) for n, t, th in chats]
cases.append(("long", None, False, poems))
keep = {}
def hook(name):
    def f(mod, args, out):
        if keep is not None and name not in keep:
            keep[name] = (out[0] if isinstance(out, tuple) else out)[0].detach().clone().contiguous()
    return f
model.model.embed_tokens.register_forward_hook(hook("embed"))
for i, l in enumerate(model.model.layers):
    l.register_forward_hook(hook(f"layer.{i}"))
model.model.norm.register_forward_hook(hook("norm"))
report = []
for name, turns, think, text in cases:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    keep.clear()
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0]
    parts = dict(keep); parts["logits"] = logits[-8:].clone().contiguous()
    save_file(parts, f"{OUT}/{name}.safetensors")
    t = time.time()
    with torch.no_grad():
        full = model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
            max_new_tokens=128, do_sample=False, temperature=None, top_p=None, top_k=None, output_logits=True, return_dict_in_generate=True)
    new = full.sequences[0, len(ids):].tolist()
    gaps = []
    for l in full.logits:
        two = l[0].topk(2).values
        gaps.append((two[0] - two[1]).item())
    turns_ = None if turns is None else [[m["role"], m["content"]] for m in turns]
    report.append({"name": name, "turns": turns_, "think": think, "text": text, "ids": ids, "greedy": new, "gaps": gaps, "answer": tok.decode(new)})
    print(name, len(ids), len(new), f"{time.time()-t:.1f}s min gap {min(gaps):.4f}", repr(tok.decode(new))[:160], flush=True)
json.dump(report, open(OUT + "/cases.json", "w"), ensure_ascii=False)
print("peak GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
