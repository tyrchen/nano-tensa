"""The numbers the tests compare with. They come from another program: transformers builds a tiny Qwen3 with random
weights, torch computes the loss and every gradient, on the CPU in 64 bits. Nothing is downloaded.

    python lessons/14/reference.py    writes reference.json
"""

import json
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parent
torch.manual_seed(14)
SIZES = dict(vocab_size=40, hidden_size=16, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
             intermediate_size=24, num_hidden_layers=2, max_position_embeddings=64)
config = Qwen3Config(**SIZES, tie_word_embeddings=True, rms_norm_eps=1e-6, attn_implementation="eager",
                     rope_parameters={"rope_type": "default", "rope_theta": 10_000.0})
model = Qwen3ForCausalLM(config).double().eval()

# Steps of 1/64 have short names, and 32 bits hold them exactly.
short = lambda x: torch.round(x * 64) / 64
with torch.no_grad():
    for name, p in model.named_parameters():
        p.copy_(short(torch.randn_like(p) * 0.3 + ("norm" in name)))

RANK, SCALE = 2, 1.5
thin = {}


class Beside(torch.nn.Module):
    """y = W x + scale * B (A x)"""

    def __init__(self, linear, name):
        super().__init__()
        self.linear = linear
        out, inner = linear.weight.shape
        self.a = torch.nn.Parameter(short(torch.randn(RANK, inner).double() * 0.4))
        self.b = torch.nn.Parameter(short(torch.randn(out, RANK).double() * 0.4))
        thin[f"{name}.lora_A.weight"], thin[f"{name}.lora_B.weight"] = self.a, self.b

    def forward(self, x):
        return self.linear(x) + SCALE * (x @ self.a.T) @ self.b.T


weights = {name: p.detach().flatten().tolist() for name, p in model.named_parameters()}
model.requires_grad_(False)
for i, layer in enumerate(model.model.layers):
    for place in ["q_proj", "v_proj"]:
        name = f"model.layers.{i}.self_attn.{place}"
        setattr(layer.self_attn, place, Beside(getattr(layer.self_attn, place), name))

# Two texts of different length; only what comes after the question counts.
texts = [{"tokens": torch.randint(1, 40, (9,)).tolist(), "asked": 5}, {"tokens": torch.randint(1, 40, (6,)).tolist(), "asked": 4}]


def loss():
    """Added up, not averaged. Each text on its own, so that nothing depends on how the space behind it is filled."""
    total = 0
    for text in texts:
        ids = torch.tensor([text["tokens"]])
        scores = model(ids[:, :-1]).logits[0].log_softmax(-1)
        for i in range(text["asked"] - 1, len(text["tokens"]) - 1):
            total = total - scores[i, text["tokens"][i + 1]]
    return total


before = {name: p.detach().flatten().tolist() for name, p in thin.items()}
value = loss()
value.backward()
grads = {name: p.grad.flatten().tolist() for name, p in thin.items()}
with torch.no_grad():
    for p in thin.values():
        p.zero_()
    without = loss()
numbers = lambda table: {name: [float(f"{x:.9g}") for x in row] for name, row in table.items()}
(HERE / "reference.json").write_text(json.dumps({
    "sizes": SIZES, "slowest": 10_000.0, "weights": weights, "rank": RANK, "scale": SCALE, "texts": texts,
    "thin": before, "loss": value.item(), "loss_without": without.item(),
    "grads": numbers(grads)}) + "\n")
print(value.item(), without.item(), torch.__version__)
