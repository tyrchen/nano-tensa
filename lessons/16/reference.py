"""The numbers the tests compare with. They come from other programs, not from this engine: transformers computes a tiny
model of the ERNIE 4.5 family on the CPU, and the tokenizers library cuts texts.

    python lessons/16/reference.py    writes reference.json and tiny_tokenizer.json
"""

import json
from pathlib import Path

import tokenizers
import torch
import transformers
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers
from transformers import Ernie4_5Config, Ernie4_5ForCausalLM

HERE = Path(__file__).resolve().parent

# ---------- a tokenizer that starts from characters ----------

MARKS = ["<unk>", "<s>", "</s>"]
DIGITS = [str(n) for n in range(10)]
LETTERS = list("abcdeinsrtuUA:hello你好明天吗\n") + ["▁"]
vocab = {}
for word in MARKS + DIGITS + [f"<0x{b:02X}>" for b in range(256)] + LETTERS:
    vocab.setdefault(word, len(vocab))
MERGES = [("▁", "▁"), ("你", "好"), ("明", "天"), ("s", "e"), ("se", "r"), ("U", "ser"), ("s", "t"), ("l", "l"),
          ("ll", "o"), ("h", "e"), ("he", "llo"), (":", "▁"), ("▁", "▁▁"), ("好", "\n"), ("\n", "A"), ("1", "2"),
          ("你好", "吗")]
for a, b in MERGES:
    vocab.setdefault(a + b, len(vocab))
tiny = Tokenizer(models.BPE(vocab, MERGES, unk_token="<unk>", fuse_unk=True, byte_fallback=True))
tiny.normalizer = normalizers.Sequence([normalizers.Replace(" ", "▁")])
tiny.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
special = MARKS + ["<|begin_of_sentence|>", "<|end_of_sentence|>"]
tiny.add_special_tokens([AddedToken(mark, normalized=False, special=True) for mark in special])
tiny.add_tokens([AddedToken(digit, normalized=False, special=False) for digit in DIGITS])
(HERE / "tiny_tokenizer.json").write_text(tiny.to_str(pretty=False) + "\n", encoding="utf8")
TEXTS = ["", "你好", "hello  hello", "User: 你好\nAssistant: ", "121 你好12好", "明天吗?😀", "   ", "a   你好吗\n\nA", "é▁é"]
texts = [{"text": text, "ids": tiny.encode(text, add_special_tokens=False).ids} for text in TEXTS]

# The page of the family: chat_template.jinja of baidu/ERNIE-4.5-0.3B-PT, written out.
TEMPLATE = """{{- '<|begin_of_sentence|>' -}}
{%- for message in messages -%}
    {%- if message["role"] == "user" -%}
        {{- "User: " + message["content"] + "\n" -}}
    {%- elif message["role"] == "assistant" -%}
        {{- "Assistant: " + message["content"] + '<|end_of_sentence|>' -}}
    {%- elif message["role"] == "system" -%}
        {{- message["content"] + "\n" -}}
    {%- endif -%}
{%- endfor -%}
{{- "Assistant: " -}}"""
fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tiny)
TURNS = [[["user", "你好"]], [["system", "hello"], ["user", "明天"], ["assistant", "你好12"], ["user", "a  b"]]]
pages = []
for turns in TURNS:
    messages = [{"role": who, "content": said} for who, said in turns]
    text = fast.apply_chat_template(messages, chat_template=TEMPLATE, tokenize=False)
    pages.append({"turns": turns, "ids": tiny.encode(text, add_special_tokens=False).ids})

# ---------- a tiny model ----------

SIZES = dict(vocab_size=64, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=12,
             intermediate_size=64, num_hidden_layers=2, max_position_embeddings=64)
config = Ernie4_5Config(**SIZES, rms_norm_eps=1e-3, use_bias=False, tie_word_embeddings=True, hidden_act="silu",
                        rope_parameters={"rope_type": "default", "rope_theta": 5000.0}, attn_implementation="eager")
model = Ernie4_5ForCausalLM(config).double()
# Both sides work out the weights: number i of all of them is a fixed fraction, no file needed.
at = 0
with torch.no_grad():
    for name, weight in model.named_parameters():
        n = torch.arange(at, at + weight.numel(), dtype=torch.int64)
        numbers = ((n * 2654435761) % 2**32).double() / 2**32 - 0.5
        numbers = 1 + numbers if "norm" in name else numbers * (0.05 if "embed" in name else 0.4)
        weight.copy_(numbers.float().double().reshape(weight.shape))
        at += weight.numel()
order = [name for name, _ in model.named_parameters()]
ids = [(7 * i * i + 3) % 64 for i in range(20)]
scores = model(torch.tensor([ids])).logits[0]
loss = torch.nn.functional.cross_entropy(scores[:-1], torch.tensor(ids[1:]), reduction="sum")
loss.backward()
gradient = {name: weight.grad.flatten()[:8].tolist() for name, weight in model.named_parameters()}

out = {"versions": {"transformers": transformers.__version__, "torch": torch.__version__, "tokenizers": tokenizers.__version__},
       "texts": texts, "pages": pages,
       "config": {**SIZES, "model_type": "ernie4_5", "rms_norm_eps": 1e-3, "rope_theta": 5000.0, "rope_scaling": None,
                  "use_bias": False, "tie_word_embeddings": True, "hidden_act": "silu"},
       "order": order, "ids": ids, "last_scores": scores[-1].tolist(), "loss": loss.item(), "gradient_starts": gradient}
(HERE / "reference.json").write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf8")
print(texts, pages, loss.item(), scores[-1][:5], order[:12])
