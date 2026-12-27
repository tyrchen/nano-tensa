"""The numbers the tests and the example compare with. They come from other programs, not from this engine:
transformers turns the rows and answers the question, on the CPU in FP32; the tokenizers library cuts and
glues the texts.

    python lessons/05/reference.py <model folder>    writes tiny_tokenizer.json and reference.json
"""

import json
import sys
from pathlib import Path

import tokenizers
import torch
import transformers
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

MODEL, HERE = sys.argv[1], Path(__file__).resolve().parent
torch.manual_seed(5)
real = AutoTokenizer.from_pretrained(MODEL)

# ---------- turning ----------

WIDTH, CHARS = 8, 4
config = Qwen3Config(hidden_size=2 * WIDTH, num_attention_heads=2, head_dim=WIDTH,
                     rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0})
turn = Qwen3RotaryEmbedding(config)
rows = torch.randint(-4, 5, (1, 2, CHARS, WIDTH)).float()
turned = []
for start in [0, 100]:
    cos, sin = turn(rows, torch.arange(start, start + CHARS)[None])
    y, _ = apply_rotary_pos_emb(rows, rows, cos, sin)
    turned.append({"start": start, "y": y.flatten().tolist()})
rotation = {"width": WIDTH, "chars": CHARS, "slowest": turn.config.rope_parameters["rope_theta"],
            "x": rows.flatten().tolist(), "turned": turned}

# ---------- a tokenizer with nine pairs, chosen by hand ----------

# The visible character for every byte, in the order in which real tokenizers number them.
seen = [*range(33, 127), *range(161, 173), *range(174, 256)]
order = seen + [b for b in range(256) if b not in seen]
visible = {b: chr(b) if b in seen else chr(256 + i - len(seen)) for i, b in enumerate(order)}
spell = lambda data: "".join(visible[b] for b in data)
PAIRS = [(b"b", b"c"), (b"a", b"b"), (b"bc", b"d"), (b"\xbd", b"\xa0"), (b"\xe4", b"\xbd\xa0"),
         (b"\xe4", b"\xbd"), (b"\xe5", b"\xa5"), (b"\n", b"\n"), (b"a", b"a")]
vocab = {visible[b]: i for i, b in enumerate(order)}
for a, b in PAIRS:
    vocab.setdefault(spell(a + b), len(vocab))
tiny = Tokenizer(models.BPE(vocab, [(spell(a), spell(b)) for a, b in PAIRS]))
rules = json.loads(real.backend_tokenizer.to_str())["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
tiny.normalizer = normalizers.NFC()
tiny.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(rules), "isolated"),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
])
tiny.decoder = decoders.ByteLevel()
marks = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
tiny.add_special_tokens([AddedToken(mark, normalized=False, special=True) for mark in marks])
(HERE / "tiny_tokenizer.json").write_text(tiny.to_str(pretty=False) + "\n", encoding="utf8")

ids = lambda text: tiny.encode(text, add_special_tokens=False).ids
glued = [{"text": t, "ids": ids(t)} for t in ["abc", "abcd", "aab", "aaa", "你", "好", "你好", "x"]]

# ---------- the chat form, as the model's own template writes it ----------

QUESTION = "“床前明月光”的下一句是什么？这首诗是谁写的？"
user = lambda text: {"role": "user", "content": text}
answer = lambda text: {"role": "assistant", "content": text}
chats = [
    ([user("abc")], False),
    ([user("你好")], True),
    ([user("你"), answer("好"), user("\n\na")], False),
]
form = lambda turns, think: real.apply_chat_template(
    turns, tokenize=False, add_generation_prompt=True, enable_thinking=think)
pages = [{"turns": [[t["role"], t["content"]] for t in turns], "think": think,
          "text": form(turns, think), "ids": ids(form(turns, think))} for turns, think in chats]

# ---------- the real model ----------

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").eval()
page = real(form([user(QUESTION)], False), add_special_tokens=False)["input_ids"]
with torch.no_grad():
    whole = model.generate(torch.tensor([page]), attention_mask=torch.ones(1, len(page), dtype=torch.long),
                           max_new_tokens=128, do_sample=False, temperature=None, top_p=None, top_k=None)
written = whole[0, len(page):].tolist()

versions = {"transformers": transformers.__version__, "torch": torch.__version__, "tokenizers": tokenizers.__version__}
parts = {"versions": versions, "rotation": rotation, "glued": glued, "pages": pages,
         "model": {"question": QUESTION, "page": page, "answer": written, "text": real.decode(written)}}
lines = [f' "{name}": {json.dumps(part, ensure_ascii=False)}' for name, part in parts.items()]
(HERE / "reference.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf8")
print(len(page), "tokens in,", len(written), "tokens out")
