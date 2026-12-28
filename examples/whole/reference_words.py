"""How the model's own library cuts texts: pieces of the files named, and odd characters thrown together.

    python examples/whole/reference_words.py <model folder> <answers.json> <text files...>
"""

import json
import random
import sys

from transformers import AutoTokenizer

folder, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
tok = AutoTokenizer.from_pretrained(folder)
random.seed(16)
texts = []
for name in files:
    whole = open(name, encoding="utf8").read()
    for _ in range(400):
        start = random.randrange(max(1, len(whole) - 300))
        texts.append(whole[start : start + random.randrange(1, 300)])
odd = list(" \n\t▁0123456789a1é😀🏞️漢字𠀀\u200d\u0301<>/s|<0x0A>")
odd += ["  ", "   ", "\r\n", "12.5", "User: ", "。", "ﬁ", "①"]
texts += ["".join(random.choices(odd, k=random.randrange(1, 30))) for _ in range(2000)]
# Our engine never takes what somebody types for a mark of the model, and the library does: such texts are left out.
marks = [mark for mark in tok.get_added_vocab() if not mark.isdigit()]
texts = [text for text in texts if not any(mark in text for mark in marks)]
answers = [{"text": text, "ids": tok.encode(text, add_special_tokens=False)} for text in texts]
json.dump(answers, open(out, "w", encoding="utf8"), ensure_ascii=False)
print(len(answers))
