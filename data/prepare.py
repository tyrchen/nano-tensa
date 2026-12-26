#!/usr/bin/env python3
"""Download the Tang poems and turn them into train.txt, val.txt and vocab.txt.

    python3 data/prepare.py [local copy of the csv]

Only the standard library is used, and the same input always gives the same files.
"""
import collections, csv, hashlib, io, pathlib, re, sys, urllib.request

COMMIT = "4cfe49c06858e00d15f84d192fe5294295f79689"
URL = f"https://raw.githubusercontent.com/Werneror/Poetry/{COMMIT}/%E5%94%90.csv"
SHA256 = "ee090a07b837b68861015b0501bf4ee13c5293b25f540cbab25b4645b839e74c"
VOCAB = 4096  # including the end-of-poem mark, "\n"

raw = open(sys.argv[1], "rb").read() if len(sys.argv) > 1 else urllib.request.urlopen(URL).read()
assert hashlib.sha256(raw).hexdigest() == SHA256, "the csv is not the version we expect"
rows = [row["内容"] for row in csv.DictReader(io.StringIO(raw.decode("utf-8")))]

# 1. Keep the regular forms: 4 or 8 lines, every line 5 or every line 7 characters.
#    The source writes 囗 where a character has been lost; those poems go too.
poems = []
for text in rows:
    lines = [line for line in re.split("[，。？！；、：]", text.strip()) if line]
    regular = len(lines) in (4, 8) and {len(line) for line in lines} in ({5}, {7})
    if regular and all("\u4e00" <= c <= "\u9fff" and c != "囗" for c in "".join(lines)):
        poems.append(lines)
print(f"{len(rows)} poems in the csv, {len(poems)} in a regular form")

# 2. Drop repeats: a poem goes if half of its lines or more were already seen.
seen, unique = set(), []
for lines in poems:
    if sum(line in seen for line in lines) * 2 < len(lines):
        unique.append(lines)
    seen.update(lines)
print(f"{len(unique)} after dropping repeats")

# 3. The vocabulary is the most common characters; poems with a rarer one are dropped.
count = collections.Counter("".join("".join(lines) for lines in unique))
common = sorted(count, key=lambda c: (-count[c], c))[: VOCAB - 3]
vocab = set(common)
kept = [lines for lines in unique if vocab.issuperset("".join(lines))]
print(f"{len(kept)} after dropping poems with rare characters")

# 4. Hold out about 5% for validation. Those poems share no line with any other poem.
uses = collections.Counter(line for lines in unique for line in set(lines))
train, val = [], []
for lines in kept:
    text = "".join(line + "，。"[i % 2] for i, line in enumerate(lines))
    held_out = hashlib.sha256(text.encode()).digest()[0] < 13
    (val if held_out and all(uses[line] == 1 for line in lines) else train).append(text)
assert not set(train) & set(val)
print(f"{len(train)} for training ({sum(map(len, train))} characters), {len(val)} for validation")

here = pathlib.Path(__file__).parent
(here / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
(here / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
(here / "vocab.txt").write_text("，。" + "".join(common), encoding="utf-8")
