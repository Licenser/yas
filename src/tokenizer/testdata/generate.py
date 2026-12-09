"""Writes tokenizer test vectors: a small vocabulary in GGUF's form, and how Hugging Face's
tokenizers encodes and decodes texts with it under DeepSeek-V4.1's pre-tokenizer and decoder.

The vocabulary is trained without pre-tokenization, so its merges cross the pre-tokenizer's
boundaries, and a pre-tokenizer that splits differently encodes differently.

Run with tokenizers installed: python generate.py <DeepSeek-V4.1 tokenizer.json> <output file>
"""

import json
import sys

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

deepseek = json.load(open(sys.argv[1]))

FRONT = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>"]
CONTROL = ["<｜User｜>", "<｜Assistant｜>"]
USER_DEFINED = ["<think>", "</think>", "｜DSML｜"]

TEXTS = [
    "1234567 and 3.14159, 2026年12月9日 ١٢٣٤٥ ½ ①②③④ 99999",
    "中文分词测试，日本語のテキスト、カタカナとひらがな。龥龦 가나다라 abc中文def",
    "#include <stdio.h> .method @user -flag _private \\n x.y.z",
    " hello world, café naïve é Straße ΑΒΓ Привет мир",
    "!!! ...\n $$$ 😀😀 → «quoted» (parens) [brackets] {braces}",
    "line one\n\nline two  \r\n\tindented    spaced   \n",
    "a   b c　d e\u0085f​g\u000bh\u000ci",
    "👨‍👩‍👧 🇩🇪 🏳️‍🌈 ok",
    'fn main() {\n    println!("{}", x + 1);\n}\n',
    "The quick brown fox jumps over the lazy dog. THE QUICK BROWN FOX! 12:30pm, $4.99",
]
CASES = TEXTS + [
    "".join(FRONT[:1]) + "<｜User｜>hi there<｜Assistant｜><think>let me see</think>Hello 42!" + FRONT[1],
    "</think>\n\n｜DSML｜call<think>",
    "",
    " ",
    "  leading and trailing  ",
]

trainer = trainers.BpeTrainer(
    vocab_size=1500,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False,
)
learner = Tokenizer(models.BPE())
learner.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
learner.train_from_iterator([t for text in TEXTS for t in text.splitlines(keepends=True)] * 3, trainer)
trained = json.loads(learner.to_str())["model"]
merges = [m if isinstance(m, str) else " ".join(m) for m in trained["merges"]]
learned = sorted(trained["vocab"], key=trained["vocab"].get)

tokens = FRONT + learned + CONTROL + USER_DEFINED
types = [3] * len(FRONT) + [1] * len(learned) + [3] * len(CONTROL) + [4] * len(USER_DEFINED)

reference = Tokenizer(models.BPE({t: i for i, t in enumerate(tokens)}, [tuple(m.split(" ")) for m in merges]))
reference = Tokenizer.from_str(json.dumps({
    **json.loads(reference.to_str()),
    "pre_tokenizer": deepseek["pre_tokenizer"],
    "decoder": deepseek["decoder"],
}))
reference.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in FRONT + CONTROL])
reference.add_tokens([AddedToken(t, special=False, normalized=False) for t in USER_DEFINED])
for i, t in enumerate(tokens):
    assert reference.token_to_id(t) == i, t

cases = []
for text in CASES:
    ids = reference.encode(text, add_special_tokens=False).ids
    cases.append({"text": text, "ids": ids, "decoded": reference.decode(ids, skip_special_tokens=True)})

json.dump({"tokens": tokens, "types": types, "merges": merges, "cases": cases}, open(sys.argv[2], "w"), ensure_ascii=False)
print(f"{len(tokens)} tokens, {len(merges)} merges, {len(cases)} cases")
