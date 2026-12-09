"""Writes chat template test vectors: conversations, and the prompts Hugging Face's transformers
renders from them with each template in this directory.

deepseek-v4.1.jinja is DeepSeek-V4.1's chat_template.jinja, under DeepSeek's MIT licence in
third_party/deepseek/LICENSE.

Run with transformers installed: python generate.py <this directory>
"""

import json
import sys
from pathlib import Path

from transformers.utils.chat_template_utils import render_jinja_template

BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"

CONVERSATIONS = [
    [],
    [{"role": "user", "content": "Hello there"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"}],
    [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "And 3+3?"},
    ],
    [{"role": "user", "content": [{"type": "text", "text": "Look:"}, {"type": "text", "text": "two parts"}]}],
    [{"role": "user", "content": 'Unicode: 中文 ünï <think>quoted "x"\n  new line  '}],
    [
        {"role": "user", "content": "skip"},
        {"role": "user", "content": "Hello again"},
        {"role": "user", "content": "stop"},
        {"role": "user", "content": "never shown"},
    ],
    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": None}],
    [
        {"role": "system", "content": "a"},
        {"role": "user", "content": "b"},
        {"role": "assistant", "content": "c"},
        {"role": "user", "content": "d"},
        {"role": "assistant", "content": "e"},
    ],
]

here = Path(sys.argv[1])
cases = []
for template in sorted(here.glob("*.jinja")):
    source = template.read_text()
    for messages in CONVERSATIONS:
        for add_generation_prompt in (False, True):
            case = {"template": template.name, "messages": messages, "add_generation_prompt": add_generation_prompt}
            try:
                rendered = render_jinja_template(
                    conversations=[messages],
                    chat_template=source,
                    add_generation_prompt=add_generation_prompt,
                    bos_token=BOS,
                    eos_token=EOS,
                )
                case["prompt"] = rendered[0][0]
            except Exception as error:
                case["error"] = str(error)
            cases.append(case)
(here / "rendered.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n")
print(f"{len(cases)} cases, {sum('error' in c for c in cases)} raising")
