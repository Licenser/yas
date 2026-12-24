"""Writes chat template test vectors: conversations, and the prompts Hugging Face's transformers
renders from them with each template in this directory and the one above.

deepseek-v4.1.jinja is DeepSeek-V4.1's chat_template.jinja, under DeepSeek's MIT licence in
third_party/deepseek/LICENSE. qwen4.jinja above is the one yas ships.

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

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Reads a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "limit": {"type": "integer", "default": 10}},
                "required": ["path"],
            },
        },
    },
    {"type": "function", "function": {"name": "list", "parameters": {"type": "object", "properties": {}}}},
]


def call(id, name, arguments):
    """A tool call as OpenAI writes it, its arguments a JSON text."""
    return {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


CONVERSATIONS_WITH_TOOLS = [
    [{"role": "user", "content": "Hello there"}],
    [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Read both"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Two files.",
            "tool_calls": [
                call("a", "read_file", {"path": "x <b>.txt", "limit": 3}),
                call("b", "read_file", {"path": "5", "deep": {"z": [1, None], "a": True}}),
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "second"},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "first"}]},
    ],
    [
        {"role": "user", "content": "What is there?"},
        {"role": "assistant", "content": "I look.", "tool_calls": [call("a", "list", {})]},
        {"role": "tool", "tool_call_id": "a", "content": ""},
        {"role": "assistant", "content": "Nothing."},
    ],
]


def as_templates_read(messages):
    """The messages with their calls' arguments as dicts, which chat templates ask for."""
    messages = json.loads(json.dumps(messages))
    for message in messages:
        for made in message.get("tool_calls", []):
            made["function"]["arguments"] = json.loads(made["function"]["arguments"])
    return messages


here = Path(sys.argv[1])
cases = []
for template in sorted(here.glob("*.jinja")) + sorted(here.resolve().parent.glob("*.jinja")):
    source = template.read_text()
    conversations = [(messages, None) for messages in CONVERSATIONS]
    conversations += [(messages, TOOLS) for messages in CONVERSATIONS_WITH_TOOLS]
    for messages, tools in conversations:
        for add_generation_prompt in (False, True):
            case = {"template": template.name, "messages": messages, "add_generation_prompt": add_generation_prompt}
            if tools:
                case["tools"] = tools
            try:
                rendered = render_jinja_template(
                    conversations=[as_templates_read(messages)],
                    tools=tools,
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
