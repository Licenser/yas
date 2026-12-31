"""Writes chat template test vectors: conversations, and the prompts Hugging Face's transformers
renders from them with each template in this directory and the one above.

deepseek-v4.1.jinja is DeepSeek-V4.1's chat_template.jinja, under DeepSeek's MIT licence in
third_party/deepseek/LICENSE. qwen4.jinja and mistral5.jinja above are those yas ships; what the latter should
render is also written by Mistral's own encoder, mistral-common, with the tekken.json of a Mistral 5 model.

Run with transformers and mistral-common installed: python generate.py <this directory> <tekken.json>
"""

import json
import re
import sys
from pathlib import Path

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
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


# Turns of several messages, and results in another order than their calls.
MISTRAL_CONVERSATIONS = [
    [
        {"role": "system", "content": "Be brief."},
        {"role": "system", "content": [{"type": "text", "text": "Be "}, {"type": "text", "text": "kind."}]},
        {"role": "user", "content": "One"},
        {"role": "user", "content": [{"type": "text", "text": "Two"}, {"type": "text", "text": " parts"}]},
        {"role": "assistant", "content": "First  "},
        {"role": "assistant", "content": "second  "},
        {"role": "user", "content": "On"},
        {"role": "system", "content": "Now be long."},
        {"role": "user", "content": "And on"},
    ],
    [
        {"role": "user", "content": "Read three"},
        {"role": "assistant", "content": "I look. ", "reasoning_content": "Hm."},
        {
            "role": "assistant",
            "content": "Now ",
            "reasoning_content": "Three files.",
            "tool_calls": [
                call("c", "read_file", {"path": "ü.txt"}),
                call("a", "read_file", {"path": "1"}),
                call("b", "list", {}),
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "of a"},
        {"role": "tool", "tool_call_id": "b", "content": "of b"},
        {"role": "tool", "tool_call_id": "c", "content": "of c"},
        {"role": "assistant", "content": "Read."},
        {"role": "user", "content": "Thanks"},
    ],
]


def text(of):
    return {"type": "text", "text": of}


# A picture of one pixel, which takes one token.
DOT = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
PICTURE = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{DOT}"}}

# Pictures before, between and after texts, in turns of one message and of several, and in a result.
MISTRAL_PICTURES = [
    [{"role": "user", "content": [PICTURE, text("What is it?")]}],
    [{"role": "user", "content": [text("What "), text("is it?"), PICTURE]}],
    [{"role": "user", "content": [text("Is this "), PICTURE, text(" that?")]}],
    [{"role": "user", "content": [text("Which?"), PICTURE, PICTURE]}],
    [{"role": "user", "content": "What is it?"}, {"role": "user", "content": [PICTURE]}],
    [
        {"role": "user", "content": [text("This:"), PICTURE]},
        {"role": "user", "content": [text("What "), text("is it?")]},
        {"role": "user", "content": "Tell me."},
    ],
    [
        {"role": "user", "content": "Look at it"},
        {"role": "assistant", "content": None, "tool_calls": [call("a", "list", {})]},
        {"role": "tool", "tool_call_id": "a", "content": [text("Here: "), PICTURE]},
    ],
]


# An answer in JSON of a schema, asked for with and without tools.
FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "sum",
        "schema": {
            "type": "object",
            "properties": {"sum": {"type": "integer", "description": "größer als \"0\""}, "exact": {"type": "boolean"}},
            "required": ["sum"],
        },
    },
}
MISTRAL_FORMATS = [(CONVERSATIONS[3], None), (CONVERSATIONS_WITH_TOOLS[0], TOOLS), (CONVERSATIONS_WITH_TOOLS[1], TOOLS)]


def as_templates_read(messages):
    """The messages with their calls' arguments as dicts, which chat templates ask for."""
    messages = json.loads(json.dumps(messages))
    for message in messages:
        for made in message.get("tool_calls", []):
            made["function"]["arguments"] = json.loads(made["function"]["arguments"])
    return messages


def encoded(tokenizer, messages, tools, response_format):
    """The prompt that Mistral's encoder writes for the messages, with one token for each picture as templates have it."""
    asked = {"response_format": response_format} if response_format else {}
    request = ChatCompletionRequest.from_openai(as_templates_read(messages), tools, **asked)
    prompt = tokenizer.encode_chat_completion(request).text.replace("<s>", BOS).replace("</s>", EOS)
    return re.sub(r"((\[IMG\])+\[IMG_BREAK\])*(\[IMG\])+\[IMG_END\]", "[IMG]", prompt)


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
mistral = MistralTokenizer.from_file(sys.argv[2])
conversations = [(messages, None, None) for messages in CONVERSATIONS + MISTRAL_CONVERSATIONS[:1] + MISTRAL_PICTURES]
conversations += [(messages, TOOLS, None) for messages in CONVERSATIONS_WITH_TOOLS + MISTRAL_CONVERSATIONS]
conversations += [(messages, tools, FORMAT) for messages, tools in MISTRAL_FORMATS]
for messages, tools, response_format in conversations:
    # The encoder takes only what the model is to answer.
    if messages and messages[-1]["role"] != "assistant":
        case = {"template": "mistral5.jinja", "messages": messages, "add_generation_prompt": True}
        case |= {"tools": tools} if tools else {}
        case |= {"response_format": response_format} if response_format else {}
        cases.append(case | {"prompt": encoded(mistral, messages, tools, response_format)})
(here / "rendered.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n")
print(f"{len(cases)} cases, {sum('error' in c for c in cases)} raising")
