# Qwen4 Tokenizer

Along with the model weights, we release a reference implementation of the Qwen4 Chat Encoding protocol. It ships with the original BPE vocabulary and provides methods for formatting messages into token sequences and parsing messages from generated token sequences. The implementation additionally depends on `tiktoken`; `trust_remote_code=True` is required when creating the tokenizer instance. 

For ecosystems that still rely on Jinja chat templates, we include one in [`tokenizer-compat/`](./tokenizer-compat/) for backward compatibility only.


## BPE Vocabulary

Qwen4 uses the same BPE vocabulary as the Qwen3.5 series. The Qwen4 tokenizer loads the original vocabulary file through `tiktoken`, which should be installed before using the Qwen4 tokenizer:

```shell
pip install tiktoken
```

## Chat Encoding

The chat encoding is in [`encoding_qwen4.py`](./encoding_qwen4.py).

For text-only inputs:

```python
from transformers import AutoTokenizer

model_name_or_path = "Qwen/Qwen4-35B-A3B"
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)

messages = [
    {"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"},
]
tools = []

inputs = tokenizer.apply_chat_template(
    messages,
    tools=tools,
    add_generation_prompt=True,
    tokenize=True,  # this is required
    return_tensors="pt",
    return_dict=True,
    reasoning_effort="high",
    preserve_thinking=True,
)

for token_id in inputs.input_ids.tolist()[0]:
    print(f"{token_id:>6} {tokenizer.decode(token_id)!r}")
```

The following content should be printed:
```
248045 '<|im_start|>'
  8678 'system'
   198 '\n'
 24342 'Reason'
   286 'ing'
  4879 ' effort'
   369 ' is'
   716 ' set'
   310 ' to'
  1496 ' high'
    13 '.'
248046 '<|im_end|>'
   198 '\n'
248045 '<|im_start|>'
   846 'user'
   198 '\n'
  7734 'Write'
   264 ' a'
 12654 ' Python'
   709 ' function'
   310 ' to'
 10562 ' merge'
  1330 ' two'
 10300 ' sorted'
 10278 ' linked'
 11140 ' lists'
    13 '.'
   361 ' <'
 26003 'think'
    29 '>'
248046 '<|im_end|>'
   198 '\n'
248045 '<|im_start|>'
 74455 'assistant'
   198 '\n'
248068 '<think>'
```
Note that `<think>` is treated as ordinary text instead of a protocol delimiter. Especially, it is tokenized together with the rest of the content.


For multimodal inputs:

```python
from transformers import AutoProcessor

model_name_or_path = "Qwen/Qwen4-35B-A3B"
processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3.5/demo/CI_Demo/mathv-1327.jpg"},
            {"type": "text", "text": "Describe this image."},
        ],
    },
]
tools = []

inputs = processor.apply_chat_template(
    messages,
    tools=tools,
    add_generation_prompt=True,
    tokenize=True,
    return_tensors="pt",
    return_dict=True,
    reasoning_effort="high",
    preserve_thinking=True,
)
```


In addition, `parse_assistant_response_ids` in [`encoding_qwen4.py`](./encoding_qwen4.py) can be used to parse generated tokens into content, reasoning_content, and tool calls. A tool call parser for SGLang is also provided in [`qwen4_detector.py`](./qwen4_detector.py).

## Compatibility

The [`tokenizer-compat/`](./tokenizer-compat) directory contains configurations for a conventional Hugging Face `transformers` tokenizer, including a chat template in Jinja and a response template.

The response template preserves tool parameter text, including whitespace and JSON-looking strings such as `75001`.
For typed tool arguments, use a Transformers response parser that supports `tools=` (tested with 5.24.0),
and pass the same tool schemas used for generation:

```python
message = tokenizer.parse_response(generated_text, prefix=prompt_text, tools=tools)
# Streaming: tokenizer.get_response_parser(prefix=prompt_text, tools=tools)
```

Schema type `string` keeps `75001` as a string; type `integer` converts it to an integer.
Without a matching schema, parameters stay strings. Older parsers without `tools=` support
(including 5.13.0) also return strings: upgrade or perform schema-based conversion in the caller
before relying on typed arguments. Failed conversions preserve the raw value for downstream validation.
The content end pattern consumes whitespace after `<|im_end|>` so a trailing newline does not erase the answer.

Tool results are sorted by assistant call order only when every message in a consecutive tool-result run is text-only and has a matching explicit `tool_call_id`. Runs containing media or missing/unknown IDs keep their input order. Compat never falls back from `tool_call_id` to legacy `id`, because newer Transformers versions remove null fields before template rendering.

These ordering exceptions deliberately differ from the Python encoder: generic HF processors collect media before rendering Jinja, so sorting media-containing messages inside the template would misalign their placeholders and payloads. For full Python ordering semantics, reorder the input messages before passing them to the processor.

Outside these ordering exceptions, rendered strings are intended to match the Qwen4 tokenizer. However, tokenizing a rendered string does not reproduce the Qwen tokenizer's token IDs. Please note that for newer versions of transformers supporting `sanitize_control_tokens` for `apply_chat_template`, the token IDs can also still mismatch in the affected cases:

```python
from transformers import AutoTokenizer

model_name_or_path = "Qwen/Qwen4-35B-A3B"
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, subfolder="tokenizer-compat")

messages = [
    {"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"},
]
tools = []

inputs = tokenizer.apply_chat_template(
    messages,
    tools=tools,
    add_generation_prompt=True,
    tokenize=True,
    sanitize_control_tokens=True,
    return_tensors="pt",
    return_dict=True,
    reasoning_effort="high",
    preserve_thinking=True,
)

for token_id in inputs.input_ids.tolist()[0]:
    print(f"{token_id:>6} {tokenizer.decode(token_id)!r}")
```

The above snippet should produce:
```
248045 '<|im_start|>'
  8678 'system'
   198 '\n'
 24342 'Reason'
   286 'ing'
  4879 ' effort'
   369 ' is'
   716 ' set'
   310 ' to'
  1496 ' high'
    13 '.'
248046 '<|im_end|>'
   198 '\n'
248045 '<|im_start|>'
   846 'user'
   198 '\n'
  7734 'Write'
   264 ' a'
 12654 ' Python'
   709 ' function'
   310 ' to'
 10562 ' merge'
  1330 ' two'
 10300 ' sorted'
 10278 ' linked'
 11140 ' lists'
    13 '.'
   220 ' '
 13314 '<th'
   741 'ink'
    29 '>'
248046 '<|im_end|>'
   198 '\n'
248045 '<|im_start|>'
 74455 'assistant'
   198 '\n'
248068 '<think>'
```
Note how `<think>` in user messages is tokenized differently from the result of the Qwen4 tokenizer. The conventional tokenizer may produce token sequences that the model never have seen during training. This should not drastically affect the model's generation quality, but we recommend using the Qwen4 tokenizer to minimize training-inference mismatch.
