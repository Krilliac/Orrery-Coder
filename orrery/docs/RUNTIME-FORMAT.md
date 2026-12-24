# Orrery runtime format v1

One format, byte-compatible with the Qwen2.5 / Qwen3 conventions that llama.cpp (`--jinja`), Ollama, vLLM,
Hugging Face transformers, LM Studio, editor FIM plugins and Sonder Inference already parse. An Orrery
checkpoint exported with `export_gguf.py` or `export_hf_qwen3.py` needs no custom code in any of them.

The single source of truth is `orrery/formats.py` (special tokens, chat template, FIM helpers, tool-call parser,
Ollama Modelfile). Everything below is generated from it.

## 1. Special tokens (ids fixed forever)

| id | token | id | token |
|---|---|---|---|
| 0 | `<pad>` | 16 | `<tool_call>` |
| 1 | `<bos>` | 17 | `</tool_call>` |
| 2 | `<eos>` | 18 | `<tool_response>` |
| 3 | `<unk>` | 19 | `</tool_response>` |
| 4 | `<\|im_start\|>` | 20 | `<think>` |
| 5 | `<\|im_end\|>` | 21 | `</think>` |
| 6-9 | `<\|system\|>` `<\|user\|>` `<\|assistant\|>` `<\|tool\|>` (kept for vocabulary stability, **not used**) | 22-39 | `<\|reserved_0\|>` ... `<\|reserved_17\|>` |
| 10 | `<\|fim_prefix\|>` | 13 | `<\|fim_pad\|>` |
| 11 | `<\|fim_suffix\|>` | 14 | `<\|repo_name\|>` |
| 12 | `<\|fim_middle\|>` | 15 | `<\|file_sep\|>` |

Ids 10/11/12 are the sentinels `data_pipeline.apply_fim_row` already writes during pretraining
(prefix, suffix, middle), so FIM pretraining needs no change. `code_tokenizer.build_special_tokens` and
`train_lm.build_special_tokens` both emit this table (a tokenizer with more than 40 specials continues with
`<|reserved_18|>`...).

Visibility: the tokenizer marks all of them special (never split). The exporters then follow Qwen3 for
`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`: in the Hugging Face
folder they are `special: false` and in the GGUF `USER_DEFINED`, so `skip_special_tokens` and llama.cpp's
tool-call parsing keep them in the output text. Everything else is `CONTROL`.

## 2. Chat

```
<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{user}<|im_end|>
<|im_start|>assistant
{assistant}<|im_end|>
```

Roles are plain text (`system`, `user`, `assistant`); generation prompt `<|im_start|>assistant\n`. A turn ends with
`<|im_end|>` (id 5), which is the stop token of a chat model; base-model documents are separated by `<eos>` (id 2).
No BOS is written (Qwen convention) and there is no default system prompt.

Thinking (`<think>...</think>`):
- Inline `<think>...</think>` inside `message["content"]` passes through unchanged; structured `message["reasoning_content"]` in assistant history turns is rendered as `<think>\n{reasoning_content}\n</think>\n` before content or `<tool_call>` blocks.
- Qwen3-style `enable_thinking` toggle on `add_generation_prompt=True`: omitted or `enable_thinking=True` leaves generation open at `<|im_start|>assistant\n` (hybrid thinking — the model emits `<think>\n...\n</think>\n` when helpful and answers directly otherwise); `enable_thinking=False` prefills `<think>\n\n</think>\n` so fast IDE / direct chat completions skip reasoning. Works natively in `transformers`, `llama-server --jinja` (`chat_template_kwargs` / `--reasoning-budget 0`), `sonder-infer`, vLLM, and LM Studio.

## 3. Tools (Hermes / Qwen2.5)

Tools go in the system turn, one JSON schema per line:

```
<|im_start|>system
{system}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {...}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
```

The model answers with one or more `<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>` blocks (several
are separated by a newline). Results come back as a user turn
`<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>`; consecutive `tool` messages share one user
turn. The template is `formats.CHAT_TEMPLATE_JINJA`; it works with `apply_chat_template(messages, tools=...,
add_generation_prompt=...)` and with llama.cpp's minja. `formats.parse_tool_calls(text)` reads the calls back
(invalid JSON or an unterminated block yields an `{"error", "raw"}` entry instead of raising).

## 4. Fill-in-the-middle

Qwen2.5-Coder PSM: `<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>`; the model emits the middle.
Pretraining (`data_pipeline.apply_fim_row`) does not teach an end-of-middle token: it cuts inside a
`<bos> ... <eos>` document body, so the middle usually runs straight into the next document's `<bos>` (measured: `<eos>`
followed the middle in about 3% of PSM rows). `<bos>` is not an end-of-generation token in llama.cpp, so FIM callers must
bound the completion with a token limit and stop sequences (`<bos>`, `<eos>`, `<|fim_pad|>`, `<|file_sep|>`). Repository context: `<|repo_name|>{name}\n<|file_sep|>{path}\n{code}<|file_sep|>{path2}\n{code2}`;
a pretraining file document is `<|file_sep|>{path}\n{code}`. Helpers: `formats.build_fim_prompt`,
`build_repo_context`, `build_repo_fim_prompt`, `build_file_document`.

## 5. Architecture mapping

A dense GQA zero-core model (`num_experts == 1`, all `gqa` layers, `logit_softcap == 0`) is exactly a Qwen3:
bias-free q/k/v/o, per-head QK-RMSNorm before half-split (NEOX) RoPE, SwiGLU, pre-norm RMSNorm, tied or untied head.
Flags with no Qwen3 counterpart (MoE, DeltaNet, engram, recursion, value residual, attention gate, KV short-conv,
`embed_norm`, delta/v3 pillars, softcap) are refused by both exporters (`export_gguf.check_exportable_config`), never
dropped. A non-zero `loop_cond` with no prelude layers is folded into the embedding exactly.

## 6. Export

```
# GGUF (+ Ollama Modelfile next to it); --role auto picks chat for post-trained checkpoints
python -m orrery.export_gguf --ckpt <orrery-ckpt> --out model.gguf --outtype bf16 --role chat
# Hugging Face Qwen3ForCausalLM folder
python -m orrery.export_hf_qwen3 --ckpt <orrery-ckpt> --out model-hf --role chat --dtype bfloat16
```

`--role auto` (the default of both exporters) picks chat only when a chat template is saved with the checkpoint and `<|im_end|>` is in the vocabulary, else base.
Note: tool-call/observation JSON no longer escapes every `<` or `>`; only a `<` that starts a control-token name (any `<|name|>`, `<tool_call>`, `<think>`, ...) is written `<`, so data generated before this change differs in bytes.

`--role chat` (default for a checkpoint whose tokenizer has `<|im_end|>` and a chat template): stop token
`<|im_end|>`, `add_bos_token = false`, `tokenizer.ggml.eos_token_id = 5`. `--role base`: stop `<eos>`, BOS follows the
tokenizer. Both write `tokenizer.ggml.eot_token_id = <|im_end|>`, the FIM ids
(`fim_pre/suf/mid/pad/rep/sep_token_id` = 10..15 when the tokens exist), the padding id and the chat template.
The Hugging Face folder has `config.json` (`model_type: qwen3`), `model.safetensors` with Qwen3 names, `tokenizer.json`,
`tokenizer_config.json` (chat template), `generation_config.json` (`eos_token_id: [5, 2]`, pad 0, bos 1).
Post-training uses the same template (`posttrain_code.py`; the old `<|im_start|><|user|>` format stays available as
`--legacy-chat-format`; without the flag the CLI detects the format from the saved tokenizer, and `--no-legacy-chat-format` converts a legacy checkpoint to v1 explicitly).

## 7. Running it

### llama.cpp
```
llama-server -m model.gguf --jinja -c 8192
```
`--jinja` uses the embedded template for chat and tool calls (`/v1/chat/completions` with `tools`). FIM:
`/infill` (llama-server reads the `fim_*_token_id` keys), or send the PSM prompt to `/completion`.
Verified on this machine (CPU, PrismML llama.cpp b12128, a random tiny dense model): prompt token ids, the rendered
chat+tools+tool_calls prompt (`/apply-template`) and 16 greedy token ids all equal the Hugging Face Qwen3 result.

### Ollama
```
ollama create orrery -f model.Modelfile
```
The generated Modelfile has `FROM ./model.gguf`, a Go `TEMPLATE` equivalent to the chat + tools + suffix (FIM)
template (modelled on the official `qwen2.5-coder` one, with `.Tools` / `.ToolCalls` / `.Suffix`), `PARAMETER stop
<|im_end|>` and `PARAMETER num_ctx` = the trained context. Not executed here (UNVERIFIED): the Go template was
written to be whitespace-explicit but has not been run through Ollama. The Modelfile is written only for role `base` or
for a `chat` checkpoint whose embedded template is the v1 template; a pre-v1 (legacy-format) chat checkpoint gets no
Modelfile (the export result carries `modelfile_skipped_reason`).

### vLLM (as Qwen3)
```
vllm serve model-hf --served-model-name orrery --enable-auto-tool-choice --tool-call-parser hermes
```
The folder is a plain `Qwen3ForCausalLM`; the Hermes parser reads `<tool_call>`. Not run here (UNVERIFIED);
the folder loads and matches Orrery logits in `transformers` (tests, fp32, max abs diff < 1e-4).

### transformers
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("model-hf"); model = AutoModelForCausalLM.from_pretrained("model-hf")
ids = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**ids, max_new_tokens=256)   # stops on generation_config eos [5, 2]
```

### LM Studio
Import the GGUF; the chat template and `<|im_end|>` stop come from the file. Tool calling uses the Hermes format
LM Studio already understands (UNVERIFIED: not run here).

### Editor FIM plugins (llama.vscode, Continue)
Point them at `llama-server` (`/infill`) or Ollama (`suffix` in `/api/generate`); the PSM tokens above are the
Qwen2.5-Coder ones those plugins ship templates for (use their `qwen2.5-coder` / `qwen` FIM preset). UNVERIFIED here.
Because the model is not trained to stop after the middle, set a small `n_predict` / max tokens and add the stop
sequences from section 4; without them the completion can run on past the middle.

### Sonder Inference
```
sonder-infer serve --backend llamacpp --model-dir <dir containing model.gguf> --model model.gguf --port 11437
```
or `--backend llamaserver` against a running `llama-server --jinja`. `sonder-infer plan --model model.gguf` reads
the header only. (`sonder-infer backends` showed `llamaserver`, `mock` and `ollama` in the local build; the `llamacpp`
backend was not run here.)

### Sonder runtime
Bind a tier to Sonder Inference and map it to the served model id (variables from
`sonder-runtime/docs/architecture/sonder-inference-provider.md`):

```
SONDER_MODEL_BACKEND=sonder-inference            # or SONDER_<TIER>_PROVIDER=sonder-inference for one tier
SONDER_EMBEDDING_PROVIDER=ollama                 # Inference API v1 serves no embeddings
SONDER_INFERENCE_BASE_URL=http://127.0.0.1:11437
SONDER_INFERENCE_TIER_MODELS=code=model.gguf     # tier=model-id,...; otherwise SONDER_INFERENCE_MODEL
```
Restart the runtime after changing bindings. For an OpenAI-compatible `llama-server` router the equivalent is
`SONDER_OPENAI_TIER_MODELS=code=<model id>`; for Ollama tiers use the model name given to `ollama create`.
