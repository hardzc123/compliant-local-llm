# compliant-local-llm

Pure PyTorch loaders for small GPT‑2 and LLaMA chat models, plus a Node/Ink front-end for terminal conversations. Everything runs locally once you place the downloaded weights under `models/`.

## Python environment (uv)

1. Install [uv](https://github.com/astral-sh/uv) if you have not yet:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. Create and activate the virtual environment from the repo root:
   ```bash
   uv venv
   source .venv/bin/activate            # Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   uv pip install -r requirements.txt
   ```

More background lives in `docs/setup.md`.

## Model preparation

Download weights on a networked machine via the Hugging Face CLI and copy them into `models/` so that it contains:

```
models/
  gpt2/
  distilgpt2/
  tinyllama/
  openllama-3b/
```

Each folder must include the original `config.json`, tokenizer files, and weight files (`pytorch_model.bin` or `*.safetensors`). `docs/models.md` has the exact commands.

Example download commands (run from the repo root on a machine with network access so the files land directly in `models/`):

```bash
mkdir -p models
huggingface-cli download gpt2 --local-dir models/gpt2 --local-dir-use-symlinks False
huggingface-cli download distilgpt2 --local-dir models/distilgpt2 --local-dir-use-symlinks False
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir models/tinyllama --local-dir-use-symlinks False
huggingface-cli download openlm-research/open_llama_3b --local-dir models/openllama-3b --local-dir-use-symlinks False
```

If you downloaded elsewhere, copy the resulting folders into this repository’s `models/` directory before running any chat commands.

## Python chat CLI

With models in place:

```bash
python scripts/chat_cli.py --model tinyllama
```

Options:
- `--history history.json` preload a conversation (array of `{role, content}`).
- `--save-history history.json` write the updated history on exit.
- `--device cuda` run on GPU (if available).
- `--models-root /path/to/models` override the default `./models` lookup if you run the script from elsewhere.

For programmatic use, pipe JSON to the stateless helper:

```bash
printf '{"history":[{"role":"user","content":"Hello!"}]}' | \
python scripts/chat_json.py --model gpt2
```

## Ink + React terminal UI

`ink-cli/` hosts the Node application that wraps the Python JSON interface.

1. Install dependencies (run from the repo root with `npm install --prefix ink-cli`, or `cd ink-cli && npm install`):
   ```bash
   npm install --prefix ink-cli
   ```
2. Ensure your Python virtualenv is active and models are available.
3. Start the Ink app (either `npm run start --prefix ink-cli` from the repo root, or `cd ink-cli && npm run start`):
   ```bash
   npm run start --prefix ink-cli
   ```
   The UI automatically points the Python subprocess at `<repo>/models`, so as long as the weights live there, you can launch the Ink app from the root or any directory using the `--prefix` form.

Controls:
- On the model menu: use `↑/↓` to choose, `Enter` to start chatting, `Esc` or `Ctrl+C` to quit.
- Inside a chat: type a prompt and press Enter to send; press `Esc` any time to return to the model menu.

If Python cannot find weights it will return an error that the Ink UI surfaces in red. Check `docs/ink-cli.md` for the data flow and protocol.

## What's Inside Each Model Folder

Every model directory downloaded via `huggingface-cli` mirrors the repository layout on Hugging Face. The key files are:

- `config.json`: architecture hyperparameters (hidden size, number of layers/heads, vocab size, rotary theta, etc.) consumed by our `GPT2Config` / `LLaMAConfig` constructors.
- `pytorch_model.bin` or `*.safetensors`: the raw weight tensors. GPT-2 ships as a single `pytorch_model.bin`; TinyLlama uses multiple `.safetensors` shards; OpenLLaMA may offer either format depending on the repo. `src/runtime/weights.py` abstracts over both.
- `vocab.json` and `merges.txt` (GPT-2/DistilGPT-2): byte-pair encoding vocabulary and merge rules for the custom tokenizer used by `GPT2BPETokenizer`.
- `tokenizer.model` (LLaMA variants): SentencePiece model file read by `LLaMASentencePieceTokenizer`.
- `generation_config.json`, `special_tokens_map.json`, `tokenizer_config.json`: metadata used by the original Hugging Face pipelines (e.g., default generation parameters). We do not parse these directly but they are harmless to keep.
- Optional `README.md` or license files: documentation from the model authors.

When the loader runs, it relies only on `config.json`, tokenizer assets, and the weight files; everything else can remain untouched. Make sure the directory names under `models/` exactly match the keys in `src/runtime/registry.py` so the resolver finds them.

## What Happens During One Chat Turn

1. You launch the UI (`npm run start --prefix ink-cli`) and select a model from the menu. The Ink app records the choice.
2. When you submit a prompt, `ink-cli/src/pythonBridge.ts` spawns `python scripts/chat_json.py --model <key> …`, sets `PYTHONPATH`, and writes the chat history to the Python process’s stdin.
3. `scripts/chat_json.py` deserialises the history, then calls `load_model_and_tokenizer` in `src/runtime/loader.py`.
4. The loader resolves the on-disk path via `src/runtime/registry.py`, loads weights with `src/runtime/weights.py`, and instantiates either `GPT2LMHeadModel` (`src/llm/pure_gpt2.py`) or `LLaMAForCausalLM` (`src/llm/llama.py`). Both implementations massage Hugging Face checkpoints (key remapping, Conv1D transpose, rotary buffers) before `state_dict` loading.
5. Text is generated via `src/runtime/generation.py.generate_text`, which runs autoregressive sampling with the chosen temperature/top-p settings.
6. The Python process returns `{"response": "...", "generated_token_ids": [...]}`. The Ink bridge parses the JSON and updates the UI transcript with the assistant reply.

The same flow powers the plain Python CLI (`scripts/chat_cli.py`), except it keeps the loop in Python instead of handing off to Node.

## Codex Session Summary

- **Initial scaffolding**: Planned a pure-PyTorch stack for GPT-2/DistilGPT-2 plus TinyLlama/OpenLLaMA; added minimal configs, tokenizers, loaders, and `requirements.txt`.
- **Environment**: Documented uv usage (`docs/setup.md`) and added `pyproject.toml` for dependency parity; introduced `docs/models.md` with Hugging Face download commands pointing directly into `models/`.
- **Python tooling**: Built history-aware CLI (`scripts/chat_cli.py`), JSON bridge (`scripts/chat_json.py`), shared prompt utilities, and state-dict loaders with safetensor support.
- **Ink front-end**: Created the TypeScript Ink app with a Node→Python bridge, later upgrading it to a menu-driven model selector and better UX documentation.
- **Bug fixes**:
  - Resolved `ModuleNotFoundError: src` by injecting repo root into `sys.path` (CLI) and setting `PYTHONPATH` from the bridge.
  - Normalised GPT-2 checkpoints (prefix injection, Conv1D transpose, tied `lm_head`) to eliminate missing/shape-mismatch errors.
  - Added missing dependencies (`numpy`, `packaging`) uncovered by Torch and safetensors.
  - Remapped LLaMA weight keys (`self_attn→attention`, layer norms, rotary buffers) so TinyLlama/OpenLLaMA load cleanly.
  - Updated Ink bridge to use absolute script paths and repo-root working directory.
  - Refined model download instructions and CLI options (`--models-root`) for flexibility.
- **Validation**: Repeatedly compiled sources, ran CLI/Ink smoke tests (where sandbox allows), and adjusted README/docs to reflect the final workflow end-to-end.
