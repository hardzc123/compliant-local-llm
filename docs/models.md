# Model Preparation

The chat CLI expects weights to live under `models/` following this layout:

```
models/
  gpt2/
    config.json
    merges.txt
    vocab.json
    pytorch_model.bin
  distilgpt2/
    ...
  tinyllama/
    config.json
    tokenizer.model
    *.safetensors
  openllama-3b/
    ...
```

## Offline download

1. On a machine with network access install the Hugging Face CLI:

   ```bash
   pip install "huggingface_hub[cli]"
   ```

2. Authenticate (optional for public models, but avoids rate limits):

   ```bash
   huggingface-cli login
   ```

3. Download the model folders:

   ```bash
   huggingface-cli download gpt2 --local-dir gpt2
   huggingface-cli download distilgpt2 --local-dir distilgpt2
   huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir tinyllama
   huggingface-cli download openlm-research/open_llama_3b --local-dir openllama-3b
   ```

4. Copy the resulting directories into this repository's `models/` directory.

All future runs of the chat CLI read weights from disk only; no runtime network access is required.
