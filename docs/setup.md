# Environment Setup (uv)

This project is designed to run fully offline once you place the model weights under `models/`.
Use [uv](https://github.com/astral-sh/uv) to manage the Python environment so that dependency
installation stays reproducible and fast.

## 1. Install uv

On macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows (PowerShell):

```powershell
irm https://astral.sh/uv/install.ps1 | iex
```

Make sure the installer adds `~/.cargo/bin` (or the location you chose) to `PATH`.

## 2. Create and activate the virtual environment

From the repository root:

```bash
uv venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
```

`uv venv` creates `.venv/` if it does not exist and reuses it otherwise.

## 3. Install Python dependencies

`requirements.txt` enumerates the minimal packages needed for the pure-PyTorch inference stack.
Install them via uv's pip shim:

```bash
uv pip install -r requirements.txt
```

You can rerun the command to ensure the environment stays in sync if the file changes.
Alternatively, now that `pyproject.toml` declares the same dependencies, run:

```bash
uv sync
```

## 4. Prepare model weights

Follow the instructions in `docs/models.md` to download GPT-2, DistilGPT-2, TinyLlama, and
OpenLLaMA weights on a networked machine, then copy the folders into this repo's `models/`.

Once these steps are complete you can launch the chat CLI locally, e.g.:

```bash
python scripts/chat_cli.py --model tinyllama
```
