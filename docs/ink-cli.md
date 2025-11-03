# Ink + React CLI Integration

The Node/Ink application in `ink-cli/` wraps the Python JSON entrypoint (`scripts/chat_json.py`)
to provide a richer terminal chat experience. Communication stays local and process-based.

## Data flow

1. The Ink app keeps a `history: {role, content}[]` array representing the conversation.
2. On each user submission it spawns
   ```
   python scripts/chat_json.py --model <key> [--device ...] [--max-new-tokens ...]
   ```
   and writes `{"history": [...]}` to the process `stdin`.
3. `chat_json.py` loads the requested model with the shared PyTorch loader, renders a prompt via
   `build_prompt_from_history`, generates a reply, and returns JSON on `stdout`:
   ```json
   {"response": "...", "generated_token_ids": [ ... ]}
   ```
4. The Ink UI updates the transcript and reports token statistics. Any Python stderr output (for
   example missing weights) is surfaced as an error panel.

## Interaction flow

- **Model menu**: Use the ↑/↓ arrows to pick a model, press `Enter` to enter the chat, or press `Esc`
  / `Ctrl+C` to quit the application.
- **During chat**: Type a prompt and press `Enter` to send. Press `Esc` to drop back to the model
  menu and choose another model. `Ctrl+C` still terminates the app immediately.

The app assumes the Python virtualenv is active and the weights exist under `models/` exactly as
described in `docs/models.md`.
