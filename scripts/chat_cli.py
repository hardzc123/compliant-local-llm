#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import List

import torch

if __package__ is None and __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))

from src.runtime.conversation import append_message, build_prompt_from_history
from src.runtime.generation import generate_text
from src.runtime.loader import load_model_and_tokenizer
from src.runtime.registry import MODEL_SPECS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple local chat loop driven by pure-PyTorch models.")
    parser.add_argument("--models-root", type=Path, default=Path("models"), help="Directory that contains downloaded model folders.")
    parser.add_argument("--model", choices=MODEL_SPECS.keys(), default="gpt2", help="Model key to load.")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda.")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum tokens to generate per turn.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature; 0 for greedy decoding.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling cutoff.")
    parser.add_argument("--history", type=Path, help="Optional JSON file containing [{role, content}, ...].")
    parser.add_argument("--save-history", type=Path, help="Path to write updated history JSON on exit.")
    return parser


def load_history(history_path: Path) -> List[dict]:
    try:
        with history_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return list(data)
        raise ValueError("History file must contain a JSON array.")
    except Exception as exc:
        print(f"Failed to load history from {history_path}: {exc}", file=sys.stderr)
        return []


def save_history(history: List[dict], path: Path) -> None:
    try:
        with path.open("w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        print(f"Failed to save history to {path}: {exc}", file=sys.stderr)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    model, tokenizer, _, eos_token_id = load_model_and_tokenizer(args.models_root, args.model, device=args.device)
    print(f"Loaded model '{args.model}' on device '{args.device}'. Type ':quit' to exit.")

    history: List[dict] = []
    if args.history:
        history = load_history(args.history)
        for message in history:
            role = message.get("role", "").capitalize() or "?"
            content = message.get("content", "")
            print(f"{role}: {content}")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not user_input:
            continue
        if user_input.lower() in {":quit", ":exit"}:
            print("Goodbye.")
            break

        append_message(history, "user", user_input)
        prompt = build_prompt_from_history(history)

        with torch.no_grad():
            response_text, _ = generate_text(
                model,
                tokenizer,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=eos_token_id,
                device=args.device,
            )

        response_text = response_text.strip()
        print(f"Assistant: {response_text}")
        append_message(history, "assistant", response_text)

    if args.save_history:
        save_history(history, args.save_history)


if __name__ == "__main__":
    main()
