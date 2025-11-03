#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.runtime.conversation import build_prompt_from_history
from src.runtime.generation import generate_text
from src.runtime.loader import load_model_and_tokenizer
from src.runtime.registry import MODEL_SPECS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="JSON stdin/stdout interface for local LLM inference.")
    parser.add_argument("--models-root", type=Path, default=Path("models"), help="Directory containing model folders.")
    parser.add_argument("--model", choices=MODEL_SPECS.keys(), default="gpt2", help="Model key to load.")
    parser.add_argument("--device", default="cpu", help="Torch device.")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum tokens to generate per request.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling cutoff.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        request: Dict[str, Any] = json.load(sys.stdin)
    except json.JSONDecodeError as exc:
        print(json.dumps({"error": f"Invalid JSON input: {exc}"}))
        sys.exit(1)

    history: List[Dict[str, str]] = request.get("history", [])
    if not isinstance(history, list):
        print(json.dumps({"error": "history must be a list"}))
        sys.exit(1)

    model, tokenizer, _, eos_token_id = load_model_and_tokenizer(args.models_root, args.model, device=args.device)

    prompt = build_prompt_from_history(history)

    with torch.no_grad():
        response_text, token_ids = generate_text(
            model,
            tokenizer,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            eos_token_id=eos_token_id,
            device=args.device,
        )

    response = {
        "response": response_text.strip(),
        "generated_token_ids": token_ids,
    }
    print(json.dumps(response))


if __name__ == "__main__":
    main()
