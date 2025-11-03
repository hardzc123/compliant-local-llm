from pathlib import Path
from typing import Tuple

import torch

from ..llm.llama import LLaMAForCausalLM
from ..llm.pure_gpt2 import GPT2LMHeadModel
from ..tokenizer.gpt2_bpe import GPT2BPETokenizer
from ..tokenizer.llama_sp import LLaMASentencePieceTokenizer
from .registry import MODEL_SPECS, resolve_model_dir


def load_model_and_tokenizer(
    models_root: Path,
    model_key: str,
    device: str = "cpu",
) -> Tuple[torch.nn.Module, object, int, int]:
    if model_key not in MODEL_SPECS:
        raise KeyError(f"Unknown model key '{model_key}'. Available: {', '.join(MODEL_SPECS.keys())}")

    model_dir = resolve_model_dir(models_root, model_key)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory '{model_dir}' does not exist. Please download weights first.")

    spec = MODEL_SPECS[model_key]

    if spec.architecture == "gpt2":
        model = GPT2LMHeadModel.from_pretrained(model_dir, map_location=device)
        tokenizer = GPT2BPETokenizer(model_dir / "vocab.json", model_dir / "merges.txt")
        bos_id = model.config.bos_token_id
        eos_id = model.config.eos_token_id
    elif spec.architecture == "llama":
        model = LLaMAForCausalLM.from_pretrained(model_dir, map_location=device)
        tokenizer = LLaMASentencePieceTokenizer(model_dir / "tokenizer.model")
        bos_id = model.config.bos_token_id
        eos_id = model.config.eos_token_id
    else:
        raise ValueError(f"Unsupported architecture '{spec.architecture}'")

    model.to(device)
    return model, tokenizer, bos_id, eos_id
