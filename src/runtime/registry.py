from dataclasses import dataclass
from pathlib import Path
from typing import Dict


@dataclass(frozen=True)
class ModelSpec:
    name: str
    architecture: str
    relative_path: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "gpt2": ModelSpec(name="gpt2", architecture="gpt2", relative_path="gpt2"),
    "distilgpt2": ModelSpec(name="distilgpt2", architecture="gpt2", relative_path="distilgpt2"),
    "tinyllama": ModelSpec(name="TinyLlama-1.1B-Chat-v1.0", architecture="llama", relative_path="tinyllama"),
    "openllama-3b": ModelSpec(name="open_llama_3b", architecture="llama", relative_path="openllama-3b"),
}


def resolve_model_dir(models_root: Path, model_key: str) -> Path:
    if model_key not in MODEL_SPECS:
        raise KeyError(f"Unknown model key '{model_key}'. Available: {', '.join(MODEL_SPECS.keys())}")
    return (models_root / MODEL_SPECS[model_key].relative_path).resolve()

