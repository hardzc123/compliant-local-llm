from pathlib import Path
from typing import Dict

import torch


def load_state_dict(model_dir: Path, map_location: str = "cpu") -> Dict[str, torch.Tensor]:
    bin_path = model_dir / "pytorch_model.bin"
    if bin_path.exists():
        return torch.load(bin_path, map_location=map_location)

    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    if safetensors_files:
        try:
            from safetensors.torch import load_file as load_safetensor
        except ImportError as exc:
            raise RuntimeError(
                f"Found safetensors weights in {model_dir}, but safetensors package is not installed."
            ) from exc

        state_dict: Dict[str, torch.Tensor] = {}
        for file_path in safetensors_files:
            tensors = load_safetensor(str(file_path), device=map_location)
            state_dict.update(tensors)
        return state_dict

    raise FileNotFoundError(f"No state dict found in {model_dir}")
