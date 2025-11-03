from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None
