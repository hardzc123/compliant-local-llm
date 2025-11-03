import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..runtime.weights import load_state_dict
from .common import CausalLMOutput


@dataclass
class GPT2Config:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    layer_norm_epsilon: float = 1e-5
    bos_token_id: int = 50256
    eos_token_id: int = 50256

    @classmethod
    def from_json(cls, path: Path) -> "GPT2Config":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered: Dict[str, object] = {k: v for k, v in data.items() if k in field_names}
        return cls(**filtered)


class GPT2Attention(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        max_positions = config.n_positions
        bias = torch.tril(torch.ones((max_positions, max_positions), dtype=torch.bool))
        self.register_buffer("bias", bias.view(1, 1, max_positions, max_positions), persistent=False)
        self.num_heads = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.scale_attn = self.head_dim ** -0.5

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, seq_len, channels = tensor.size()
        tensor = tensor.view(batch, seq_len, self.num_heads, self.head_dim)
        return tensor.permute(0, 2, 1, 3)

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, num_heads, seq_len, head_dim = tensor.size()
        tensor = tensor.permute(0, 2, 1, 3).contiguous()
        return tensor.view(batch, seq_len, num_heads * head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_length, _ = hidden_states.size()

        qkv = self.c_attn(hidden_states)
        query, key, value = qkv.split(self.num_heads * self.head_dim, dim=2)
        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)

        if layer_past is not None:
            past_key, past_value = layer_past
            key = torch.cat([past_key, key], dim=-2)
            value = torch.cat([past_value, value], dim=-2)

        present = (key, value) if use_cache else None

        attn_weights = torch.matmul(query, key.transpose(-1, -2)) * self.scale_attn

        causal_mask = self.bias[:, :, :seq_length, : key.size(-2)]
        attn_weights = attn_weights.masked_fill(~causal_mask, float("-inf"))

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, value)
        attn_output = self._merge_heads(attn_output)
        attn_output = self.c_proj(attn_output)
        return attn_output, present


class GPT2MLP(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        inner_dim = config.n_embd * 4
        self.c_fc = nn.Linear(config.n_embd, inner_dim)
        self.c_proj = nn.Linear(inner_dim, config.n_embd)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.c_fc(hidden_states)
        hidden_states = F.gelu(hidden_states)
        return self.c_proj(hidden_states)


class GPT2Block(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = GPT2Attention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = GPT2MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        attn_output, present = self.attn(hidden_states, layer_past=layer_past, use_cache=use_cache, attention_mask=attention_mask)
        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        feed_forward_hidden_states = self.mlp(hidden_states)
        hidden_states = residual + feed_forward_hidden_states
        return hidden_states, present


class GPT2Model(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.drop = nn.Dropout(0.0)
        self.h = nn.ModuleList([GPT2Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]]:
        if past_key_values is None:
            past_key_values = tuple([None] * len(self.h))
        else:
            assert len(past_key_values) == len(self.h)

        batch_size, seq_length = input_ids.size()
        position_ids = torch.arange(0, seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        inputs_embeds = self.wte(input_ids)
        position_embeds = self.wpe(position_ids)
        hidden_states = inputs_embeds + position_embeds
        hidden_states = self.drop(hidden_states)

        presents = []
        for block, layer_past in zip(self.h, past_key_values):
            hidden_states, present = block(
                hidden_states,
                layer_past=layer_past,
                attention_mask=attention_mask,
                use_cache=use_cache,
            )
            if use_cache:
                presents.append(present)

        hidden_states = self.ln_f(hidden_states)
        return hidden_states, tuple(presents) if use_cache else None


class GPT2LMHeadModel(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.transformer = GPT2Model(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight

    @classmethod
    def from_pretrained(cls, model_dir: Path, map_location: str = "cpu") -> "GPT2LMHeadModel":
        config = GPT2Config.from_json(model_dir / "config.json")
        model = cls(config)
        state_dict = load_state_dict(model_dir, map_location=map_location)
        state_dict = cls._normalize_state_dict_keys(state_dict)
        state_dict = cls._align_with_model(state_dict, model.state_dict())
        load_result = model.load_state_dict(state_dict, strict=False)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise RuntimeError(
                f"Failed to load GPT-2 weights. Missing keys: {load_result.missing_keys}. "
                f"Unexpected keys: {load_result.unexpected_keys}"
            )
        model.eval()
        return model

    @staticmethod
    def _normalize_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if any(key.startswith("transformer.") for key in state_dict.keys()):
            return state_dict

        transformer_prefixes = ("wte.", "wpe.", "drop.", "h.", "ln_f.")
        needs_prefix = any(key.startswith(transformer_prefixes) for key in state_dict.keys())

        if not needs_prefix:
            return state_dict

        remapped: Dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if key.startswith(transformer_prefixes):
                remapped[f"transformer.{key}"] = value
            else:
                remapped[key] = value
        return remapped

    @staticmethod
    def _align_with_model(
        state_dict: Dict[str, torch.Tensor],
        model_state_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        aligned: Dict[str, torch.Tensor] = {}

        for key, tensor in state_dict.items():
            if key not in model_state_dict:
                continue

            target_tensor = model_state_dict[key]
            if tensor.shape == target_tensor.shape:
                aligned[key] = tensor
                continue

            if tensor.ndim == 2 and tensor.t().shape == target_tensor.shape:
                aligned[key] = tensor.t()
                continue

            raise RuntimeError(
                f"Shape mismatch for '{key}': checkpoint {tuple(tensor.shape)} vs model {tuple(target_tensor.shape)}"
            )

        if "lm_head.weight" not in aligned and "transformer.wte.weight" in aligned:
            aligned["lm_head.weight"] = aligned["transformer.wte.weight"]

        return aligned

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = False,
    ) -> CausalLMOutput:
        hidden_states, presents = self.transformer(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(hidden_states)
        return CausalLMOutput(logits=logits, past_key_values=presents)
