import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..runtime.weights import load_state_dict
from .common import CausalLMOutput


@dataclass
class LLaMAConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: Optional[int] = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2048
    bos_token_id: int = 1
    eos_token_id: int = 2

    @classmethod
    def from_json(cls, path: Path) -> "LLaMAConfig":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered: Dict[str, object] = {k: v for k, v in data.items() if k in field_names}
        if "num_hidden_layers" not in filtered and "n_layer" in data:
            filtered["num_hidden_layers"] = data["n_layer"]
        if "num_attention_heads" not in filtered and "n_head" in data:
            filtered["num_attention_heads"] = data["n_head"]
        if "hidden_size" not in filtered and "dim" in data:
            filtered["hidden_size"] = data["dim"]
        if "intermediate_size" not in filtered and "hidden_dim" in data:
            filtered["intermediate_size"] = data["hidden_dim"]
        if filtered.get("num_key_value_heads") is None and "num_key_value_heads" in data:
            filtered["num_key_value_heads"] = data["num_key_value_heads"]
        if filtered.get("num_key_value_heads") is None and "n_kv_head" in data:
            filtered["num_key_value_heads"] = data["n_kv_head"]
        if filtered.get("num_key_value_heads") is None:
            filtered["num_key_value_heads"] = filtered["num_attention_heads"]
        return cls(**filtered)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq.to(device=device, dtype=dtype)
        freqs = torch.einsum("bi,j->bij", position_ids.to(dtype=torch.float), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_pos_emb(
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    return (tensor * cos.unsqueeze(1)) + (rotate_half(tensor) * sin.unsqueeze(1))


def repeat_kv(hidden_states: torch.Tensor, num_groups: int) -> torch.Tensor:
    if num_groups == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.size()
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, num_groups, seq_len, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * num_groups, seq_len, head_dim)


class LLaMAAttention(nn.Module):
    def __init__(self, config: LLaMAConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads or config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        self.rotary_emb = RotaryEmbedding(self.head_dim, base=config.rope_theta)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_length, _ = hidden_states.size()

        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)

        query = query.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(position_ids, dtype=query.dtype, device=query.device)
        query = apply_rotary_pos_emb(query, cos, sin)
        key = apply_rotary_pos_emb(key, cos, sin)

        if past_key_value is not None:
            past_key, past_value = past_key_value
            key = torch.cat([past_key, key], dim=-2)
            value = torch.cat([past_value, value], dim=-2)

        present = (key, value) if use_cache else None

        key = repeat_kv(key, self.num_heads // self.num_kv_heads)
        value = repeat_kv(value, self.num_heads // self.num_kv_heads)

        attn_weights = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=query.dtype)
        attn_output = torch.matmul(attn_weights, value)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_length, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)
        return attn_output, present


class LLaMAMLP(nn.Module):
    def __init__(self, config: LLaMAConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class LLaMABlock(nn.Module):
    def __init__(self, config: LLaMAConfig):
        super().__init__()
        self.attention = LLaMAAttention(config)
        self.attention_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = LLaMAMLP(config)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        residual = hidden_states
        hidden_states = self.attention_norm(hidden_states)
        attn_output, present = self.attention(
            hidden_states,
            position_ids=position_ids,
            past_key_value=past_key_value,
            attention_mask=attention_mask,
            use_cache=use_cache,
        )
        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        mlp_output = self.mlp(hidden_states)
        hidden_states = residual + mlp_output
        return hidden_states, present


class LLaMAModel(nn.Module):
    def __init__(self, config: LLaMAConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([LLaMABlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]], torch.Tensor]:
        if past_key_values is None:
            past_key_values = tuple([None] * len(self.layers))
        else:
            assert len(past_key_values) == len(self.layers)

        hidden_states = self.embed_tokens(input_ids)
        batch_size, seq_length, _ = hidden_states.size()

        past_length = past_key_values[0][0].size(-2) if past_key_values[0] is not None else 0
        position_ids = torch.arange(past_length, past_length + seq_length, device=input_ids.device, dtype=torch.long)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        presents = []
        for layer, layer_past in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_ids=position_ids,
                past_key_value=layer_past,
                attention_mask=attention_mask,
                use_cache=use_cache,
            )
            if use_cache:
                presents.append(present)

        hidden_states = self.norm(hidden_states)
        return hidden_states, tuple(presents) if use_cache else None, position_ids


class LLaMAForCausalLM(nn.Module):
    def __init__(self, config: LLaMAConfig):
        super().__init__()
        self.config = config
        self.model = LLaMAModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    @classmethod
    def from_pretrained(cls, model_dir: Path, map_location: str = "cpu") -> "LLaMAForCausalLM":
        config = LLaMAConfig.from_json(model_dir / "config.json")
        model = cls(config)
        state_dict = load_state_dict(model_dir, map_location=map_location)
        state_dict = cls._remap_state_dict(state_dict)
        load_result = model.load_state_dict(state_dict, strict=False)
        missing = list(load_result.missing_keys)
        unexpected = list(load_result.unexpected_keys)
        if missing or unexpected:
            raise RuntimeError(
                f"Failed to load LLaMA weights. Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}. "
                f"Unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}."
            )
        model.eval()
        return model

    @staticmethod
    def _remap_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        remapped: Dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            new_key = key
            if new_key.startswith("model.layers"):
                new_key = new_key.replace("self_attn", "attention")
                new_key = new_key.replace("input_layernorm", "attention_norm")
                new_key = new_key.replace("post_attention_layernorm", "ffn_norm")
            if new_key.endswith("rotary_emb.inv_freq"):
                continue
            remapped[new_key] = value
        return remapped

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = False,
    ) -> CausalLMOutput:
        hidden_states, presents, _ = self.model(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(hidden_states)
        return CausalLMOutput(logits=logits, past_key_values=presents)
