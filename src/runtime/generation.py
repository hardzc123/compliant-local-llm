from typing import List, Optional, Tuple

import torch

from ..llm.common import CausalLMOutput


def top_p_sampling(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative - sorted_probs > top_p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()
    choice = torch.multinomial(sorted_probs, num_samples=1)
    return sorted_indices.gather(-1, choice)


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1))

    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)

    if top_p < 1.0:
        next_token = top_p_sampling(probs, top_p)
    else:
        next_token = torch.multinomial(probs, num_samples=1)
    return int(next_token)


def generate_text(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_p: float = 0.95,
    eos_token_id: Optional[int] = None,
    device: Optional[str] = None,
) -> Tuple[str, List[int]]:
    device = device or next(model.parameters()).device
    model.eval()

    input_ids = tokenizer.encode(prompt)
    if not isinstance(input_ids, list):
        input_ids = list(input_ids)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    generated: List[int] = list(input_ids)
    past_key_values = None

    for _ in range(max_new_tokens):
        output: CausalLMOutput = model(
            input_tensor,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = output.logits[:, -1, :].squeeze(0)
        next_token_id = sample_next_token(logits, temperature=temperature, top_p=top_p)
        generated.append(next_token_id)

        if eos_token_id is not None and next_token_id == eos_token_id:
            break

        input_tensor = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
        past_key_values = output.past_key_values

    completion = generated[len(input_ids):]
    if eos_token_id is not None and eos_token_id in completion:
        eos_index = completion.index(eos_token_id)
        completion = completion[:eos_index]
    text = tokenizer.decode(completion)
    return text, generated
