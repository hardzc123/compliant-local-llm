from typing import Iterable, List, Mapping, Sequence


Message = Mapping[str, str]


def build_prompt_from_history(history: Sequence[Message]) -> str:
    """Render chat history into a simple text prompt."""
    lines: List[str] = []
    for message in history:
        role = message.get("role", "").strip().lower()
        content = message.get("content", "")
        if role == "user":
            prefix = "User:"
        elif role == "assistant":
            prefix = "Assistant:"
        else:
            prefix = "System:"
        lines.append(f"{prefix} {content}".strip())
    if not history or history[-1].get("role") != "assistant":
        lines.append("Assistant:")
    return "\n".join(lines)


def append_message(history: List[Message], role: str, content: str) -> None:
    history.append({"role": role, "content": content})
