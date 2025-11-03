from pathlib import Path
from typing import List

import sentencepiece as spm


class LLaMASentencePieceTokenizer:
    def __init__(self, model_path: Path):
        self.processor = spm.SentencePieceProcessor()
        if not self.processor.Load(str(model_path)):
            raise ValueError(f"Failed to load SentencePiece model from {model_path}")

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        token_ids: List[int] = self.processor.Encode(text, out_type=int)
        bos_id = self.processor.bos_id()
        if add_bos and bos_id != -1 and (not token_ids or token_ids[0] != bos_id):
            token_ids = [bos_id] + token_ids
        return token_ids

    def decode(self, token_ids: List[int]) -> str:
        return self.processor.Decode(token_ids)

    def bos_id(self) -> int:
        return self.processor.bos_id()

    def eos_id(self) -> int:
        return self.processor.eos_id()
