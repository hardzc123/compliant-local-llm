import json
import regex as re
from pathlib import Path
from typing import Dict, Iterable, List


def bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(bs, cs))


def get_pairs(word: Iterable[str]) -> set:
    prev_char = word[0]
    pairs = set()
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


class GPT2BPETokenizer:
    def __init__(self, vocab_path: Path, merges_path: Path):
        with vocab_path.open("r", encoding="utf-8") as vf:
            self.encoder: Dict[str, int] = json.load(vf)
        self.decoder = {v: k for k, v in self.encoder.items()}

        merges = []
        with merges_path.open("r", encoding="utf-8") as mf:
            for line in mf:
                if line.startswith("#"):
                    continue
                merges.append(tuple(line.strip().split()))
        merges = merges[1:] if merges and merges[0] == ("",) else merges
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.bpe_ranks = {merge: i for i, merge in enumerate(merges)}
        self.cache: Dict[str, str] = {}
        self.pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            re.IGNORECASE,
        )

    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]

        word = tuple(token)
        pairs = get_pairs(word)

        if not pairs:
            return token

        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)

        word_str = " ".join(word)
        self.cache[token] = word_str
        return word_str

    def encode(self, text: str) -> List[int]:
        tokens: List[int] = []
        for token in self.pat.findall(text):
            token_bytes = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens = self.bpe(token_bytes).split(" ")
            tokens.extend(self.encoder[bpe_token] for bpe_token in bpe_tokens)
        return tokens

    def decode(self, token_ids: List[int]) -> str:
        text = "".join(self.decoder[token_id] for token_id in token_ids)
        byte_array = bytearray([self.byte_decoder[char] for char in text])
        return byte_array.decode("utf-8", errors="replace")
