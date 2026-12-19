"""Token counting. Default is a conservative, dependency-free estimate.

CharTokenCounter: ceil(len(text) / chars_per_token). 3.5 chars per token
over-counts English and roughly matches Turkish (agglutinative, more tokens
per word), so budgets err on the safe side. A model-exact counter can be
injected anywhere a TokenCounter is accepted.
"""

import math


class CharTokenCounter:
    def __init__(self, chars_per_token: float = 3.5) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be > 0")
        self.chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        return math.ceil(len(text) / self.chars_per_token)


DEFAULT_COUNTER = CharTokenCounter()


class TokenizerCounter:
    """Exact token counts from a Hugging Face `tokenizers` file (tokenizer.json).

    count(text) = number of ids `Tokenizer.encode(text, add_special_tokens=False)`
    returns. Needs the optional `tokenizers` package (imported on first use only).
    Results are memoised by text: the packers count the same blocks many times.
    """

    def __init__(self, path: str, cache_size: int = 200_000) -> None:
        from tokenizers import Tokenizer  # optional dependency

        self.path = str(path)
        self._tok = Tokenizer.from_file(self.path)
        self._memo: dict[str, int] = {}
        self._cache_size = cache_size

    def count(self, text: str) -> int:
        if not text:
            return 0
        n = self._memo.get(text)
        if n is None:
            n = len(self._tok.encode(text, add_special_tokens=False).ids)
            if len(self._memo) >= self._cache_size:
                self._memo.clear()
            self._memo[text] = n
        return n


def make_counter(spec: str):
    """"char" (default estimate) or a path to a tokenizer.json."""
    return DEFAULT_COUNTER if spec in ("", "char") else TokenizerCounter(spec)
