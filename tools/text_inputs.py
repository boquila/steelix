"""Prepare the same fixed-width EmbeddingGemma passages for both runtimes."""

import json
from pathlib import Path

import numpy as np
from study import GEMMA_FILES, verify_assets

PASSAGES = json.loads(Path(__file__).with_name("passages.json").read_bytes())
PREFIX = "title: none | text: "
WIDTH = 128
# SHA-256 of little-endian INT64 IDs followed by masks from the pinned tokenizer.
TEXT_HASHES = {
    1: "aafac2056a89141733d1a2325e2ef778a5e506398b9c31ae3255077c3499cecf",
    4: "f46ed92579ea0cca78cc5c371f131faba854f0876ed13a88c9117cd7a70a8e12",
    8: "d6f4a8ddbd7cd719747ecca0de7802b13c2bca21bf274c2f279a240a8aba9b37",
}


def text_inputs(path: Path, batch: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not 1 <= batch <= len(PASSAGES):
        raise ValueError(f"Expected 1 to {len(PASSAGES)} passages")
    verify_assets(path, ("tokenizer.json",), GEMMA_FILES)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    # The pinned template adds <bos> and <eos>. Never silently truncate a passage.
    tokenizer.no_truncation()
    tokenizer.enable_padding(
        length=WIDTH, direction="right", pad_id=0, pad_token="<pad>"
    )
    names = list(PASSAGES)[:batch]
    rows = [tokenizer.encode(PREFIX + PASSAGES[name]) for name in names]
    if any(len(row.ids) != WIDTH for row in rows):
        raise ValueError(f"Passage exceeds {WIDTH} tokens")
    ids = np.array([row.ids for row in rows], dtype="<i8")
    mask = np.array([row.attention_mask for row in rows], dtype="<i8")
    return ids, mask, names
