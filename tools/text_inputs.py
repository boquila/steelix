"""Prepare the same fixed-width EmbeddingGemma passages for both runtimes."""

import json
from pathlib import Path

import numpy as np
from study import GEMMA_FILES, verify_assets

PASSAGES = json.loads(Path(__file__).with_name("passages.json").read_bytes())
PREFIX = "title: none | text: "
WIDTH = 128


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
