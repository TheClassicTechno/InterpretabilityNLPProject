"""Task generators added for the next revision (kept out of src/dataset.py so
that the shared generators used by every saved result stay untouched)."""

import random
from typing import List, Tuple

from src.dataset import _build_word_pool
from src.metrics import is_valid_qa

VL_LENGTHS = (3, 4, 5, 6)


def get_variable_length_copying_tasks(
    tokenizer, n_per_length: int = 50, lengths=VL_LENGTHS, seed_base: int = 100
) -> Tuple[List[str], List[str], List[int]]:
    """Copying with a variable offset (pre-specification J2):
        "w1 ... wL . w1 ... w(L-1)" -> " wL"
    The answer is predicted at token position 2L-1 and appears at L-1, so the
    offset back to it is L. Distinct single-token words from the original
    pool; one `random.Random(seed_base + L)` per length. Examples failing the
    prefix-tokenization check are dropped and redrawn.

    Returns (questions, answers, lengths), grouped by L in `lengths` order.
    """
    pool = _build_word_pool(tokenizer)
    questions, answers, lens = [], [], []
    for L in lengths:
        rng = random.Random(seed_base + L)
        got, attempts = 0, 0
        while got < n_per_length:
            attempts += 1
            if attempts > n_per_length * 20:
                raise RuntimeError(f"could not build {n_per_length} valid examples for L={L}")
            words = rng.sample(pool, L)
            question = " ".join(words) + " . " + " ".join(words[:-1])
            answer = " " + words[-1]
            if is_valid_qa(tokenizer, question, answer):
                questions.append(question)
                answers.append(answer)
                lens.append(L)
                got += 1
    return questions, answers, lens


def stratified_split(lens: List[int], n_discovery_per_length: int):
    """Indices: the first `n_discovery_per_length` examples of each length
    go to discovery, the rest to held-out (order within a length is the
    generation order)."""
    seen, disc, held = {}, [], []
    for i, L in enumerate(lens):
        k = seen.get(L, 0)
        (disc if k < n_discovery_per_length else held).append(i)
        seen[L] = k + 1
    return disc, held
