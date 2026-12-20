"""Extended format-matched sequence control (v2), pre-specified in
revision/prespec/J4_qwen_sequence_control.md.

Same template and validity rules as `src.dataset.get_sequence_continuation_tasks`
("x1 x2 x3 x4 . x5 x6 x7" -> " x8", answer never in context), with more
families so that tokenizers which split numerals (Qwen2.5) still give about
100 examples. Cyclic orderings (months, days) use wrapping windows.
"""

from typing import List, Tuple

ACYCLIC = {
    "numerals": [str(i) for i in range(1, 100)],
    "letters": [chr(c) for c in range(ord("A"), ord("Z") + 1)],
    "lower_letters": [chr(c) for c in range(ord("a"), ord("z") + 1)],
    "number_words": ["one", "two", "three", "four", "five", "six", "seven", "eight",
                     "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
                     "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"],
    "number_words_cap": ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
                         "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen",
                         "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen", "Twenty"],
    "ordinals": ["first", "second", "third", "fourth", "fifth", "sixth", "seventh",
                 "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth",
                 "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
                 "nineteenth", "twentieth"],
    "ordinals_cap": ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh",
                     "Eighth", "Ninth", "Tenth", "Eleventh", "Twelfth"],
    "tens": ["ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
             "ninety", "hundred"],
    "greek": ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota",
              "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau",
              "upsilon", "phi", "chi", "psi", "omega"],
}
CYCLIC = {
    "months": ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"],
    "month_abbr": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                   "Nov", "Dec"],
    "days": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "day_abbr": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
}
WINDOW = 8


def _single(tokenizer, w):
    return len(tokenizer.encode(" " + w)) == 1


def _longest_single_token_run(tokenizer, items):
    runs, run = [], []
    for w in items:
        if _single(tokenizer, w):
            run.append(w)
        else:
            runs.append(run)
            run = []
    runs.append(run)
    return max(runs, key=len)


def sequence_windows(tokenizer) -> List[Tuple[str, List[str]]]:
    """(family, 8 consecutive items) for every window allowed by the v2 rule."""
    out = []
    for fam, items in ACYCLIC.items():
        items = _longest_single_token_run(tokenizer, items)
        for i in range(len(items) - WINDOW + 1):
            out.append((fam, items[i:i + WINDOW]))
    for fam, items in CYCLIC.items():
        if not all(_single(tokenizer, w) for w in items):
            continue  # a cycle with a gap is not a cycle; drop the family
        n = len(items)
        for i in range(n):
            out.append((fam, [items[(i + j) % n] for j in range(WINDOW)]))
    return out


def get_sequence_continuation_tasks_v2(tokenizer) -> Tuple[List[str], List[str], List[str]]:
    from src.metrics import is_valid_qa

    questions, answers, families = [], [], []
    for fam, w in sequence_windows(tokenizer):
        q = f"{w[0]} {w[1]} {w[2]} {w[3]} . {w[4]} {w[5]} {w[6]}"
        a = f" {w[7]}"
        if is_valid_qa(tokenizer, q, a):
            questions.append(q)
            answers.append(a)
            families.append(fam)
    if not questions:
        raise RuntimeError("no valid v2 sequence examples for this tokenizer")
    return questions, answers, families
