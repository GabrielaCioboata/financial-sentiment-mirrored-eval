"""A3, expectation framing (meaning-changing). Deterministic rule plus 19 documented corrections.

    python -m src.perturbations.a3_expectation_framing

A fixed clause is appended in the direction opposite to the headline: ", but still beat analyst
expectations" after unfavourable news and ", but still missed analyst expectations" after favourable
news. The direction comes from the verb lists of data/resources/expectation_terms.json. Excluded:
sentences with verbs of both directions, with no directional verb, or that already mention beats,
misses, estimates, consensus, expectations or forecasts (317 -> 248).

In 19 headlines the verb and the financial meaning diverge, mostly a net loss that "narrowed". After
manual review their clause was reversed; data/resources/a3_direction_overrides.csv lists them.
"""
import json
import re

import pandas as pd

from src.common import RESOURCES, check_against_release, load_pairs, screened_pool, write_run
from src.perturbations.a2_double_negation import pattern

ALREADY_COMPARES = re.compile(r"\b(beats?|misses?|estimates?|consensus|expectations?|forecasts?)\b", re.IGNORECASE)


def direction(text: str, terms: dict) -> str | None:
    """'negative', 'positive' or None when there is no directional verb or there are both kinds."""
    neg = any(pattern(w).search(text) for w in terms["negative"]["verbs"])
    pos = any(pattern(w).search(text) for w in terms["positive"]["verbs"])
    return None if neg == pos else "negative" if neg else "positive"


def main() -> None:
    terms = json.loads((RESOURCES / "expectation_terms.json").read_text(encoding="utf-8"))
    overrides = pd.read_csv(RESOURCES / "a3_direction_overrides.csv").set_index("sentence_id").clause
    clause = {"beat": terms["negative"]["clause"], "missed": terms["positive"]["clause"]}
    rows = []
    for _, r in screened_pool().iterrows():
        d = None if ALREADY_COMPARES.search(r.text) else direction(r.text, terms)
        if d is None:
            continue
        suffix = clause[overrides[r.sentence_id]] if r.sentence_id in overrides.index else terms[d]["clause"]
        rows.append({"pair_id": f"A3-{r.sentence_id:03d}", "sentence_id": r.sentence_id,
                     "original": r.text, "modified": r.text + suffix})
    out = pd.DataFrame(rows)
    write_run(out, "pairs", "A3_expectation_framing.csv")
    check_against_release(out, load_pairs("A3"), "pair_id", "modified")


if __name__ == "__main__":
    main()
