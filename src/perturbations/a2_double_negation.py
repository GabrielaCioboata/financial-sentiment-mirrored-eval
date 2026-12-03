"""A2, double negation (meaning-preserving). Deterministic rule.

    python -m src.perturbations.a2_double_negation

Each directional verb of data/resources/double_negation_terms.json is rewritten as a negated negative
("fell" -> "did not fail to fall"), so the direction and the figure are unchanged. "up" and "down" are
only rewritten when followed by a number or by from/to/by, so that "set up a plant" is left alone.
Sentences of the screened pool without any applicable verb are dropped (317 -> 286).
"""
import json
import re

import pandas as pd

from src.common import RESOURCES, check_against_release, load_pairs, screened_pool, write_run


def pattern(word: str) -> re.Pattern:
    if word.lower() in ("up", "down"):
        return re.compile(rf"\b{re.escape(word)}\b(?=\s+(-?\d|from\b|to\b|by\b))", re.IGNORECASE)
    return re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)


def double_negate(text: str, terms: dict) -> str:
    for word, replacement in terms.items():
        def keep_case(m, r=replacement):
            w = m.group(0)
            return r.upper() if w.isupper() else r[0].upper() + r[1:] if w[0].isupper() else r
        text = pattern(word).sub(keep_case, text)
    return text


def main() -> None:
    terms = json.loads((RESOURCES / "double_negation_terms.json").read_text(encoding="utf-8"))
    pool = screened_pool()
    pool["modified"] = pool.text.map(lambda t: double_negate(t, terms))
    out = pool[pool.modified != pool.text]
    out = pd.DataFrame({"pair_id": [f"A2-{i:03d}" for i in out.sentence_id], "sentence_id": out.sentence_id,
                        "original": out.text, "modified": out.modified})
    write_run(out, "pairs", "A2_double_negation.csv")
    check_against_release(out, load_pairs("A2"), "pair_id", "modified")


if __name__ == "__main__":
    main()
