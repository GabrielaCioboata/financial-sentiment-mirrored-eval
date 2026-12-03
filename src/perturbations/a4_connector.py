"""A4, step 3: present the added factor as the decisive clause. Deterministic rule.

    python -m src.perturbations.a4_connector [--input runs/pairs/A4_verified.csv]

The generator attached the counter-factor with a concessive connector ("though", "yet", "even as",
"while") in 442 of the 579 retained pairs, which presents the new information as secondary. Only in
the clause appended by the generator, that connector is replaced by the adversative "but"; the added
factor itself is unchanged. Connectors that belong to the original headline are left alone.

Without --input, the rule is applied to the verifier-approved sentences released in
data/pairs/A4_counter_factor.csv (column generated_sentence) and checked against the final pairs.
"""
import argparse
import os
import re

import pandas as pd

from src.common import ROOT, check_against_release, load_pairs, write_run

CONCESSIVE = re.compile(r",\s+(though|yet|even as|while)\s+")


def to_but(original: str, generated: str) -> str:
    start = len(os.path.commonprefix([original, generated])) - 2  # the appended clause starts with a comma
    m = next((m for m in CONCESSIVE.finditer(generated) if m.start() >= start), None)
    return generated if m is None else generated[:m.start()] + ", but " + generated[m.end():]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="CSV with pair_id, original and generated_sentence (default: the released pairs)")
    args = ap.parse_args()
    released = load_pairs("A4")
    src = pd.read_csv(ROOT / args.input) if args.input else released
    out = src[["pair_id", "sentence_id", "original", "generated_sentence"]].copy()
    out["modified"] = [to_but(o, g) for o, g in zip(out.original, out.generated_sentence)]
    out["connector_edited"] = (out.modified != out.generated_sentence).astype(int)
    print(f"Connector replaced in {out.connector_edited.sum()} of {len(out)} pairs")
    write_run(out, "pairs", "A4_counter_factor.csv")
    if not args.input:
        check_against_release(out, released, "pair_id", "modified")


if __name__ == "__main__":
    main()
