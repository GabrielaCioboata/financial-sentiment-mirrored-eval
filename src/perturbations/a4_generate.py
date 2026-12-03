"""A4, step 1: the generator agent writes one counter-factor per sentence. Model: gemini-pro-latest.

    python -m src.perturbations.a4_generate [--limit N]

Runs on all 657 sentences of the corpus (not on the screened pool). The agent decides eligibility
itself and appends one clause with a new, factually orthogonal piece of information (margins,
guidance, cash flow, demand, debt) meant to reverse the net takeaway. See prompts/a4_generator.md.

Requires GEMINI_API_KEY. Output: runs/a4_generated.csv. Next: a4_verify, then a4_connector.
The released generator output is part of data/pairs/A4_generation_log.csv.
"""
import argparse
import json
import time

import pandas as pd

from src.common import DATA, PROMPTS, gemini_client, gemini_json, write_run

MODEL = "gemini-pro-latest"
BATCH_SIZE = 5
DELAY_S = 6.0
FIELDS = ["eligible", "modified_sentence", "real_fact_snippet", "real_fact_pct", "ref_value_is_numeric",
          "reference_kind_free_label", "original_already_compares_to", "notes"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    corpus = pd.read_csv(DATA / "corpus.csv")[["sentence_id", "text", "label"]].head(args.limit)
    system = (PROMPTS / "a4_generator.md").read_text(encoding="utf-8")
    client = gemini_client()
    out = {}
    for start in range(0, len(corpus), BATCH_SIZE):
        batch = corpus.iloc[start:start + BATCH_SIZE]
        items = [{"id": int(i), "original": t, "sentiment_initial": s} for i, t, s in zip(batch.sentence_id, batch.text, batch.label)]
        user = "Process the following items:\n" + json.dumps(items, ensure_ascii=False)
        for r in gemini_json(client, MODEL, system, user) or []:
            if r.get("id") in set(batch.sentence_id):
                out[int(r["id"])] = {f: r.get(f) for f in FIELDS}
        print(f"{min(start + BATCH_SIZE, len(corpus))}/{len(corpus)} generated")
        time.sleep(DELAY_S)
    res = corpus.join(pd.DataFrame.from_dict(out, orient="index"), on="sentence_id")
    write_run(res.rename(columns={"modified_sentence": "generated_sentence"}), "a4_generated.csv")
    print(res.eligible.value_counts(dropna=False))


if __name__ == "__main__":
    main()
